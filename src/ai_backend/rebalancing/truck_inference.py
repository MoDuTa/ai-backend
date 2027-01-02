"""로컬 검증용 트럭 정책 복원. 누락된 모델을 규칙 정책으로 자동 대체하지 않는다."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date

from .contracts import PolicyInput, TruckIntervention
from .contracts.independent import SeparateDecision, SplitPolicy
from .date_split_sharing import verify_registered_split
from .fieldops.dispatch_checkpoint import evaluation_dispatch
from .joint_policy import IndependentPolicy
from .policies import ForecastMileage, NoMileage
from .regions import get_region
from .truck_partner import MileageReference
from .version import has_truck_choices


@dataclass(frozen=True)
class _RuleWithTruck:
    interventions: Callable[[PolicyInput], Mapping[str, TruckIntervention]]

    unpaid: bool = False

    def evaluate(self, state):
        offers = (NoMileage() if self.unpaid else ForecastMileage()).decide(state)
        return SeparateDecision(
            {k: a.mileage for k, a in offers.items()},
            self.interventions(state.truck_input()) if state.allow_truck_call else {},
        )


@dataclass(frozen=True)
class TruckInference:
    region: str
    purpose: str
    run_id: str
    steps: int
    checksum: str
    holidays: frozenset[date]
    mileage: MileageReference | None
    policy: SplitPolicy
    training_partner: dict
    predictor_version: str
    model_period_sha256: str | None = None
    preflight_sha256: str | None = None

    @property
    def name(self):
        if self.mileage is not None:
            return "T+E0-A"
        return "T0" if self.policy.unpaid else "T"

    def variants(self):
        """모든 지급 조건에 같은 동결 T 가중치를 재사용한다."""
        if self.mileage is None:
            raise ValueError("여섯 정책 비교에는 E0-A와 T를 모두 지정하세요.")
        return {
            "T+E0-A": self,
            **{
                name: replace(
                    self,
                    mileage=None,
                    policy=_RuleWithTruck(self.policy.truck, name == "T0"),
                )
                for name in ("T0", "T")
            },
        }

    @classmethod
    def load(
        cls,
        drive,
        *,
        region,
        purpose,
        run_id,
        steps,
        checksum,
        mileage=None,
        device="cpu",
        expected_dispatch: dict | None = None,
    ):
        from .policy_checkpoints import load_recorded_policy

        if type(steps) is not int or steps <= 0:
            raise ValueError("검증할 T 저장 단계를 지정하세요.")
        truck, record = load_recorded_policy(
            run_id, step=steps, region=region, purpose=purpose, device=device
        )
        spec = record["spec"]
        if (
            spec["policy"]["policy"] != "T"
            or record["sha256"]["policy.pt"] != checksum
            or (
                not spec["predictor_version"].startswith("model-c:")
                and spec["predictor_version"]
                != get_region(region).inputs().average_version
            )
        ):
            raise ValueError("선택한 T 모델·가중치·예측기 판본을 확인하세요.")
        if spec["predictor_version"].startswith("model-c:") and not spec.get(
            "model_period_sha256"
        ):
            raise ValueError(
                "T 저장본에 모델 C 기간 근거 해시가 없습니다. 새 학습을 시작하세요."
            )
        if not has_truck_choices(record.get("updates")):
            raise ValueError("T의 유효 선택이 없어 검증할 수 없습니다.")
        split = verify_registered_split(drive, region, spec["date_split"]["version"])

        def check_training(source):
            if source["date_split"] != split.identity():
                raise ValueError("정책 학습 날짜표가 변경되었습니다.")
            split.require_training_days(
                tuple(date.fromisoformat(d) for d in source["inputs"]["days"])
            )

        check_training(spec)
        # 같은 프리셋도 실제 차량 속도와 대당 상하차 시간은 다를 수 있다.
        _, truck_dispatch = evaluation_dispatch(spec)

        def check_dispatch(record):
            if truck_dispatch != record:
                raise ValueError(
                    "E0-A와 T의 학습 배차 조건을 맞추세요. 알고리즘·주기·차량 속도·대당 상하차 시간을 확인하세요."
                )

        if expected_dispatch is not None:
            check_dispatch(expected_dispatch)
        truck.requires_grad_(False)
        if mileage is None:
            policy = _RuleWithTruck(truck.interventions)
        else:
            if not isinstance(mileage, MileageReference):
                raise ValueError("고정 E0-A 실행과 단계를 지정하세요.")
            model, other = load_recorded_policy(
                mileage.run_id,
                step=mileage.steps,
                region=region,
                purpose=purpose,
                device=device,
            )
            check_training(other["spec"])
            if split.calendar:
                from .engine.operating import capacity_months, training_basis

                capacity_months(spec["inputs"]["days"], other["spec"]["inputs"]["days"])

                if training_basis(spec["inputs"]["days"]) != training_basis(
                    other["spec"]["inputs"]["days"]
                ):
                    raise ValueError("E0-A와 T의 학습 편성·충돌 조건·K가 다릅니다.")
            if (
                other["spec"]["policy"]["policy"] != "E0-A"
                or other["sha256"]["policy.pt"] != mileage.checksum
                or model.holidays != truck.holidays
                or set(model.layout.station_ids) != set(truck.layout.station_ids)
                or set(model.layout.center_ids) != set(truck.layout.center_ids)
            ):
                raise ValueError("E0-A 가중치·지점·센터·공휴일을 확인하세요.")
            check_dispatch(evaluation_dispatch(other["spec"])[1])
            model.requires_grad_(False)
            policy = IndependentPolicy.from_model(model, truck.interventions)
        return cls(
            region,
            purpose,
            run_id,
            steps,
            checksum,
            truck.holidays,
            mileage,
            policy,
            spec["mileage_partner"],
            spec["predictor_version"],
            spec.get("model_period_sha256"),
            spec["independent"]["preflight_sha256"] if split.calendar else None,
        )
