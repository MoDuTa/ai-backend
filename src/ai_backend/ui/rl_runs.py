"""지역별 강화학습 탭의 로컬 실행 목록. 모델 텐서나 학습 의존성을 읽지 않는다."""

import json
import re
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

from ai_backend.rebalancing.date_split import check_split_version
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.engine.mileage import (
    DEFAULT_MONTHLY_BUDGET,
    experiment_limits,
)
from ai_backend.rebalancing.experiment_settings import (
    DEFAULT_EXPERIMENT,
    TRUCK_EXPERIMENT,
    Experiment,
)
from ai_backend.rebalancing.fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    ROUTING_PRESETS,
    DispatchSettings,
    RoutingSettings,
)
from ai_backend.rebalancing.regions import SEOUL, get_region
from ai_backend.rebalancing.training_device import DEVICES
from ai_backend.rebalancing.truck_partner import MileageReference
from ai_backend.rebalancing.version import DEVELOPMENT, check_checkpoint, check_purpose


@dataclass(frozen=True)
class RunRequest:
    run_id: str
    policy: str
    first: date
    last: date
    seed: int
    steps: int
    completed: int = 0
    region: str = SEOUL
    budget: int | None = DEFAULT_MONTHLY_BUDGET
    model_id: str | None = None
    models_dir: Path = Path("data/models")
    intercept: float | None = -1.5
    experiment: Experiment = DEFAULT_EXPERIMENT
    device: str = "auto"
    purpose: str = DEVELOPMENT
    split_version: str = "v001"
    selected_days: tuple[date, ...] | None = None
    split_id: str | None = None
    mileage_partner: MileageReference | None = None
    dispatch: DispatchSettings = DEFAULT_DISPATCH

    def __post_init__(self):
        check_purpose(self.purpose)
        check_split_version(self.split_version)
        if self.split_id is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.split_id
        ):
            raise ValueError("날짜표 내용 식별자를 확인하세요.")
        if self.device not in DEVICES:
            raise ValueError("학습 장치를 확인하세요.")
        if (
            not isinstance(self.dispatch, DispatchSettings)
            or self.dispatch.routing_override is not None
        ):
            raise ValueError(
                "학습 화면에서 지원하는 배차 알고리즘과 주기를 선택하세요."
            )
        area = get_region(self.region)
        area.run_path(self.run_id)
        if self.mileage_partner is not None:
            if self.policy != "T" or not isinstance(
                self.mileage_partner, MileageReference
            ):
                raise ValueError("고정 E0-A는 T에서만 선택할 수 있습니다.")
            area.run_path(self.mileage_partner.run_id)
        if area.mileage_only and self.policy not in ("E", "E0-A", "T"):
            raise ValueError(
                f"{area.label}은 마일리지 정책 E와 독립형 E0-A·T를 지원합니다."
            )
        if self.policy in ("E0-A", "T"):
            baseline = TRUCK_EXPERIMENT if self.policy == "T" else DEFAULT_EXPERIMENT
            if (
                self.model_id is not None
                or self.intercept != -1.5
                or self.experiment.lead_minutes != 2
                or self.experiment.weights != baseline.weights
                or self.experiment.trucks_per_center != 1
            ):
                raise ValueError(
                    f"{self.policy}의 2분 마감·R2·기준 보상·차량·과거 평균 설정을 확인하세요."
                )
            object.__setattr__(self, "budget", None if self.policy == "E0-A" else 0)
        else:
            experiment_limits(self.budget)
        CitizenResponse(self.seed, self.intercept)
        if self.model_id is not None and not re.fullmatch(
            r"model-[0-9a-f]{64}", self.model_id
        ):
            raise ValueError("120분 모델 C의 식별자를 확인하세요.")
        if (
            self.policy not in ("E", "F", "E0-A", "T")
            or type(self.first) is not date
            or type(self.last) is not date
            or self.first > self.last
        ):
            raise ValueError("모델과 학습 날짜 순서를 확인하세요.")
        if self.selected_days is not None:
            days = tuple(self.selected_days)
            if (
                not days
                or any(
                    type(day) is not date or not self.first <= day <= self.last
                    for day in days
                )
                or len(set(days)) != len(days)
            ):
                raise ValueError("선택한 학습일의 범위와 중복 여부를 확인하세요.")
            object.__setattr__(self, "selected_days", tuple(sorted(days)))
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("시드는 0~4,294,967,295 사이의 정수로 입력하세요.")
        if type(self.steps) is not int or self.steps <= self.completed:
            raise ValueError(
                f"누적 목표는 {self.completed:,}단계보다 큰 정수여야 합니다."
            )

    @property
    def days(self):
        if self.selected_days is not None:
            return self.selected_days
        return tuple(
            self.first + timedelta(days=i)
            for i in range((self.last - self.first).days + 1)
        )


@dataclass(frozen=True)
class SavedRun:
    run_id: str
    steps: int
    spec: dict
    updates: list[dict]
    checksum: str
    modified: float
    device_label: str = "CPU"

    @property
    def policy(self):
        return self.spec["policy"]["policy"]

    @property
    def days(self):
        return sorted(self.spec["inputs"]["days"])

    @property
    def budget(self) -> int | None:
        days = self.spec["inputs"]["days"]
        if not isinstance(days, dict):
            raise TypeError("날짜별 입력 명세가 없습니다.")
        if self.policy == "E0-A":
            return None
        if self.policy == "T":
            return 0
        limits = {day["limits"].get("city_monthly") for day in days.values()}
        if len(limits) != 1:
            raise ValueError("날짜별 도시 월 예산이 서로 다릅니다.")
        return limits.pop()

    @property
    def has_date_split(self) -> bool:
        split = self.spec.get("date_split")
        return (
            isinstance(split, dict)
            and isinstance(split.get("version"), str)
            and isinstance(split.get("split_id"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", split["split_id"]))
        )

    @property
    def budget_label(self) -> str:
        if self.policy == "E0-A":
            return "학습 · 지자체 예산 제한 없음 · 개인 한도 적용"
        if self.policy == "T":
            return "월 예산표 · " + ", ".join(
                f"{m} {a:,}P"
                for m, a in sorted(
                    {
                        (d[:7], row["limits"]["city_monthly"])
                        for d, row in self.spec["inputs"]["days"].items()
                    }
                )
            )
        budget = self.budget
        return (
            f"월 예산 {budget:,}P"
            if budget is not None
            else "월 예산 미설정 · 이전 학습"
        )

    @property
    def experiment(self):
        return Experiment(**self.spec.get("experiment", {}))

    @property
    def intercept(self):
        return self.spec["inputs"]["days"][self.days[0]].get("citizen_intercept", -1.5)

    @property
    def dispatch(self) -> DispatchSettings:
        # 기존 실행 명세의 차량 입력에서 프리셋을 식별한다. 날짜별 입력 전체는
        # 학습 재개 시 엔진이 다시 대조한다.
        routes = self.spec["inputs"]["days"][self.days[0]].get("routes")
        if routes is None:
            return DEFAULT_DISPATCH
        if (
            not isinstance(routes, dict)
            or not isinstance(routes.get("routing"), dict)
            or not routes["routing"]
        ):
            raise ValueError("저장된 차량 배차 조건을 확인하세요.")
        settings = RoutingSettings(**routes["routing"])
        for key, preset in ROUTING_PRESETS.items():
            if preset.with_operation(settings) == settings:
                return DispatchSettings(
                    key, routes.get("cadence", DEFAULT_DISPATCH.cadence)
                )
        raise ValueError("저장된 배차 알고리즘을 현재 프리셋에서 찾을 수 없습니다.")

    def request(
        self, target: int, *, models_dir=Path("data/models"), device="auto"
    ) -> RunRequest:
        budget = self.budget
        if budget is None and self.policy != "E0-A":
            raise ValueError(
                "도시 예산 없이 학습한 이전 기록입니다. 새 학습을 시작하세요."
            )
        if not self.has_date_split:
            raise TypeError("날짜표 판본이 없는 이전 기록입니다. 새 학습을 시작하세요.")
        split = self.spec["date_split"]
        if self.spec["inputs"]["max_steps"] != 144:
            raise ValueError(
                "하루 144단계로 저장한 실행만 화면에서 재개할 수 있습니다."
            )
        days = tuple(date.fromisoformat(day) for day in self.days)
        return RunRequest(
            self.run_id,
            self.policy,
            days[0],
            days[-1],
            self.spec["seed"],
            target,
            self.steps,
            self.spec.get("region", SEOUL),
            budget,
            self.spec["predictor_version"].removeprefix("model-c:")
            if self.spec["predictor_version"].startswith("model-c:")
            else None,
            models_dir,
            self.intercept,
            self.experiment,
            device=device,
            purpose=self.spec["purpose"],
            split_version=split.get("version"),
            selected_days=days,
            split_id=split.get("split_id"),
            dispatch=self.dispatch,
            mileage_partner=MileageReference.parse(self.spec["mileage_partner"])
            if self.policy == "T"
            else None,
        )

    def reward(self, update):
        # 모델을 만들 당시의 가중치를 사용한다. 표시 단위는 전역 10분당 평균이다.
        return (
            -sum(
                update["seoul"][key] * weight
                for key, weight in self.spec["rewards"].items()
            )
            / update["steps"]
        )


def read_latest(folder: Path, *, region: str = SEOUL) -> SavedRun | None:
    """미완성 임시 폴더를 제외한다. 손상된 최신 단계를 이전 것으로 대체하지 않는다."""
    if folder != get_region(region).run_path(folder.name):
        raise ValueError("잘못된 실행 경로")
    steps = max(
        (
            int(p.name[5:])
            for p in folder.iterdir()
            if re.fullmatch(r"step-[0-9]{9,}", p.name)
        ),
        default=0,
    )
    if not steps:
        return None
    path = folder / f"step-{steps:09d}"
    manifest = path / "manifest.json"
    marker = path / "COMPLETE"
    for file in (manifest, marker, path / "policy.pt", path / "resume.pt"):
        if file.resolve() != file or not file.is_file():
            raise ValueError("저장 파일 누락 또는 경로 오류")
    data = manifest.read_bytes()
    if sha256(data).hexdigest() != marker.read_text(encoding="ascii"):
        raise ValueError("명세 체크섬 불일치")
    record = json.loads(data)
    check_checkpoint(record, region)
    if (
        record["local_only"] is not True
        or record["run_id"] != folder.name
        or record["steps"] != steps
        or sum(u["steps"] for u in record["updates"]) != steps
    ):
        raise ValueError("실행 기록 불일치")
    saved = SavedRun(
        folder.name,
        steps,
        record["spec"],
        record["updates"],
        record["sha256"]["policy.pt"],
        manifest.stat().st_mtime,
        device_label=record.get("device_label", "CPU"),
    )
    if saved.policy not in ("E", "F", "E0-A", "T") or not saved.days:
        raise ValueError("지원하지 않는 정책 또는 학습 날짜")
    if saved.budget is not None:
        experiment_limits(saved.budget)
    return saved


def prediction_models(models_dir, drive, region):
    from ai_backend.training.model_catalog import list_model_runs, model_labels

    from .rl_compatibility import saved_model

    rows, _ = list_model_runs(models_dir, drive, region=region)
    rows = [row for row in rows if saved_model(row).compatible]
    return model_labels(rows), {r.identity: r.folder for r in rows}


def list_runs(region: str = SEOUL) -> tuple[list[SavedRun], list[str]]:
    root = get_region(region).directory("runs")
    if not root.exists():
        return [], []
    runs, errors = [], []
    for path in root.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            if saved := read_latest(path, region=region):
                runs.append(saved)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            errors.append(f"{path.name} · {exc}")
    return sorted(runs, key=lambda r: r.modified, reverse=True), errors
