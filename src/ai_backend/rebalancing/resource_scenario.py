"""저장한 E0-A를 평가할 때만 적용하는 운영 자원 진단 조건."""

from dataclasses import asdict, dataclass, replace
from datetime import date

from ai_backend.features.regions import DAEJEON, SEOUL

from .engine.citizens import M0, M1, RESPONSE_MULTIPLIERS, CitizenResponse
from .fieldops.shifts import tashu_schedule
from .fieldops.supply import STAFFING_PERCENTS, seoul_supply, verify_tashu_routes

RESOURCE_SCHEMA = "resource-v3"
# 수락률·편성을 동시에 변화시키지 않도록 서울 재탐색 대조군은 별도 실험으로 둔다.
RETRY_BEHAVIORS = {
    "retry_off": "off",
    "retry_half": "half_v1",
    "retry_nearby": "nearby",
}
BEHAVIORS = {
    "retry_off": "고갈 재탐색 없음",
    "retry_half": "고갈 재탐색 500m · 거리별 0.5배",
    "retry_nearby": "고갈 재탐색 300m · 항상 이동",
    "regional": "지역 기준 · 최대 효용",
    "nearest": "지역 기준 · 거리 우선",
    "alternate_return": "반납 계수 교체",
    "both_m1": "대여·반납 M1 가정",
}


def _sensitivities(region, behavior):
    if behavior == "both_m1":
        return M1, M1
    use_m1 = (region == SEOUL) != (behavior == "alternate_return")
    return M0, M1 if use_m1 else M0


TASHU_BEHAVIORS = {
    "regional": (M1, "distance_v1"),
    "tashu_reference": (M0, "nearby"),
    "alternate_return": (M0, "distance_v1"),
    "tashu_nearby": (M1, "nearby"),
}


def response_label(region, behavior, *, operating=False):
    if operating:
        response = ResourceScenario(region, behavior=behavior).response(
            0, operating=True
        )
        return f"M0/{'M1' if response.return_sensitivity == M1 else 'M0'} · {response.retry_profile}"
    pair = "/".join("M1" if v == M1 else "M0" for v in _sensitivities(region, behavior))
    return f"{pair} · {BEHAVIORS[behavior]}"


@dataclass(frozen=True, slots=True)
class ResourceScenario:
    region: str
    staffing_percent: int = 100
    response_multiplier: float = 1.0
    behavior: str = "regional"
    # 구판 asdict와 저장 형식에 새 키를 넣지 않는다.
    tashu_roster = None

    def __post_init__(self):
        if self.tashu_roster is not None:
            if self.region != DAEJEON:
                raise ValueError("TRK 편성은 대전 전용입니다.")
            tashu_schedule(self.tashu_roster)
        if not isinstance(self.behavior, str) or (
            self.behavior not in BEHAVIORS
            and not (self.region == DAEJEON and self.behavior in TASHU_BEHAVIORS)
        ):
            raise ValueError("등록된 시민 반응 조건을 선택하세요.")
        if self.behavior in RETRY_BEHAVIORS and (
            self.region != SEOUL or self.response_multiplier != 1
        ):
            raise ValueError("고갈 재탐색 비교는 서울·마일리지 수락 1배만 지원합니다.")
        if self.region not in (SEOUL, DAEJEON):
            raise ValueError("운영 자원 실험 지역을 확인하세요.")
        if (
            type(self.staffing_percent) is not int
            or self.staffing_percent not in STAFFING_PERCENTS
        ):
            raise ValueError("편성 유지율은 100·90·80·70% 중 하나입니다.")
        if self.region == DAEJEON and self.staffing_percent != 100:
            raise ValueError("대전은 모의 차량 1대를 유지합니다.")
        if (
            type(self.response_multiplier) not in (int, float)
            or self.response_multiplier not in RESPONSE_MULTIPLIERS
        ):
            raise ValueError("시민 반응 배율은 0·0.5·1 중 하나입니다.")

    def response(self, seed: int, *, operating=False) -> CitizenResponse:
        """독립형 B/C 진단, 학습, 평가에서 같은 지역별 R2 조건을 사용한다."""
        # 지역 기준에서 반납만 바꾸거나, 두 방향 모두 M1로 가정해 전이 영향을 본다.
        if operating:
            if self.region != DAEJEON or self.behavior not in TASHU_BEHAVIORS:
                raise ValueError("대전 운영일 시민 반응 조합을 확인하세요.")
            returns, retry = TASHU_BEHAVIORS[self.behavior]
            return CitizenResponse(
                seed=seed,
                region=self.region,
                tashu_operating=True,
                retry_profile=retry,
                maximize_utility=True,
                return_sensitivity=returns,
                response_multiplier=self.response_multiplier,
            )
        if self.tashu_roster or self.behavior not in BEHAVIORS:
            raise ValueError("대전 01시 시민 반응을 구판에서 사용할 수 없습니다.")
        rental, returns = _sensitivities(self.region, self.behavior)
        return CitizenResponse(
            seed=seed,
            region=self.region,
            retry_profile=RETRY_BEHAVIORS.get(self.behavior, "distance_v1")
            if self.region == SEOUL
            else None,
            maximize_utility=self.behavior != "nearest",
            rental_sensitivity=rental,
            return_sensitivity=returns,
            response_multiplier=self.response_multiplier,
        )

    def comparison_label(self, operating=False):
        if not operating:
            return self.label
        return f"{response_label(self.region, self.behavior, operating=True)} · 수락 {self.response_multiplier:g}배"

    @property
    def label(self):
        roster = (
            f"편성 {self.staffing_percent}%"
            if self.region == SEOUL
            else self.tashu_roster or "모의 차량 1대"
        )
        suffix = (
            ""
            if self.behavior == "regional"
            else " · "
            + response_label(
                self.region, self.behavior, operating=self.behavior not in BEHAVIORS
            )
        )
        return f"{roster} · 수락 {self.response_multiplier:g}배{suffix}"

    @classmethod
    def restore(cls, region, settings, *, legacy=False):
        keys = {"region", "staffing_percent", "response_multiplier"}
        if not legacy:
            keys.add("behavior")
            if isinstance(settings, dict) and settings.get("tashu_roster") is not None:
                keys.add("tashu_roster")
        if (
            not isinstance(settings, dict)
            or set(settings) != keys
            or settings["region"] != region
        ):
            raise ValueError("운영 자원 실험 설정과 지역을 확인하세요.")
        return (
            TashuResources(**settings)
            if "tashu_roster" in settings
            else cls(**settings)
        )

    def verify(self, day, signature, *, legacy=False):
        """실행한 엔진의 입력을 대조하고 예정 편성의 최대 가용 대수를 반환한다."""
        fleet = signature["routes"]["schedule"]
        response = signature["citizen_response"]
        expected_response = (
            CitizenResponse(
                region=self.region, response_multiplier=self.response_multiplier
            )
            if legacy
            else self.response(0, operating=bool(signature.get("operating_day")))
        )
        if (
            fleet["region"] != self.region
            or fleet["day"] != day
            or fleet["delay_percent"] != 0
            or fleet.get("staffing_percent", 100) != self.staffing_percent
            or response != expected_response.settings()
        ):
            raise ValueError("운영 자원 설정과 실제 시뮬레이션 입력이 다릅니다.")
        if self.region == DAEJEON:
            if signature.get("operating_day"):
                if legacy:
                    raise ValueError("구판 자원 조건을 대전 운영일에 쓸 수 없습니다.")
                schedule = verify_tashu_routes(
                    signature["routes"], day, roster=self.tashu_roster or "TRK-02"
                )
                return min(11, 2 * schedule.morning.drivers)
            if (
                fleet["owned"] != {"mock-1": 1}
                or fleet["schedules"]
                or fleet["supply_percent"] is not None
            ):
                raise ValueError("대전 모의 차량 설정을 확인하세요.")
            return 1
        expected = seoul_supply(
            date.fromisoformat(day), staffing_percent=self.staffing_percent
        )
        if (
            fleet["supply_percent"] != 80
            or fleet["owned"] != {k: v.owned for k, v in expected.items()}
            or fleet["schedules"]
            != {k: asdict(v.schedule()) for k, v in expected.items()}
        ):
            raise ValueError("서울 센터별 근무 편성이 다릅니다.")
        return sum(v.morning + v.afternoon for v in expected.values())


@dataclass(frozen=True, slots=True)
class TashuResources(ResourceScenario):
    """대전 운영일에서 TRK 편성을 명시한 경우에만 저장한다."""

    tashu_roster: str = "TRK-02"


def comparison_scenarios(
    target: ResourceScenario, sweep: str = "selected", *, operating=False
):
    """화면의 건수와 실제 검증에 같은 조건 목록을 사용한다."""
    region = target.region
    if target.tashu_roster and not operating:
        raise ValueError("TRK 편성은 대전 운영일 전용입니다.")
    baseline = replace(
        target, staffing_percent=100, response_multiplier=1.0, behavior="regional"
    )
    normal = replace(baseline, staffing_percent=target.staffing_percent)
    if operating and sweep in ("sensitivity", "tashu_factors"):
        if region != DAEJEON:
            raise ValueError("대전 운영일 전용 대조입니다.")
        names = (
            ("regional", "tashu_reference")
            if sweep == "sensitivity"
            else tuple(TASHU_BEHAVIORS)
        )
        return tuple(replace(baseline, behavior=k) for k in names)
    if sweep == "selected":
        cases = (baseline, normal, target)
    elif sweep == "staffing" and region == SEOUL:
        cases = tuple(ResourceScenario(region, n) for n in (100, 90, 80, 70))
    elif sweep == "retry" and region == SEOUL:
        cases = (
            baseline,
            normal,
            *(
                ResourceScenario(region, target.staffing_percent, behavior=key)
                for key in RETRY_BEHAVIORS
            ),
        )
    elif sweep == "sensitivity":
        # 편성을 바꾸지 않고 수락 강도와 기울기를 각각 바꾼다. 대전은 지역 기본이 M0/M0다.
        cases = (
            baseline,
            normal,
            ResourceScenario(region, target.staffing_percent, 0.5),
            ResourceScenario(region, target.staffing_percent, 0),
            ResourceScenario(
                region, target.staffing_percent, behavior="alternate_return"
            ),
            ResourceScenario(region, target.staffing_percent, behavior="both_m1"),
        )
    elif sweep == "candidate":
        cases = (
            baseline,
            normal,
            ResourceScenario(region, target.staffing_percent, behavior="nearest"),
        )
    elif sweep == "response":
        cases = (
            baseline,
            normal,
            ResourceScenario(region, target.staffing_percent, 0.5),
            ResourceScenario(region, target.staffing_percent, 0.0),
        )
    else:
        raise ValueError("이 지역에서 사용할 수 없는 정책 비교 조건입니다.")
    if target.tashu_roster:
        cases = tuple(
            replace(
                baseline, behavior=c.behavior, response_multiplier=c.response_multiplier
            )
            for c in cases
        )
    return tuple(dict.fromkeys(cases))
