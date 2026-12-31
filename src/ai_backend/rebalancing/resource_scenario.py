"""저장한 E0-A를 평가할 때만 적용하는 운영 자원 진단 조건."""

from dataclasses import asdict, dataclass
from datetime import date

from ai_backend.features.regions import DAEJEON, SEOUL

from .engine.citizens import M0, M1, RESPONSE_MULTIPLIERS, CitizenResponse
from .fieldops.supply import STAFFING_PERCENTS, seoul_supply

RESOURCE_SCHEMA = "resource-v3"
BEHAVIORS = {"regional": "지역 기준 · 최대 효용", "nearest": "지역 기준 · 거리 우선"}


@dataclass(frozen=True, slots=True)
class ResourceScenario:
    region: str
    staffing_percent: int = 100
    response_multiplier: float = 1.0
    behavior: str = "regional"

    def __post_init__(self):
        if not isinstance(self.behavior, str) or self.behavior not in BEHAVIORS:
            raise ValueError("등록된 시민 반응 조건을 선택하세요.")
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

    def response(self, seed: int) -> CitizenResponse:
        """독립형 B/C 진단, 학습, 평가에서 같은 지역별 R2 조건을 사용한다."""
        return CitizenResponse(
            seed=seed,
            region=self.region,
            maximize_utility=self.behavior != "nearest",
            rental_sensitivity=M0,
            return_sensitivity=M1 if self.region == SEOUL else M0,
            response_multiplier=self.response_multiplier,
        )

    @property
    def label(self):
        roster = (
            f"편성 {self.staffing_percent}%"
            if self.region == SEOUL
            else "모의 차량 1대"
        )
        suffix = "" if self.behavior == "regional" else " · " + BEHAVIORS[self.behavior]
        return f"{roster} · 수락 {self.response_multiplier:g}배{suffix}"

    @classmethod
    def restore(cls, region, settings, *, legacy=False):
        keys = {"region", "staffing_percent", "response_multiplier"}
        if not legacy:
            keys.add("behavior")
        if (
            not isinstance(settings, dict)
            or set(settings) != keys
            or settings["region"] != region
        ):
            raise ValueError("운영 자원 실험 설정과 지역을 확인하세요.")
        return cls(**settings)

    def verify(self, day, signature, *, legacy=False):
        """실행한 엔진의 입력을 대조하고 예정 편성의 최대 가용 대수를 반환한다."""
        fleet = signature["routes"]["schedule"]
        response = signature["citizen_response"]
        expected_response = (
            CitizenResponse(
                region=self.region, response_multiplier=self.response_multiplier
            )
            if legacy
            else self.response(0)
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


def comparison_scenarios(target: ResourceScenario, sweep: str = "selected"):
    """화면의 건수와 실제 검증에 같은 조건 목록을 사용한다."""
    region = target.region
    baseline = ResourceScenario(region)
    normal = ResourceScenario(region, target.staffing_percent)
    if sweep == "selected":
        cases = (baseline, normal, target)
    elif sweep == "staffing" and region == SEOUL:
        cases = tuple(ResourceScenario(region, n) for n in (100, 90, 80, 70))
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
    return tuple(dict.fromkeys(cases))
