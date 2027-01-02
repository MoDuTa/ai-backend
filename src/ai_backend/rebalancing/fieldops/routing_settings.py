"""센터별 배차 조건과 OR-Tools 탐색 비교용 설정. 모의 운영 조건은 지역별로 덮어쓴다."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import StrEnum
from math import asin, ceil, cos, isfinite, radians, sin, sqrt
from types import MappingProxyType
from typing import ClassVar

from ..contracts.state import _count
from .planning import Visit
from .shifts import DEFAULT_EMERGENCY_PERCENT

type Point = tuple[float, float]
CAPACITY = 15
DEFAULT_ROUTING_PRESET = "R02"
T08 = "T08"
SPLIT_MODES = MappingProxyType({"adaptive": "차량 여력 기반", "fixed": "고정 5대"})


@dataclass(frozen=True, slots=True)
class RoutingSettings:
    # 기본 배차의 직렬화와 판본을 보존한다. 서울 진단에서만 인스턴스 값으로 지정한다.
    setup_seconds: ClassVar[int] = 0
    distance_factor: float = 1.3
    split: int = 5
    protect_m: int = 500
    cooldown_minutes: int = 30
    next_visits: int = 3
    speed_kmh: float = 20
    service_seconds: int = 60  # 한 대당 상하차 시간
    candidate_limit: int | None = 36
    full_ms: int = 100
    partial_ms: int = 50
    emergency_percent: int = DEFAULT_EMERGENCY_PERCENT
    first_solution_strategy: str = "PARALLEL_CHEAPEST_INSERTION"
    local_search_metaheuristic: str = "GREEDY_DESCENT"
    solution_limit: int | None = 5
    emergency_penalty: int = 10_000_000
    damaged_penalty: int = 1_000_000
    normal_penalty: int = 100_000
    previous_visit_penalty: int = 500
    leg_span_cost: int = 100
    objective: str = "distance"
    partial_candidate_limit: int | None = None  # 생략하면 전체와 같은 후보 상한
    split_mode: str = "adaptive"

    def __post_init__(self):
        if not isinstance(self.split_mode, str) or self.split_mode not in SPLIT_MODES:
            raise ValueError("작업 분할 방식을 확인하세요.")
        if self.split_mode == "fixed" and self.split != 5:
            raise ValueError("고정 분할은 5대 단위입니다.")
        for n in (
            self.emergency_percent,
            self.split,
            self.service_seconds,
            self.full_ms,
            self.partial_ms,
            self.next_visits,
        ):
            if type(n) is not int or n <= 0:
                raise ValueError("분할량·작업시간·탐색 제한은 양의 정수여야 합니다.")
        for limit in (
            self.candidate_limit,
            self.partial_candidate_limit,
            self.solution_limit,
        ):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(
                    "후보 수와 해 개수 제한은 양의 정수 또는 None이어야 합니다."
                )
        if self.first_solution_strategy not in (
            "PARALLEL_CHEAPEST_INSERTION",
            "PATH_CHEAPEST_ARC",
        ):
            raise ValueError("지원하지 않는 초기 경로 생성 전략입니다.")
        if self.local_search_metaheuristic not in (
            "GREEDY_DESCENT",
            "GUIDED_LOCAL_SEARCH",
        ):
            raise ValueError("지원하지 않는 지역 탐색 전략입니다.")
        if self.objective not in ("distance", "travel_seconds"):
            raise ValueError("지원하지 않는 이동 비용 단위입니다.")
        for cost in (
            self.emergency_penalty,
            self.damaged_penalty,
            self.normal_penalty,
            self.previous_visit_penalty,
            self.leg_span_cost,
        ):
            _count(cost)
        _count(self.protect_m)
        _count(self.cooldown_minutes)
        if not 2 <= self.next_visits <= 4 or self.split > CAPACITY:
            raise ValueError("부분 갱신은 2~4곳, 분할량은 15대 이하입니다.")
        if not all(
            isfinite(x) and x > 0 for x in (self.speed_kmh, self.distance_factor)
        ):
            raise ValueError("속도와 거리 보정값을 확인하세요.")

    def with_operation(self, source: "RoutingSettings") -> "RoutingSettings":
        """탐색과 분할 방식만 교체하고 원본의 차량 운행 조건은 유지한다."""
        return replace(
            self,
            **{
                key: getattr(source, key)
                for key in (
                    "distance_factor",
                    "split",
                    "protect_m",
                    "cooldown_minutes",
                    "speed_kmh",
                    "service_seconds",
                    "emergency_percent",
                )
            },
        )

    def input_signature(self) -> dict:
        # 구형 차량 입력에는 부분 갱신 후보 상한이 별도로 없었다.
        routing = asdict(self)
        if self.partial_candidate_limit is None:
            routing.pop("partial_candidate_limit")
        return routing

    def time_limit_ms(self, full: bool) -> int:
        return self.full_ms if full else self.partial_ms

    def candidate_limit_for(self, full: bool) -> int | None:
        if not full and self.partial_candidate_limit is not None:
            return self.partial_candidate_limit
        return self.candidate_limit

    def straight_distance(self, a: Point, b: Point) -> float:
        lat, lon = map(radians, a)
        other, other_lon = map(radians, b)
        h = (
            sin((lat - other) / 2) ** 2
            + cos(lat) * cos(other) * sin((lon - other_lon) / 2) ** 2
        )
        return 12_742_000 * asin(min(1, sqrt(h)))

    def distance(self, a: Point, b: Point) -> int:
        return round(self.straight_distance(a, b) * self.distance_factor)

    def first_unit(self, visit: Visit, previous: str | None = None) -> int:
        if visit.completed_units or previous == visit.station_no:
            return self.service_seconds
        return self.service_seconds + self.setup_seconds

    def service_time(
        self, visit: Visit, first_left: int | None = None, previous: str | None = None
    ) -> int:
        # 경계에서 이월되는 것은 다음 한 대의 작업시간뿐이다.
        first = self.first_unit(visit, previous) if first_left is None else first_left
        return first + (units(visit) - 1) * self.service_seconds

    def arc_cost(self, meters: int) -> int:
        return self.travel(meters) if self.objective == "travel_seconds" else meters

    def travel(self, meters: int) -> int:
        return ceil(3.6 * meters / self.speed_kmh)


@dataclass(frozen=True, slots=True)
class SeoulRouting(RoutingSettings):
    """서울 방문시간 실험에 한해 별도 설정을 기록한다."""

    setup_seconds: int = 0

    def __post_init__(self):
        RoutingSettings.__post_init__(self)
        if type(self.setup_seconds) is not int or self.setup_seconds not in (
            0,
            180,
            300,
        ):
            raise ValueError("서울 방문 준비시간은 0·180·300초입니다.")


def units(v: Visit) -> int:
    return v.delivery + v.pickup + v.damaged


# R01은 D-FOP-33의 이동시간 기준. 미명시 벌점은 20km/h로 환산한 비교용 가정이다.
_DEFAULT = RoutingSettings()
ROUTING_PRESETS = MappingProxyType(
    {
        "R01": replace(
            _DEFAULT,
            first_solution_strategy="PATH_CHEAPEST_ARC",
            local_search_metaheuristic="GUIDED_LOCAL_SEARCH",
            full_ms=10_000,
            partial_ms=10_000,
            solution_limit=None,
            candidate_limit=None,
            objective="travel_seconds",
            emergency_penalty=1_800_000,
            damaged_penalty=180_000,
            normal_penalty=18_000,
            previous_visit_penalty=0,
            leg_span_cost=0,
        ),
        DEFAULT_ROUTING_PRESET: _DEFAULT,
        "R03": replace(_DEFAULT, full_ms=300, partial_ms=100),
        "R04": replace(
            _DEFAULT,
            local_search_metaheuristic="GUIDED_LOCAL_SEARCH",
            full_ms=500,
            partial_ms=100,
            solution_limit=None,
        ),
        # 서울 후보 수·탐색 시간 비교에서 전체 갱신만 변경했다.
        **{
            key: replace(
                _DEFAULT,
                candidate_limit=limit,
                full_ms=ms,
                partial_candidate_limit=_DEFAULT.candidate_limit,
            )
            for key, limit, ms in (
                ("R05", 72, 100),
                ("R06", 144, 100),
                ("R07", 288, 100),
                ("R08", None, 100),
                ("R09", 144, 200),
                ("R10", 144, 300),
                ("R11", 288, 300),
                ("R12", 288, 500),
            )
        },
        # 서울 T08 실험과 동일하게 후보 상한은 센터별 분할 노드 수로 센다.
        T08: replace(
            _DEFAULT,
            split_mode="fixed",
            candidate_limit=432,
            partial_candidate_limit=108,
            full_ms=100,
            partial_ms=100,
        ),
    }
)


def routing_settings(preset: str) -> RoutingSettings:
    if not isinstance(preset, str) or preset not in ROUTING_PRESETS:
        raise ValueError(f"지원하지 않는 배차 프리셋입니다: {preset}")
    return ROUTING_PRESETS[preset]


def matching_preset(settings: RoutingSettings) -> str | None:
    """차량 운행 조건은 별도로 대조하되 T08의 고정 분할은 반드시 확인한다."""
    for key, preset in ROUTING_PRESETS.items():
        if key == T08 and settings.split_mode != preset.split_mode:
            continue
        if (
            replace(preset, split_mode=settings.split_mode).with_operation(settings)
            == settings
        ):
            return key
    return None


class DispatchCadence(StrEnum):
    """정기 배차 시각은 자정에 맞춘다. 근무 시작 시에도 한 번 전체 배차한다."""

    R1 = "R1"
    R2 = "R2"
    R3 = "R3"
    R4 = "R4"
    R5 = "R5"

    @property
    def minutes(self) -> int:
        return {"R1": 10, "R2": 30, "R3": 60, "R4": 120, "R5": 120}[self]

    def due(self, at: datetime, opening: bool) -> bool:
        # R1에서는 기존 G의 5분 중간 점검도 처리한다.
        return (
            opening or self is self.R1 or (60 * at.hour + at.minute) % self.minutes == 0
        )


@dataclass(frozen=True, slots=True)
class DispatchSettings:
    """학습과 평가에서 공유하는 배차 선택. 차량 공급·근무표는 지역 설정을 따른다."""

    routing_preset: str | None = None
    cadence: DispatchCadence = DispatchCadence.R1
    routing_override: RoutingSettings | None = None
    split_mode: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "cadence", DispatchCadence(self.cadence))
        if self.routing_override is not None:
            if self.routing_preset is not None or not isinstance(
                self.routing_override, RoutingSettings
            ):
                raise ValueError("배차 프리셋과 직접 설정 중 하나만 지정하세요.")
            if self.split_mode not in (None, self.routing_override.split_mode):
                raise ValueError("직접 설정과 작업 분할 방식이 다릅니다.")
            object.__setattr__(self, "split_mode", self.routing_override.split_mode)
        else:
            if self.routing_preset is None:
                object.__setattr__(self, "routing_preset", DEFAULT_ROUTING_PRESET)
            preset = routing_settings(self.routing_preset)
            if self.split_mode is None:
                object.__setattr__(self, "split_mode", preset.split_mode)
            if self.routing_preset == T08 and self.split_mode != preset.split_mode:
                raise ValueError("T08은 고정 5대 분할만 지원합니다.")
            if (
                not isinstance(self.split_mode, str)
                or self.split_mode not in SPLIT_MODES
            ):
                raise ValueError("작업 분할 방식을 확인하세요.")

    @classmethod
    def from_training_days(cls, days: dict) -> "DispatchSettings":
        """학습일 전체에서 한 가지 배차 설정을 복원한다. R1은 주기 키를 생략한다."""
        if not isinstance(days, dict) or not days:
            raise ValueError("학습일의 배차 조건이 없습니다.")
        first = None
        for day in days.values():
            routes = day.get("routes") if isinstance(day, dict) else None
            if (
                not isinstance(routes, dict)
                or not isinstance(routes.get("routing"), dict)
                or not routes["routing"]
            ):
                raise ValueError("저장된 차량 배차 조건을 확인하세요.")
            try:
                current = (
                    RoutingSettings(**routes["routing"]),
                    DispatchCadence(routes.get("cadence", "R1")),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("저장된 차량 배차 조건을 확인하세요.") from exc
            if first is not None and current != first:
                raise ValueError("학습 날짜별 배차 조건이 서로 다릅니다.")
            first = current
        settings, cadence = first
        if key := matching_preset(settings):
            return cls(key, cadence, split_mode=settings.split_mode)
        raise ValueError("저장된 배차 알고리즘을 현재 프리셋에서 찾을 수 없습니다.")

    @property
    def routing(self) -> RoutingSettings:
        if self.routing_override is not None:
            return self.routing_override
        assert self.routing_preset is not None
        return replace(
            routing_settings(self.routing_preset), split_mode=self.split_mode
        )


DEFAULT_DISPATCH = DispatchSettings()
TASHU_DISPATCH = DispatchSettings("T08", "R1", split_mode="fixed")
