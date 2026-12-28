"""센터별 배차 조건과 OR-Tools 탐색 비교용 설정. 모의 운영 조건은 지역별로 덮어쓴다."""

from dataclasses import dataclass, replace
from math import asin, ceil, cos, isfinite, radians, sin, sqrt
from types import MappingProxyType

from ..contracts.state import _count
from .planning import Visit
from .shifts import DEFAULT_EMERGENCY_PERCENT

type Point = tuple[float, float]
CAPACITY = 15
DEFAULT_ROUTING_PRESET = "R02"


@dataclass(frozen=True, slots=True)
class RoutingSettings:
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

    def __post_init__(self):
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
        for limit in (self.candidate_limit, self.solution_limit):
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
        """동일 입력에서는 탐색만 교체하고 이미 분할·선별한 물리 조건을 유지한다."""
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

    def time_limit_ms(self, full: bool) -> int:
        return self.full_ms if full else self.partial_ms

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

    def service_time(self, visit: Visit, first_left: int | None = None) -> int:
        # 경계에서 이월되는 것은 다음 한 대의 작업시간뿐이다.
        first = self.service_seconds if first_left is None else first_left
        return first + (units(visit) - 1) * self.service_seconds

    def arc_cost(self, meters: int) -> int:
        return self.travel(meters) if self.objective == "travel_seconds" else meters

    def travel(self, meters: int) -> int:
        return ceil(3.6 * meters / self.speed_kmh)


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
    }
)


def routing_settings(preset: str) -> RoutingSettings:
    if not isinstance(preset, str) or preset not in ROUTING_PRESETS:
        raise ValueError(f"지원하지 않는 배차 프리셋입니다: {preset}")
    return ROUTING_PRESETS[preset]
