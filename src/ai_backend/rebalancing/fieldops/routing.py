"""한 센터의 방문 후보만으로 OR-Tools 용량 제약 차량 경로를 구성한다."""

from dataclasses import dataclass, field
from datetime import datetime
from math import asin, ceil, cos, isfinite, radians, sin, sqrt

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from ..contracts.state import _count, _identifier
from .planning import StationWork, Visit

type Point = tuple[float, float]
CAPACITY = 15


@dataclass(frozen=True, slots=True)
class RoutingSettings:
    distance_factor: float = 1.3
    split: int = 5
    protect_m: int = 500
    cooldown_minutes: int = 30
    next_visits: int = 3
    speed_kmh: float = 20
    service_seconds: int = 60  # 한 대당 상하차 시간
    candidate_limit: int = 36
    full_ms: int = 100
    partial_ms: int = 50
    emergency_percent: int = 250

    def __post_init__(self):
        for n in (
            self.emergency_percent,
            self.split,
            self.service_seconds,
            self.candidate_limit,
            self.full_ms,
            self.partial_ms,
            self.next_visits,
        ):
            if type(n) is not int or n <= 0:
                raise ValueError("분할량·작업시간·탐색 제한은 양의 정수여야 합니다.")
        _count(self.protect_m)
        _count(self.cooldown_minutes)
        if not 2 <= self.next_visits <= 4 or self.split > CAPACITY:
            raise ValueError("부분 갱신은 2~4곳, 분할량은 15대 이하입니다.")
        if not all(
            isfinite(x) and x > 0 for x in (self.speed_kmh, self.distance_factor)
        ):
            raise ValueError("속도와 거리 보정값을 확인하세요.")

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

    def travel(self, meters: int) -> int:
        return ceil(3.6 * meters / self.speed_kmh)


def units(v: Visit) -> int:
    return v.delivery + v.pickup + v.damaged


@dataclass(slots=True)
class Truck:
    truck_id: str
    center_id: str
    position: Point
    normal: int = 0
    damaged: int = 0
    route: tuple[Visit, ...] = ()
    service_left: int | None = None
    skipped_until: dict[str, datetime] = field(default_factory=dict)
    leg_m: int = 0
    returning: bool = False
    duty_end: datetime | None = (
        None  # 보호 작업·복귀 중에는 이전 기사의 마감을 유지한다.
    )

    def __post_init__(self):
        _identifier(self.truck_id)
        _identifier(self.center_id)
        _count(self.normal)
        _count(self.damaged)
        if self.space < 0:
            raise ValueError("정상·고장 합계가 차량 한도 15대를 초과했습니다.")

    @property
    def space(self):
        return CAPACITY - self.normal - self.damaged


def feasible_prefix(truck: Truck, visits: tuple[Visit, ...]) -> tuple[Visit, ...]:
    """예약 축소나 실제 수거 실패 후에도 뒤 작업이 다른 차량의 적재를 사용하지 않게 한다."""
    normal, space = truck.normal, truck.space
    for index, visit in enumerate(visits):
        if (
            visit.delivery > normal
            or visit.pickup + visit.damaged > space + visit.delivery
        ):
            return visits[:index]
        normal += visit.pickup - visit.delivery
        space += visit.delivery - visit.pickup - visit.damaged
    return visits


def protected_head(truck: Truck) -> tuple[Visit, ...]:
    if truck.route and (truck.route[0].started or truck.route[0].imminent):
        return truck.route[:1]
    return ()


def within_shift(
    truck: Truck,
    visits: tuple[Visit, ...],
    at: datetime,
    locations: dict[str, Point],
    depot: Point,
    settings: RoutingSettings,
) -> tuple[Visit, ...]:
    """부분 계획의 꼬리와 탐색 실패 시 이전 노선에도 센터 복귀 조건을 적용한다."""
    if truck.duty_end is None:
        return visits
    position = truck.position
    seconds = 0
    left = (truck.duty_end - at).total_seconds()
    for i, visit in enumerate(visits):
        destination = locations[visit.station_no]
        seconds += settings.travel(settings.distance(position, destination))
        left_on_first = (
            truck.service_left
            if i == 0 and truck.route and visit.visit_id == truck.route[0].visit_id
            else None
        )
        seconds += settings.service_time(visit, left_on_first)
        home = settings.travel(settings.distance(destination, depot))
        if seconds + home > left:
            return visits[:i]
        position = destination
    return visits


def candidates(
    center: str,
    work: tuple[StationWork, ...],
    at: datetime,
    trucks: list[Truck],
    settings: RoutingSettings,
) -> list[Visit]:
    """분할 후 잔여량도 별도 노드로 만든다. 한 대만 더 실을 수 있는 차량도 고려한다."""
    out = []
    for item in work:
        for kind, qty in (
            ("delivery", item.add_delivery),
            ("pickup", item.add_pickup),
            ("damaged", item.add_damaged),
        ):
            if not qty:
                continue
            available = [
                t.normal if kind == "delivery" else t.space
                for t in trucks
                if t.skipped_until.get(item.station_no, at) <= at
            ]
            # 예: 10대 요청에 정상 적재 8대이면 5·3·2대로 나눠 8대까지 처리한다.
            # 현재 여력 이후의 물량도 앞선 수거·배치로 여력이 생길 수 있어 남긴다.
            available = sorted(n for n in available if n)
            room = 0
            while qty:
                if not room:
                    room = available.pop() if available else settings.split
                n = min(qty, settings.split, room)
                out.append(
                    Visit(
                        f"{center}/{at.isoformat()}/{len(out)}",
                        center,
                        item.station_no,
                        **{kind: n},
                    )
                )
                qty -= n
                room -= n
    return out


class RoutingFailure(RuntimeError):
    """시간 초과나 해 없음. 호출자는 유효한 기존 방문으로 복귀한다."""


def solve(
    trucks: list[Truck],
    visits: list[Visit],
    previous: dict[str, tuple[Visit, ...]],
    locations: dict[str, Point],
    depot: Point,
    urgent: set[str],
    at: datetime,
    full: bool,
    settings: RoutingSettings,
) -> dict[str, tuple[Visit, ...]]:
    """후보별 미배정 비용과 거리(m)를 최소화한다. 기존 유효 방문은 먼저 검토한다."""
    locked = {}
    tail = {}
    previous_ids = set()
    for k, truck in enumerate(trucks):
        old = previous[truck.truck_id]
        head = old if full else old[: settings.next_visits]
        tail[truck.truck_id] = old[len(head) :]
        if head and (head[0].started or head[0].imminent):
            locked[k] = head[0]
        visits.extend(head)
        previous_ids.update(v.visit_id for v in head)
    if not visits:
        return {t.truck_id: () for t in trucks}
    # 대여소마다 점 하나를 계산하고 가까운 후보만 남긴 뒤 작은 거리 행렬을 만든다.
    nearest = {
        key: min(settings.distance(t.position, locations[key]) for t in trucks)
        for key in {v.station_no for v in visits}
    }

    def priority(v):
        return 0 if v.station_no in urgent and not v.damaged else 1 if v.damaged else 2

    visits.sort(
        key=lambda v: (
            v.visit_id not in previous_ids,
            priority(v),
            nearest[v.station_no],
            v.station_no,
            v.visit_id,
        )
    )
    limit = max(len(previous_ids), settings.candidate_limit)
    nodes = visits[:limit]
    # 빈 트럭 앞에 배치 후보만 남거나 만차 앞에 수거 후보만 남지 않게 한다.
    # 기존 방문은 자르지 않고 처음 출발할 수 있는 가장 가까운 후보를 포함한다.
    for truck in trucks:

        def can_start(v, t=truck):
            return t.skipped_until.get(v.station_no, at) <= at and bool(
                feasible_prefix(t, (v,))
            )

        if not any(can_start(v) for v in nodes):
            extra = next((v for v in visits[limit:] if can_start(v)), None)
            if extra is not None:
                nodes.append(extra)
    starts = [len(nodes) + i for i in range(len(trucks))]
    points = (
        [locations[v.station_no] for v in nodes]
        + [t.position for t in trucks]
        + [depot]
    )
    manager = pywrapcp.RoutingIndexManager(
        len(points), len(trucks), starts, [len(points) - 1] * len(trucks)
    )
    model = pywrapcp.RoutingModel(manager)
    distance = [[settings.distance(a, b) for b in points] for a in points]
    model.SetArcCostEvaluatorOfAllVehicles(model.RegisterTransitMatrix(distance))
    padding = [0] * (len(trucks) + 1)
    # 두 개의 누적 차원을 함께 제한해야 고장 자전거를 정상 재고로 배치하지 않는다.
    for name, demand, loads in (
        ("normal", [v.pickup - v.delivery for v in nodes], [t.normal for t in trucks]),
        (
            "total",
            [v.pickup + v.damaged - v.delivery for v in nodes],
            [t.normal + t.damaged for t in trucks],
        ),
    ):
        model.AddDimension(
            model.RegisterUnaryTransitVector(demand + padding), 0, CAPACITY, False, name
        )
        dim = model.GetDimensionOrDie(name)
        for k, load in enumerate(loads):
            dim.CumulVar(model.Start(k)).SetValue(load)
    services = [units(v) * settings.service_seconds for v in nodes] + padding
    for k, visit in locked.items():
        if trucks[k].service_left is not None:
            services[nodes.index(visit)] = settings.service_time(
                visit, trucks[k].service_left
            )
    durations = [
        [settings.travel(d) + services[i] for d in row]
        for i, row in enumerate(distance)
    ]
    model.AddDimension(model.RegisterTransitMatrix(durations), 0, 7200, True, "seconds")
    # 종점은 소속 센터다. 같은 센터 안에서도 기사마다 복귀 시한이 다르다.
    seconds = model.GetDimensionOrDie("seconds")
    for k, truck in enumerate(trucks):
        if truck.duty_end is not None:
            remaining = int((truck.duty_end - at).total_seconds())
            seconds.CumulVar(model.End(k)).SetMax(max(0, remaining))
    model.AddConstantDimension(
        1, len(nodes) + 1 if full else settings.next_visits + 1, True, "legs"
    )
    model.GetDimensionOrDie("legs").SetGlobalSpanCostCoefficient(100)
    for i, visit in enumerate(nodes):
        idx = manager.NodeToIndex(i)
        penalty = (10_000_000, 1_000_000, 100_000)[priority(visit)] * units(visit)
        model.AddDisjunction(
            [idx], penalty + (500 if visit.visit_id in previous_ids else 0)
        )
        for k, truck in enumerate(trucks):
            if truck.skipped_until.get(visit.station_no, at) > at:
                model.VehicleVar(idx).RemoveValue(k)
    for k, visit in locked.items():
        model.NextVar(model.Start(k)).SetValue(manager.NodeToIndex(nodes.index(visit)))
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GREEDY_DESCENT
    )
    params.solution_limit = 5
    params.time_limit.FromMilliseconds(
        settings.full_ms if full else settings.partial_ms
    )
    solution = model.SolveWithParameters(params)
    if solution is None:
        raise RoutingFailure(
            "timeout"
            if model.status()
            == routing_enums_pb2.RoutingSearchStatus.ROUTING_FAIL_TIMEOUT
            else "no_solution"
        )
    result = {}
    for k, truck in enumerate(trucks):
        route = []
        index = solution.Value(model.NextVar(model.Start(k)))
        while not model.IsEnd(index):
            route.append(nodes[manager.IndexToNode(index)])
            index = solution.Value(model.NextVar(index))
        # 부분 갱신에서 범위 밖의 기존 방문 순서를 유지하되 적재 제약은 다시 확인한다.
        result[truck.truck_id] = feasible_prefix(
            truck, tuple(route) + tail[truck.truck_id]
        )
    return result
