"""한 센터의 방문 후보만으로 OR-Tools 용량 제약 차량 경로를 구성한다."""

from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from time import perf_counter

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from ..contracts.state import _count, _identifier
from .planning import StationWork, Visit
from .routing_settings import CAPACITY, Point, RoutingSettings, SeoulRouting, units


def search_parameters(settings: RoutingSettings, *, full: bool):
    """매 탐색마다 독립된 파라미터를 만들고 None이면 OR-Tools 기본 해 제한을 쓴다."""
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.Value.Value(
            settings.first_solution_strategy
        )
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.Value.Value(
            settings.local_search_metaheuristic
        )
    )
    if settings.solution_limit is not None:
        params.solution_limit = settings.solution_limit
    params.time_limit.FromMilliseconds(settings.time_limit_ms(full))
    return params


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

    # 휴게 전 상하차 완료 시각. 구판 차량의 입력 해시(repr)는 그대로 둔다.
    work_until: datetime | None = field(default=None, repr=False)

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


def physical_stops(route: tuple[Visit, ...]) -> tuple[tuple[Visit, ...], ...]:
    """표시·측정에서만 같은 지점 연속 방문을 묶고 작업별 QR·승계 번호를 보존한다."""
    return tuple(
        tuple(group) for _, group in groupby(route, key=lambda v: v.station_no)
    )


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
    position = truck.position
    seconds = 0
    left = 7200
    if truck.duty_end is not None:
        left = min(left, (truck.duty_end - at).total_seconds())
    for i, visit in enumerate(visits):
        destination = locations[visit.station_no]
        seconds += settings.travel(settings.distance(position, destination))
        left_on_first = (
            truck.service_left
            if i == 0 and truck.route and visit.visit_id == truck.route[0].visit_id
            else None
        )
        seconds += settings.service_time(
            visit, left_on_first, visits[i - 1].station_no if i else None
        )
        home = settings.travel(settings.distance(destination, depot))
        if truck.work_until and seconds > (truck.work_until - at).total_seconds():
            return visits[:i]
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
    """신규 수량만 분할한다. 고정 방식에서는 현재 차량 여력으로 묶음을 쪼개지 않는다."""
    out = []
    for item in work:
        for kind, qty in (
            ("delivery", item.add_delivery),
            ("pickup", item.add_pickup),
            ("damaged", item.add_damaged),
        ):
            if not qty:
                continue
            available = (
                []
                if settings.split_mode == "fixed"
                else [
                    t.normal if kind == "delivery" else t.space
                    for t in trucks
                    if t.skipped_until.get(item.station_no, at) <= at
                ]
            )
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
    *,
    stats: dict | None = None,
) -> dict[str, tuple[Visit, ...]]:
    """후보별 미배정 비용과 이동 비용을 최소화한다. 작업 시간은 시간 제약에만 쓴다."""
    setup_started = perf_counter() if stats is not None else None
    visits = list(visits)
    locked = {}
    tail = {}
    previous_ids = set()
    owners = {}
    for k, truck in enumerate(trucks):
        old = previous[truck.truck_id]
        head = old if full else old[: settings.next_visits]
        tail[truck.truck_id] = old[len(head) :]
        if head and (head[0].started or head[0].imminent):
            locked[k] = head[0]
        if not full and truck.work_until is not None:
            owners.update((v.visit_id, k) for v in head)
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

    locked_owner = {v.visit_id: trucks[k].truck_id for k, v in locked.items()}
    visits.sort(
        key=lambda v: (
            v.visit_id not in locked_owner,
            v.visit_id not in owners,
            priority(v),
            v.visit_id not in previous_ids,
            nearest[v.station_no],
            v.station_no,
            v.visit_id,
        )
    )
    cap = settings.candidate_limit_for(full)
    limit = len(visits) if cap is None else max(len(locked_owner), cap)
    limit = max(limit, len(owners.keys() | locked_owner.keys()))
    nodes = visits[:limit]
    # 빈 트럭 앞에 배치 후보만 남거나 만차 앞에 수거 후보만 남지 않게 한다.
    # 다른 차량에 고정된 첫 방문은 이 차량의 출발 후보로 셀 수 없다.
    for truck in trucks:

        def can_start(v, t=truck):
            if v.visit_id in owners and trucks[owners[v.visit_id]] is not t:
                return False
            if locked_owner.get(v.visit_id, t.truck_id) != t.truck_id:
                return False
            if t.work_until and not within_shift(
                t, (v,), at, locations, depot, settings
            ):
                return False
            return t.skipped_until.get(v.station_no, at) <= at and bool(
                feasible_prefix(t, (v,))
            )

        if not any(can_start(v) for v in nodes):
            extra = next((v for v in visits[limit:] if can_start(v)), None)
            if extra is not None:
                nodes.append(extra)
    if stats is not None:
        stats.update(
            nodes=len(nodes),
            excluded_units=sum(map(units, visits)) - sum(map(units, nodes)),
        )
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
    costs = (
        distance
        if settings.objective == "distance"
        else [[settings.arc_cost(d) for d in row] for row in distance]
    )
    model.SetArcCostEvaluatorOfAllVehicles(model.RegisterTransitMatrix(costs))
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
    if settings.setup_seconds:
        # 준비시간은 방문 노드가 아닌 지점으로 진입하는 간선에 더한다.
        for i, row in enumerate(durations):
            for j, v in enumerate(nodes):
                if i < len(nodes) and nodes[i].station_no == v.station_no:
                    continue
                if (
                    i in starts
                    and trucks[i - len(nodes)].service_left is not None
                    and locked.get(i - len(nodes)) == v
                ):
                    continue
                row[j] += settings.first_unit(v) - settings.service_seconds
    model.AddDimension(model.RegisterTransitMatrix(durations), 0, 7200, True, "seconds")
    # 종점은 소속 센터다. 같은 센터 안에서도 기사마다 복귀 시한이 다르다.
    seconds = model.GetDimensionOrDie("seconds")
    for k, truck in enumerate(trucks):
        if truck.duty_end is not None:
            remaining = int((truck.duty_end - at).total_seconds())
            seconds.CumulVar(model.End(k)).SetMax(max(0, remaining))
    # 휴게는 마지막 작업까지, 복귀는 위 seconds 차원에서 별도로 제한한다.
    if any(t.work_until and t.work_until != t.duty_end for t in trucks):
        work = [row[:-1] + [services[i]] for i, row in enumerate(durations)]
        model.AddDimension(model.RegisterTransitMatrix(work), 0, 7200, True, "work")
        dimension = model.GetDimensionOrDie("work")
        for k, t in enumerate(trucks):
            if t.work_until:
                dimension.CumulVar(model.End(k)).SetMax(
                    max(0, int((t.work_until - at).total_seconds()))
                )
    model.AddConstantDimension(
        1, len(nodes) + 1 if full else settings.next_visits + 1, True, "legs"
    )
    model.GetDimensionOrDie("legs").SetGlobalSpanCostCoefficient(settings.leg_span_cost)
    penalties = (
        settings.emergency_penalty,
        settings.damaged_penalty,
        settings.normal_penalty,
    )
    for i, visit in enumerate(nodes):
        idx = manager.NodeToIndex(i)
        penalty = penalties[priority(visit)] * units(visit)
        if visit.visit_id in previous_ids:
            penalty += settings.previous_visit_penalty
        if visit.visit_id in owners:
            model.VehicleVar(idx).SetValue(owners[visit.visit_id])
        else:
            model.AddDisjunction([idx], penalty)
        for k, truck in enumerate(trucks):
            if truck.skipped_until.get(visit.station_no, at) > at:
                model.VehicleVar(idx).RemoveValue(k)
    for k, visit in locked.items():
        model.NextVar(model.Start(k)).SetValue(manager.NodeToIndex(nodes.index(visit)))
    params = search_parameters(settings, full=full)
    before = perf_counter()
    try:
        solution = model.SolveWithParameters(params)
    finally:
        if stats is not None:
            stats["search_ms"] = (perf_counter() - before) * 1000
            stats["setup_ms"] = (before - setup_started) * 1000
            stats["solver_status"] = routing_enums_pb2.RoutingSearchStatus.Value.Name(
                model.status()
            )
    if solution is None:
        raise RoutingFailure(
            "timeout"
            if model.status()
            == routing_enums_pb2.RoutingSearchStatus.ROUTING_FAIL_TIMEOUT
            else "no_solution"
        )
    if stats is not None and isinstance(settings, SeoulRouting):
        stats["objective"] = solution.ObjectiveValue()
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
