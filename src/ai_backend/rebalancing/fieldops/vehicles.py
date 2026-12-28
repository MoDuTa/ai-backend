"""센터별 최적화 결과를 10분 구간의 이동과 작업 완료 사건으로 변환한다."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from time import perf_counter

from ..contracts import PolicyDecision, TruckTask
from ..contracts.state import PendingWork
from ..engine import EventResult, Outcome, TruckCompletion
from ..engine.dispatch_history import DispatchHistory
from ..engine.events import EventQueue
from ..engine.network import Interval
from .goals import TruckGoal, policy_goals
from .planning import StationWork, Visit, plan_work
from .routing import (
    Point,
    RoutingFailure,
    RoutingSettings,
    Truck,
    candidates,
    feasible_prefix,
    solve,
    units,
)


@dataclass(frozen=True, slots=True)
class CenterReport:
    at: datetime
    center_id: str
    status: str
    seconds: float
    over_budget: bool
    unassigned: int
    kept_previous: bool
    changed_routes: int


@dataclass(frozen=True, slots=True)
class VehicleEvent:
    at: datetime
    truck_id: str
    kind: str
    station_no: str | None
    meters: int
    normal: int
    damaged: int
    position: Point


def _task(truck: Truck, visit: Visit) -> TruckTask:
    return TruckTask(
        truck.truck_id, visit.station_no, visit.delivery, visit.pickup, visit.damaged
    )


def _replay_routes(saved, available, previous, pending):
    """수량과 센터는 이번 입력에서 재계산한 방문을 사용하고 배정 순서만 복원한다."""
    if saved.keys() != previous.keys():
        raise ValueError("재개 시 배차 차량 목록이 달라졌습니다.")
    candidates_by_id = {v.visit_id: v for v in pending}
    for visits in previous.values():
        candidates_by_id.update((v.visit_id, v) for v in visits)
    routes = {}
    for truck in available:
        key = truck.truck_id
        try:
            route = tuple(candidates_by_id.pop(visit_id) for visit_id in saved[key])
        except KeyError as exc:
            raise ValueError("저장된 배차 방문이 누락되거나 중복됐습니다.") from exc
        if route != feasible_prefix(truck, route):
            raise ValueError("저장된 방문과 현재 차량 적재량이 맞지 않습니다.")
        routes[key] = route
    return routes


class VehicleFleet:
    """실행 하나에만 연결한다. 차량별 이전 노선과 미완료 작업을 다음 결정까지 유지한다."""

    def __init__(
        self,
        trucks: list[Truck],
        depots: dict[str, Point],
        locations: dict[str, Point],
        settings: RoutingSettings | None = None,
    ):
        self.settings = settings or RoutingSettings()
        self.depots = dict(depots)
        self.locations = dict(locations)
        self.trucks = {t.truck_id: t for t in trucks}
        if len(self.trucks) != len(trucks):
            raise ValueError("차량 번호가 중복되었습니다.")
        self.groups = {key: [] for key in depots}
        for t in sorted(trucks, key=lambda truck: truck.truck_id):
            if t.center_id not in self.groups:
                raise ValueError("차량의 소속 센터 위치가 필요합니다.")
            self.groups[t.center_id].append(t)
        for lat, lon in [
            *depots.values(),
            *locations.values(),
            *(t.position for t in trucks),
        ]:
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("위도·경도 범위를 확인하세요.")
        self.step_distance_m: Counter[str] = Counter()
        self.new_assignments: tuple[TruckTask, ...] = ()
        self.metrics = Counter(
            distance_m=0,
            empty_m=0,
            return_m=0,
            cancelled_m=0,
            failed_units=0,
            blocked_units=0,
            damaged_collected=0,
            damaged_unloaded=0,
        )
        self.dispatch_history: DispatchHistory | None = None
        self.reports: list[CenterReport] = []
        self.events: list[VehicleEvent] = []
        self._unloads = []
        self._last_at = None

    def input_signature(self) -> dict:
        from hashlib import sha256

        return {
            "routing": asdict(self.settings),
            "network_sha256": sha256(
                repr(
                    (
                        sorted(self.depots.items()),
                        sorted(self.locations.items()),
                        sorted(self.trucks.items()),
                    )
                ).encode()
            ).hexdigest(),
        }

    def skip(self, truck_id: str, station_no: str, at: datetime) -> None:
        """다음 결정 전에 호출한다. 건너뛴 차량에만 재할당 유예를 적용한다."""
        truck = self.trucks[truck_id]
        if any(v.started and v.station_no == station_no for v in truck.route):
            raise ValueError("작업 중인 방문은 건너뛸 수 없습니다.")
        truck.skipped_until[station_no] = at + timedelta(
            minutes=self.settings.cooldown_minutes
        )

    def _check_loads(self, decision):
        centers = decision.observation.snapshot.centers
        if set(self.groups) != {c.center_id for c in centers}:
            raise ValueError("권역과 센터 목록이 다릅니다.")
        for center in centers:
            trucks = self.groups[center.center_id]
            expected = (
                len(trucks),
                sum(t.normal for t in trucks),
                sum(t.damaged for t in trucks),
                sum(t.space for t in trucks),
            )
            actual = (
                center.active_trucks,
                center.bikes_on_trucks,
                center.damaged_on_trucks,
                center.free_slots,
            )
            if actual != expected:
                raise ValueError(
                    f"{center.center_id} 차량별 적재량과 센터 합계가 다릅니다."
                )

    def dispatch_at(self, decision, actual):
        # 목표는 마감 시점에 고정한다. 배차 시에는 실제 차량 적재·잔량·재고로 실행 가능성을 확인한다.
        goals = policy_goals(decision)
        observation = replace(decision.observation, snapshot=actual)
        return self.dispatch(PolicyDecision(observation, {}), goals=goals)

    def dispatch(
        self,
        decision: PolicyDecision,
        *,
        checked_at: datetime | None = None,
        goals: dict[str, TruckGoal] | None = None,
        full_plan: bool | None = None,
    ) -> dict[str, tuple[TruckTask, ...]]:
        self._check_loads(decision)
        snapshot = decision.observation.snapshot
        at = checked_at or snapshot.at
        if at not in (snapshot.at, snapshot.at + timedelta(minutes=5)):
            raise ValueError("배차 점검은 결정 시각 또는 5분 뒤에만 가능합니다.")
        if self._last_at is not None and at <= self._last_at:
            raise ValueError("이미 처리한 배차 시각입니다.")
        visits = []
        for truck in self.trucks.values():
            for i, visit in enumerate(truck.route):
                if visit.center_id != truck.center_id:
                    raise ValueError("소속 센터 밖의 차량 방문입니다.")
                near = (
                    i == 0
                    and self.settings.distance(
                        truck.position, self.locations[visit.station_no]
                    )
                    <= self.settings.protect_m
                )
                visits.append(replace(visit, imminent=near))
        work = plan_work(
            decision,
            visits,
            damaged={s.station_no: s.damaged for s in snapshot.stations if s.damaged},
            goals=goals,
            checked_at=at,
        )
        self._last_at = at
        result = {}
        previous_ids = {visit.visit_id for visit in visits}
        assigned = []
        for center, items in work.by_center.items():
            self._plan_center(
                center, items, at, work.full_plan if full_plan is None else full_plan
            )
            tasks = []
            for truck in self.groups[center]:
                for visit in truck.route:
                    task = _task(truck, visit)
                    tasks.append(task)
                    # 다른 차량에 인계된 잔량도 최초 방문 ID가 같으면 새 배정이 아니다.
                    if visit.visit_id not in previous_ids:
                        assigned.append(task)
            result[center] = tuple(tasks)
        self.new_assignments = tuple(assigned)
        return result

    def _plan_center(
        self, center: str, items: tuple[StationWork, ...], at: datetime, full: bool
    ):
        begin = perf_counter()
        retained = {v.visit_id: v for item in items for v in item.retained}
        previous = {}
        available = []
        for t in self.groups[center]:
            # 이미 돌아가는 차량은 소속 센터에서 고장을 하차한 뒤에만 다시 배정한다.
            if t.returning:
                continue
            available.append(t)
            previous[t.truck_id] = tuple(
                retained[v.visit_id]
                for v in t.route
                if v.visit_id in retained
                and t.skipped_until.get(v.station_no, at) <= at
            )
        pending = candidates(center, items, at, available, self.settings)
        # 건너뛴 방문 잔량은 같은 센터의 다른 차량이 가져갈 수 있다.
        kept_ids = {v.visit_id for route in previous.values() for v in route}
        pending.extend(
            replace(v, imminent=False)
            for key, v in retained.items()
            if key not in kept_ids
        )
        required = sum(units(v) for v in retained.values()) + sum(
            i.add_delivery + i.add_pickup + i.add_damaged for i in items
        )
        history = self.dispatch_history
        saved = history.next_saved(at, center, full) if history is not None else None
        status = "ok"
        if saved is not None:
            routes = _replay_routes(saved["routes"], available, previous, pending)
            status = saved["status"]
        elif not available:
            routes = {}
            status = "no_vehicle" if required else "idle"
        else:
            urgent = {i.station_no for i in items if i.need.source == "emergency"}
            valid = [v for v in pending if v.station_no in self.locations]
            if len(valid) < len(pending):
                status = "missing_coordinates"
            try:
                routes = solve(
                    available,
                    valid,
                    previous,
                    self.locations,
                    self.depots[center],
                    urgent,
                    at,
                    full,
                    self.settings,
                )
            except (RuntimeError, TimeoutError) as exc:
                if isinstance(exc, TimeoutError):
                    status = "timeout"
                else:
                    status = (
                        str(exc) if isinstance(exc, RoutingFailure) else "solver_error"
                    )
                routes = {
                    t.truck_id: feasible_prefix(t, previous[t.truck_id])
                    for t in available
                }

        if history is not None and saved is None:
            # 타임아웃 시 채택한 기존 경로도 실제로 사용한 결정이다.
            history.record(at, center, full, status, routes)
        changed = 0
        assigned = 0
        preserved = False
        for t in available:
            route = routes[t.truck_id]
            if route != t.route:
                changed += 1
            if t.route and (not route or route[0].visit_id != t.route[0].visit_id):
                self.metrics["cancelled_m"] += t.leg_m
                self._record(t, at, "cancel", t.route[0].station_no, t.leg_m)
                t.leg_m = 0
                t.service_left = None
            t.route = route
            assigned += sum(units(v) for v in route)
            preserved |= any(v.visit_id in kept_ids for v in route)
        elapsed = perf_counter() - begin
        budget_ms = self.settings.full_ms if full else self.settings.partial_ms
        self.reports.append(
            CenterReport(
                at,
                center,
                status,
                elapsed,
                elapsed * 1000 > budget_ms,
                required - assigned,
                preserved,
                changed,
            )
        )

    def _record(
        self, t: Truck, at: datetime, kind: str, station: str | None, meters: int
    ):
        self.events.append(
            VehicleEvent(
                at, t.truck_id, kind, station, meters, t.normal, t.damaged, t.position
            )
        )

    def start(self, queue: EventQueue, at: datetime, stop: datetime):
        self.step_distance_m.clear()
        self._queue = queue
        self._stop = stop
        for t in self.trucks.values():
            self._advance(t, at)

    def _advance(self, t: Truck, at: datetime):
        """다음 완료 한 건만 예약한다. 앞선 수거의 성공 여부가 후속 배치를 결정한다."""
        if at >= self._stop:
            return
        if t.route and not feasible_prefix(t, t.route[:1]):
            self.metrics["blocked_units"] += sum(units(v) for v in t.route)
            t.route = ()
        visit = t.route[0] if t.route else None
        destination = (
            self.locations[visit.station_no] if visit else self.depots[t.center_id]
        )
        distance = self.settings.distance(t.position, destination)
        travel = self.settings.travel(distance)
        remaining = int((self._stop - at).total_seconds())
        if not visit and not (distance or t.damaged or t.returning):
            return
        t.returning = visit is None
        moved = distance if travel <= remaining else int(distance * remaining / travel)
        self.metrics["distance_m"] += moved
        # 구간 내 실제 이동분만 더한다. 빈 차·복귀·취소 전 주행도 이미 여기에 포함된다.
        self.step_distance_m[t.center_id] += moved
        t.leg_m += moved
        if not t.normal and not t.damaged:
            self.metrics["empty_m"] += moved
        if t.returning:
            self.metrics["return_m"] += moved
        if travel > remaining:
            t.position = tuple(
                a + (b - a) * remaining / travel
                for a, b in zip(t.position, destination, strict=True)
            )
            return
        t.position = destination
        arrival = at + timedelta(seconds=travel)
        if arrival >= self._stop:
            return
        if not visit:
            self._unloads.append((arrival, t))
            return
        if t.service_left is None:
            t.service_left = self.settings.service_seconds * units(visit)
        t.route = (replace(visit, started=True), *t.route[1:])
        finish = arrival + timedelta(seconds=t.service_left)
        if finish >= self._stop:
            t.service_left = int((finish - self._stop).total_seconds())
            return
        self._queue.schedule(
            TruckCompletion(visit.visit_id, finish, _task(t, visit)), at
        )

    def complete(self, event: TruckCompletion, result: EventResult):
        t = self.trucks[event.task.truck_id]
        v = t.route[0]
        if event.task != _task(t, v):
            raise ValueError("차량의 다음 방문과 완료 사건이 다릅니다.")
        if result.outcome is Outcome.APPLIED:
            t.normal += v.pickup - v.delivery
            t.damaged += v.damaged
            self.metrics["damaged_collected"] += v.damaged
        else:
            self.metrics["failed_units"] += units(v)
        if t.normal < 0 or t.space < 0:
            raise ValueError("차량 적재 제약 위반")
        self._record(t, event.at, result.outcome.value, v.station_no, t.leg_m)
        t.leg_m = 0
        t.service_left = None
        t.route = t.route[1:]
        self._advance(t, event.at)

    def finish(self, interval: Interval):
        # 센터에 복귀한 차량은 다음 결정 때까지 대기한다. 대여소 사건과 재고를 공유하지 않는다.
        for at, t in self._unloads:
            if t.damaged:
                interval.unload_damaged(t.center_id, t.damaged)
                self.metrics["damaged_unloaded"] += t.damaged
                t.damaged = 0
            self._record(t, at, "depot", None, t.leg_m)
            t.leg_m = 0
            t.returning = False
        self._unloads.clear()
        interval.pending = self.pending_work(self._stop)

    def pending_work(self, at: datetime) -> dict[str, PendingWork]:
        """확정된 방문만 사용한다. 다음 배차와 미래의 시민 거래는 아직 알 수 없다."""
        pending = {}
        for truck in self.trucks.values():
            position, clock = truck.position, at
            for index, visit in enumerate(truck.route):
                key = visit.station_no
                destination = self.locations[key]
                distance = self.settings.distance(position, destination)
                clock += timedelta(seconds=self.settings.travel(distance))
                if visit.delivery or visit.pickup:
                    prev = pending.get(key, PendingWork())
                    # 작업 중이면 이미 도착했다. 그 뒤의 정상 방문까지 남은 시간을 따로 센다.
                    eta = prev.next_eta
                    if not visit.started and (eta is None or clock < eta):
                        eta = clock
                    pending[key] = PendingWork(
                        prev.delivery + visit.delivery,
                        prev.pickup + visit.pickup,
                        prev.in_progress or visit.started,
                        prev.arrival_protected
                        or (index == 0 and distance <= self.settings.protect_m),
                        eta,
                    )
                # 고장 수거 자체는 정상 잔량에서 빼되 뒤 방문의 ETA에는 포함한다.
                service = truck.service_left if index == 0 else None
                if service is None:
                    service = self.settings.service_seconds * units(visit)
                clock += timedelta(seconds=service)
                position = destination
        return pending
