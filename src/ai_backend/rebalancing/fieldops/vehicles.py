"""센터별 최적화 결과를 10분 구간의 이동과 작업 완료 사건으로 변환한다."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from time import perf_counter

from ..contracts import CenterState, PolicyDecision, TruckTask
from ..contracts.state import PendingWork
from ..engine import EventResult, Outcome, TruckCompletion
from ..engine.dispatch_history import DispatchHistory
from ..engine.events import EventQueue
from ..engine.network import Interval
from .goals import Need, TruckGoal, policy_goals
from .planning import StationWork, Visit, plan_work
from .routing import (
    Point,
    RoutingSettings,
    Truck,
    candidates,
    feasible_prefix,
    protected_head,
    solve,
    units,
    within_shift,
)
from .routing_settings import DispatchCadence
from .shifts import REGIONAL_SHIFTS, Schedule, TashuSchedule
from .snapshot import DispatchInput
from .supply import FleetPlan
from .workload import DispatchCheck, reconcile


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
    visit_id: str | None = None
    sequence: int = 0
    operation: str | None = None
    revision: int = 0


def _task(truck: Truck, visit: Visit) -> TruckTask:
    return TruckTask(
        truck.truck_id, visit.station_no, visit.delivery, visit.pickup, visit.damaged
    )


def _unit(truck: Truck, visit: Visit) -> TruckTask:
    """정상 작업을 우선하고 고장 회수는 별도로 처리한다."""
    kind = "delivery" if visit.delivery else "pickup" if visit.pickup else "damaged"
    return TruckTask(truck.truck_id, visit.station_no, **{kind: 1})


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
        *,
        schedule: Schedule | None = None,
        fleet_plan: FleetPlan | None = None,
        cadence: DispatchCadence = DispatchCadence.R1,
    ):
        self.settings = settings or RoutingSettings()
        self.cadence = DispatchCadence(cadence)
        self.dispatch_rounds = Counter()
        self.fleet_plan = fleet_plan
        self.schedule = (
            schedule if fleet_plan is None else REGIONAL_SHIFTS[fleet_plan.region]
        )
        self._center_shifts = fleet_plan.schedules if fleet_plan else {}
        if fleet_plan and fleet_plan.tashu_roster:
            self.schedule = next(iter(self._center_shifts.values()))
        # 이동 중 관측 마감이 걸려도 같은 구간에 이동 지연을 다시 적용하지 않는다.
        self._in_motion: dict[str, tuple[Point, int, int]] = {}
        self.capture = None
        self.measure = None
        self._held: dict[str, tuple[Visit, ...]] = {}
        self.shift_counts = Counter()
        self.depots = dict(depots)
        self.locations = dict(locations)
        self.activity_observer = None
        self.trucks = {t.truck_id: t for t in trucks}
        if len(self.trucks) != len(trucks):
            raise ValueError("차량 번호가 중복되었습니다.")
        self.groups = {key: [] for key in depots}
        for t in sorted(trucks, key=lambda truck: truck.truck_id):
            if t.center_id not in self.groups:
                raise ValueError("차량의 소속 센터 위치가 필요합니다.")
            self.groups[t.center_id].append(t)
        if fleet_plan and (
            dict(fleet_plan.depots) != depots
            or {k: len(v) for k, v in self.groups.items()} != fleet_plan.owned
        ):
            raise ValueError("차량 배정과 거점이 공급 계획과 다릅니다.")
        for lat, lon in [
            *depots.values(),
            *locations.values(),
            *(t.position for t in trucks),
        ]:
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("위도·경도 범위를 확인하세요.")
        self.step_distance_m: Counter[str] = Counter()
        self.step_handling_seconds: Counter[str] = Counter()
        # 5분 배차·2분 선행 관측은 보상 구간을 끊지 않는다.
        self._partial_service: Counter[str] = Counter()
        self.new_assignments: tuple[TruckTask, ...] = ()
        self.dispatch_checks: tuple[DispatchCheck, ...] = ()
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

        # 기존 10분 배차의 재개 서명은 새 선택 항목이 없던 때와 동일하게 유지한다.
        return {
            **(
                {"cadence": self.cadence.value}
                if self.cadence != DispatchCadence.R1
                else {}
            ),
            "routing": self.settings.input_signature(),
            "schedule": self.shift_settings,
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

    @property
    def shift_settings(self):
        if self.fleet_plan:
            return self.fleet_plan.signature
        return (
            asdict(self.schedule)
            if self.schedule
            else {"name": "continuous-synthetic-v1"}
        )

    def shift_report(self):
        return {
            "schedule": self.shift_settings,
            "active_steps": self.shift_counts["active"],
            "inactive_steps": self.shift_counts["inactive"],
            "midpoint_checks": self.shift_counts["midpoint"],
            "handoffs": self.metrics["handoffs"],
            "return_m": self.metrics["return_m"],
            "overtime_minutes": self.metrics["overtime_seconds"] / 60,
        }

    def opening_shift(self, at: datetime) -> bool:
        return self.schedule is not None and self.schedule.opens(at)

    def dispatch_open(self, at: datetime) -> bool:
        return self.schedule is None or self.schedule.operating(at)

    def dispatch_due(self, at: datetime) -> bool:
        return self.cadence.due(at, self.opening_shift(at))

    def rostered_trucks(self, at: datetime) -> dict[str, int]:
        """확정된 근무표만 조회한다. 배차·차량 상태를 앞당겨 갱신하지 않는다."""
        result = {}
        for center, group in self.groups.items():
            shift = self._center_shifts.get(center, self.schedule)
            result[center] = (
                len(shift.roster(at, [t.truck_id for t in group]))
                if shift
                else len(group)
            )
        return result

    def working_centers(self, at: datetime) -> tuple[CenterState, ...]:
        """마감 직전 근무조와 잔여 작업·복귀 중인 차량만 집계한다."""
        centers = []
        for key, group in self.groups.items():
            shift = self._center_shifts.get(key, self.schedule)
            roster = shift.roster(at, [t.truck_id for t in group]) if shift else None
            working = [
                t
                for t in group
                if roster is None or t.truck_id in roster or t.route or t.returning
            ]
            centers.append(
                CenterState(
                    key,
                    len(working),
                    sum(t.normal for t in working),
                    sum(t.damaged for t in working),
                    sum(t.space for t in working),
                    operations_at=at,
                )
            )
        return tuple(centers)

    def _staff(self, at: datetime):
        """보유 차량·적재 합계는 그대로 두고 신규 작업을 받을 기사만 고른다."""
        self._held.clear()
        if self.schedule is None:
            return
        for center, group in self.groups.items():
            schedule = self._center_shifts.get(center, self.schedule)
            roster = schedule.roster(at, [t.truck_id for t in group])
            for t in group:
                end = roster.get(t.truck_id)
                expired = t.duty_end is not None and t.duty_end <= at
                away = (
                    t.returning or t.position != self.depots[t.center_id] or t.damaged
                )
                depot = self.depots[t.center_id]
                protected = protected_head(t)
                if end is None or (expired and (away or t.route)):
                    # 타 조의 신규 작업과 분리한다. 직전 방문이 보호 대상이면 완료 후 복귀한다.
                    self._held[t.truck_id] = protected
                    continue
                if expired and t.duty_end.date() == at.date():
                    self.metrics["handoffs"] += 1
                    self._record(t, at, "handoff", None, 0)
                t.duty_end = end
                if isinstance(schedule, TashuSchedule):
                    t.work_until = schedule.work_until(at, end)
                # 이미 복귀 시한을 넘길 차량은 따로 마무리한다. 한 차량의 불가피한
                # 초과근무 때문에 같은 센터의 다른 차량까지 탐색 실패하면 안 된다.
                home = self.settings.travel(self.settings.distance(t.position, depot))
                if home > (end - at).total_seconds() or (
                    protected
                    and not within_shift(
                        t, protected, at, self.locations, depot, self.settings
                    )
                ):
                    self._held[t.truck_id] = protected
                elif t.route and self.schedule.overlaps(at):
                    # 증차 회차에는 기존 방문을 다른 차량으로 옮기지 않는다.
                    self._held[t.truck_id] = t.route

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
        return self.dispatch(
            PolicyDecision(observation, {}), goals=goals, original=decision
        )

    def dispatch(
        self,
        decision: PolicyDecision,
        *,
        checked_at: datetime | None = None,
        goals: dict[str, TruckGoal] | None = None,
        full_plan: bool | None = None,
        original: PolicyDecision | None = None,
    ) -> dict[str, tuple[TruckTask, ...]]:
        self._check_loads(decision)
        snapshot = decision.observation.snapshot
        at = checked_at or snapshot.at
        if at not in (snapshot.at, snapshot.at + timedelta(minutes=5)):
            raise ValueError("배차 점검은 결정 시각 또는 5분 뒤에만 가능합니다.")
        if at.minute % 10 and self.cadence != DispatchCadence.R1:
            raise ValueError("5분 중간 점검은 기본 10분 배차에서만 지원합니다.")
        if self._last_at is not None and at <= self._last_at:
            raise ValueError("이미 처리한 배차 시각입니다.")
        visits = []
        for truck in self.trucks.values():
            route = []
            for i, visit in enumerate(truck.route):
                if visit.center_id != truck.center_id:
                    raise ValueError("소속 센터 밖의 차량 방문입니다.")
                near = (
                    i == 0
                    and self.settings.straight_distance(
                        truck.position, self.locations[visit.station_no]
                    )
                    <= self.settings.protect_m
                )
                route.append(replace(visit, imminent=near))
            truck.route = tuple(route)
            visits.extend(route)
        previous = {
            v.visit_id: (t.truck_id, v) for t in self.trucks.values() for v in t.route
        }
        if len(previous) != len(visits):
            raise ValueError("중복 방문입니다.")
        self._staff(at)
        self._last_at = at
        opened = self.dispatch_open(at)
        if at.minute % 10 == 0:
            self.shift_counts["active" if opened else "inactive"] += 1
        elif opened:
            self.shift_counts["midpoint"] += 1
        held_ids = {v.visit_id for route in self._held.values() for v in route}
        if not opened:
            for truck in self.trucks.values():
                self._set_route(truck, self._held[truck.truck_id], at)
            # 비근무 회차에는 새 요청을 만들지 않고 마감 직전의 방문만 대조한다.
            closed = {key: {} for key in self.groups}
            for visit in visits:
                closed[visit.center_id][visit.station_no] = StationWork(
                    visit.station_no, Need("off_shift"), (), ()
                )
            return self._summarize(
                at,
                decision.observation,
                {},
                {},
                previous,
                held_ids,
                {key: tuple(rows.values()) for key, rows in closed.items()},
                {},
            )
        if not self.dispatch_due(at):
            return self._between_rounds(
                at, decision, previous, held_ids, visits, goals, original
            )
        self.dispatch_rounds["midpoint" if at.minute % 10 else "scheduled"] += 1
        # 계획 계산에서만 보호 방문의 수량을 고정한다. 실제 첫 작업 시각은 바꾸지 않는다.
        reserved = [
            replace(v, started=True) if v.visit_id in held_ids else v for v in visits
        ]
        if goals is None:
            goals = policy_goals(decision)
        work = plan_work(
            decision,
            reserved,
            protect_imminent=isinstance(self.schedule, TashuSchedule),
            damaged={s.station_no: s.damaged for s in snapshot.stations if s.damaged},
            goals=goals,
            checked_at=at,
            emergency_percent=self.settings.emergency_percent,
        )
        statuses = {}
        for center, items in work.by_center.items():
            self._plan_center(
                center,
                items,
                at,
                (work.full_plan or self.opening_shift(at))
                if full_plan is None
                else full_plan,
            )
            statuses[center] = self.reports[-1].status
        return self._summarize(
            at,
            decision.observation,
            (original or decision).actions,
            goals,
            previous,
            held_ids,
            work.by_center,
            statuses,
        )

    def _between_rounds(
        self, at, decision, previous, held_ids, visits, goals, original
    ):
        """근무 종료 처리는 유지하고 R5만 빈 차량에 미배정 긴급 작업을 추가한다."""
        for truck in self.trucks.values():
            if truck.truck_id in self._held:
                self._set_route(truck, self._held[truck.truck_id], at)
            elif truck.route:
                self._held[truck.truck_id] = truck.route
        by_center = {key: () for key in self.groups}
        statuses = {}
        if self.cadence == DispatchCadence.R5:
            if isinstance(self.schedule, TashuSchedule):
                goals = {}
            elif goals is None:
                goals = policy_goals(decision)
            by_center = plan_work(
                decision,
                visits,
                goals=goals,
                checked_at=at,
                emergency_percent=self.settings.emergency_percent,
                emergency_only=True,
            ).by_center
            for center, items in by_center.items():
                if items:
                    self._plan_center(center, items, at, False)
                    statuses[center] = self.reports[-1].status
        # 긴급 배차 계산을 마친 뒤에만 기존 방문을 대조 대상에 추가한다.
        # 지점별로 한 번만 기록해 같은 방문을 신규 요청으로 세지 않는다.
        checks = {
            key: {item.station_no: item for item in items}
            for key, items in by_center.items()
        }
        for visit in visits:
            checks[visit.center_id].setdefault(
                visit.station_no, StationWork(visit.station_no, Need("keep"), (), ())
            )
        self.dispatch_rounds["emergency" if statuses else "keep"] += 1
        return self._summarize(
            at,
            decision.observation,
            (original or decision).actions,
            goals or {},
            previous,
            held_ids,
            {key: tuple(rows.values()) for key, rows in checks.items()},
            statuses,
        )

    def _summarize(
        self, at, observation, actions, goals, previous, held_ids, by_center, statuses
    ):
        result = {}
        checks = []
        assigned = []
        retained_ids = set()
        for center, items in by_center.items():
            tasks = []
            current = {}
            for truck in self.groups[center]:
                updated = []
                for visit in truck.route:
                    old = previous.get(visit.visit_id)
                    if old:
                        retained_ids.add(visit.visit_id)
                        owner, prior = old
                        if owner != truck.truck_id or _task(truck, prior) != _task(
                            truck, visit
                        ):
                            visit = replace(visit, revision=prior.revision + 1)
                            self.metrics["revised_visits"] += 1
                    updated.append(visit)
                    current[visit.visit_id] = (truck.truck_id, visit)
                    task = _task(truck, visit)
                    tasks.append(task)
                    # 다른 차량에 인계된 잔량도 최초 방문 ID가 같으면 새 배정이 아니다.
                    if old is None:
                        assigned.append(task)
                truck.route = tuple(updated)
            checks.extend(
                reconcile(
                    at,
                    center,
                    items,
                    observation,
                    actions,
                    goals,
                    previous,
                    current,
                    statuses.get(center, "off_shift"),
                    held_ids,
                )
            )
            result[center] = tuple(tasks)
        self.metrics["cancelled_visits"] += len(previous.keys() - retained_ids)
        self.metrics["assigned_visits"] += len(assigned)
        self.dispatch_checks = tuple(checks)
        self.new_assignments = tuple(assigned)
        return result

    def _set_route(self, t, route, at):
        if t.route and (not route or route[0].visit_id != t.route[0].visit_id):
            self.metrics["cancelled_m"] += t.leg_m
            self._record(t, at, "cancel", t.route[0].station_no, t.leg_m, t.route[0])
            t.leg_m = 0
            t.service_left = None
            self._partial_service.pop(t.truck_id, None)
            self._in_motion.pop(t.truck_id, None)
        t.route = route

    def _plan_center(
        self, center: str, items: tuple[StationWork, ...], at: datetime, full: bool
    ):
        begin = perf_counter()
        retained = {v.visit_id: v for item in items for v in item.retained}
        previous = {}
        available = []
        for t in self.groups[center]:
            # 이미 돌아가는 차량은 소속 센터에서 고장을 하차한 뒤에만 다시 배정한다.
            if t.truck_id in self._held:
                held = self._held[t.truck_id]
                for visit in held:
                    retained.pop(visit.visit_id, None)
                self._set_route(t, held, at)
                continue
            if t.returning:
                continue
            available.append(t)
            previous[t.truck_id] = tuple(
                retained[v.visit_id]
                for v in t.route
                if v.visit_id in retained
                and t.skipped_until.get(v.station_no, at) <= at
            )
        if self.fleet_plan and self.fleet_plan.region == "seoul":
            # 실제 탐색에 진입한 차량·회차 합계. 미래 관측이나 정책 입력으로 사용하지 않는다.
            self.metrics["eligible_truck_slots"] += len(available)
            self.metrics["eligible_free_slots"] += sum(t.space for t in available)
        pending = candidates(center, items, at, available, self.settings)
        generated_count = len(pending)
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
        if saved is not None:
            routes = _replay_routes(saved["routes"], available, previous, pending)
            status = saved["status"]
            for truck in available:
                route = routes[truck.truck_id]
                if truck.work_until:
                    old = previous[truck.truck_id]
                    locked = protected_head(truck)
                    valid = within_shift(
                        truck,
                        feasible_prefix(truck, old),
                        at,
                        self.locations,
                        self.depots[center],
                        self.settings,
                    )
                    if (locked and route[:1] != locked) or (
                        not full and not set(valid).issubset(route)
                    ):
                        raise ValueError(
                            "저장한 배차의 보호 방문 또는 소유권이 다릅니다."
                        )
                if (
                    within_shift(
                        truck,
                        route,
                        at,
                        self.locations,
                        self.depots[center],
                        self.settings,
                    )
                    != route
                ):
                    raise ValueError("저장한 배차 경로가 복귀 시한을 초과합니다.")
        else:
            case = DispatchInput(
                center,
                at,
                full,
                self.depots[center],
                available,
                previous,
                pending,
                self.locations,
                # 반대 방향의 보호 작업 때문에 후보가 없어도 현장 요청은 남는다.
                {
                    i.station_no: i.need
                    for i in items
                    if i.need.delivery or i.need.pickup or i.need.source == "emergency"
                },
                tuple(
                    v
                    for truck in self.groups[center]
                    for v in self._held.get(truck.truck_id, ())
                ),
                self.settings,
                generated_count=generated_count,
            )
            if self.capture is not None:
                self.capture(case.dumps())
            stats = {} if self.measure is not None else None
            routes, status = case.plan(self.settings, solve, stats=stats)
            if self.measure is not None:
                self.measure(
                    case, routes, status, stats, (perf_counter() - begin) * 1000
                )
        if history is not None and saved is None:
            # 타임아웃 시 채택한 기존 경로도 실제로 사용한 결정이다.
            history.record(at, center, full, status, routes)
        changed = 0
        assigned = 0
        preserved = any(self._held.get(t.truck_id) for t in self.groups[center])
        for t in available:
            route = routes[t.truck_id]
            if route != t.route:
                changed += 1
            self._set_route(t, route, at)
            assigned += sum(units(v) for v in route)
            preserved |= any(v.visit_id in kept_ids for v in route)
        elapsed = perf_counter() - begin
        budget_ms = self.settings.time_limit_ms(full)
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
        self,
        t: Truck,
        at: datetime,
        kind: str,
        station: str | None,
        meters: int,
        visit: Visit | None = None,
        operation: str | None = None,
    ):
        self.events.append(
            VehicleEvent(
                at,
                t.truck_id,
                kind,
                station,
                meters,
                t.normal,
                t.damaged,
                t.position,
                visit.visit_id if visit else None,
                visit.completed_units + 1 if visit else 0,
                operation,
                visit.revision if visit else 0,
            )
        )

    def closing_work(self) -> dict[str, dict]:
        """개별 차량의 마감 위치·잔량을 복사한다. 진행분과 미착수 방문을 구별한다."""
        return {
            t.truck_id: {
                "position": t.position,
                "normal": t.normal,
                "damaged": t.damaged,
                "returning": t.returning,
                "remaining_m_to_depot": self.settings.distance(
                    t.position, self.depots[t.center_id]
                ),
                "service_left_seconds": t.service_left,
                "visits": tuple(
                    (v.visit_id, v.completed_units, units(v)) for v in t.route
                ),
            }
            for t in self.trucks.values()
        }

    def start_settlement(self, queue: EventQueue, at: datetime, stop: datetime) -> None:
        # 이동·작업 중인 첫 방문만 끝내고 차고지로 돌아간다. 뒤 방문은 새로 착수하지 않는다.
        for t in self.trucks.values():
            t.route = t.route[:1]
        self.start(queue, at, stop)

    def start(self, queue: EventQueue, at: datetime, stop: datetime):
        self.step_distance_m.clear()
        self.step_handling_seconds.clear()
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
        if (
            not visit
            and not t.returning
            and isinstance(self.schedule, TashuSchedule)
            and self.schedule.paused(at)
            and t.duty_end
            and t.duty_end > at
        ):
            # 휴게 중 새 복귀를 지시하지 않는다. 이미 시작한 복귀는 계속한다.
            return
        destination = (
            self.locations[visit.station_no] if visit else self.depots[t.center_id]
        )
        # 경로 탐색과 ETA는 계획 속도 그대로 둔다. 실제 이동만 지연시킨다.
        progress = self._in_motion.pop(t.truck_id, None)
        if progress is not None and progress[0] == destination:
            _, distance, travel = progress
        else:
            distance = self.settings.distance(t.position, destination)
            travel = self.settings.travel(distance)
            if self.fleet_plan and self.fleet_plan.delay_percent:
                travel = (travel * (100 + self.fleet_plan.delay_percent) + 99) // 100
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
        # 휴게·대기 시간은 빼고 마감 이후 실제 이동·작업 시간만 누적한다.
        if t.duty_end and at >= t.duty_end:
            service = 0
            if visit:
                service = (
                    t.service_left
                    if t.service_left is not None
                    else self.settings.first_unit(visit)
                )
            self.metrics["overtime_seconds"] += min(remaining, travel + service)
        if self.activity_observer is not None:
            service = (
                (
                    t.service_left
                    if t.service_left is not None
                    else self.settings.first_unit(visit)
                )
                if visit
                else 0
            )
            self.activity_observer(at, min(remaining, travel + service))
        if travel > remaining:
            if self.fleet_plan:
                self._in_motion[t.truck_id] = (
                    destination,
                    distance - moved,
                    travel - remaining,
                )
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
            # 도착만으로는 착수하지 않는다. 첫 상하차 성공이 보호 시작점이다.
            t.service_left = self.settings.first_unit(visit)
        finish = arrival + timedelta(seconds=t.service_left)
        if finish >= self._stop:
            # 진행분은 성공 또는 실제 10분 경계에서 한 번만 반영한다.
            self._partial_service[t.truck_id] += int(
                (self._stop - arrival).total_seconds()
            )
            if self._stop.minute % 10 == 0:
                self.step_handling_seconds[t.center_id] += self._partial_service.pop(
                    t.truck_id
                )
            t.service_left = int((finish - self._stop).total_seconds())
            return
        self._queue.schedule(
            TruckCompletion(
                f"{visit.visit_id}/qr/{visit.completed_units + 1}",
                finish,
                _unit(t, visit),
            ),
            at,
        )

    def complete(self, event: TruckCompletion, result: EventResult):
        t = self.trucks[event.task.truck_id]
        v = t.route[0]
        task = event.task
        if (
            task != _unit(t, v)
            or event.completion_id != f"{v.visit_id}/qr/{v.completed_units + 1}"
        ):
            raise ValueError("차량의 다음 상하차와 완료 사건이 다릅니다.")
        operation = (
            "delivery" if task.delivery else "pickup" if task.pickup else "damaged"
        )
        t.route = t.route[1:]
        elapsed = self._partial_service.pop(t.truck_id, 0) + t.service_left
        if result.outcome is Outcome.APPLIED:
            self.step_handling_seconds[t.center_id] += elapsed
            t.normal += task.pickup - task.delivery
            t.damaged += task.damaged
            self.metrics["damaged_collected"] += task.damaged
            if units(v) > 1:
                remaining = replace(
                    v,
                    started=True,
                    completed_units=v.completed_units + 1,
                    delivery=v.delivery - task.delivery,
                    pickup=v.pickup - task.pickup,
                    damaged=v.damaged - task.damaged,
                )
                t.route = (remaining, *t.route)
            else:
                self.metrics["completed_visits"] += 1
        else:
            # 시민 경합으로 실패한 한 대와 시도하지 못한 잔량을 구분한다.
            self.metrics["failed_units"] += 1
            self.metrics["blocked_units"] += units(v) - 1
        if t.normal < 0 or t.space < 0:
            raise ValueError("차량 적재 제약 위반")
        self._record(
            t, event.at, result.outcome.value, v.station_no, t.leg_m, v, operation
        )
        t.leg_m = 0
        t.service_left = None
        if (
            self.settings.setup_seconds
            and t.route
            and t.route[0].station_no == v.station_no
        ):
            t.service_left = self.settings.service_seconds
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
        self.metrics["handling_seconds"] += self.step_handling_seconds.total()
        interval.pending = self.pending_work(self._stop)

    def pending_visits(self) -> tuple[tuple[str, TruckTask], ...]:
        """아직 미완료인 정상 자전거 작업을 방문별로 동결한다."""
        return tuple(
            (visit.visit_id, _task(truck, visit))
            for truck in self.trucks.values()
            for visit in truck.route
            if visit.delivery or visit.pickup
        )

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
                        or (
                            index == 0
                            and self.settings.straight_distance(position, destination)
                            <= self.settings.protect_m
                        ),
                        eta,
                    )
                # 고장 수거 자체는 정상 잔량에서 빼되 뒤 방문의 ETA에는 포함한다.
                service = truck.service_left if index == 0 else None
                clock += timedelta(
                    seconds=self.settings.service_time(
                        visit,
                        service,
                        truck.route[index - 1].station_no if index else None,
                    )
                )
                position = destination
        return pending
