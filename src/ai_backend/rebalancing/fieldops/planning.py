"""차량 경로를 정하기 전 센터별 배정 잔량을 조정한다. 재고와 원본 계획은 변경하지 않는다."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from types import MappingProxyType

from ..contracts import PolicyDecision, StationState
from ..contracts.state import _count, _identifier
from ..engine.core import planning_period
from .goals import Need, TruckGoal, normal_need, policy_goals
from .shifts import DEFAULT_EMERGENCY_PERCENT


@dataclass(frozen=True, slots=True)
class Visit:
    """아직 완료되지 않은 방문 한 건. 수량은 최초 배정량이 아닌 미완료 잔량이다."""

    visit_id: str
    center_id: str
    station_no: str
    delivery: int = 0
    pickup: int = 0
    damaged: int = 0
    started: bool = False
    imminent: bool = False
    completed_units: int = 0
    revision: int = 0

    def __post_init__(self) -> None:
        for key in (self.visit_id, self.center_id, self.station_no):
            _identifier(key)
        for count in (
            self.delivery,
            self.pickup,
            self.damaged,
            self.completed_units,
            self.revision,
        ):
            _count(count)
        if self.delivery and self.pickup:
            raise ValueError(
                "정상 자전거의 배치와 수거는 한 방문에 함께 지정할 수 없습니다."
            )
        if not (self.delivery or self.pickup or self.damaged):
            raise ValueError("방문에는 미완료 작업이 필요합니다.")
        if type(self.started) is not bool or type(self.imminent) is not bool:
            raise ValueError("착수·도착 임박 여부는 bool이어야 합니다.")


@dataclass(frozen=True, slots=True)
class StationWork:
    station_no: str
    need: Need
    retained: tuple[Visit, ...]
    cancelled: tuple[str, ...]
    add_delivery: int = 0
    add_pickup: int = 0
    add_damaged: int = 0
    wait_for_completion: bool = False


@dataclass(frozen=True, slots=True)
class WorkPlan:
    at: datetime
    period: datetime
    by_center: Mapping[str, tuple[StationWork, ...]]
    unassigned_stations: tuple[str, ...]

    @property
    def full_plan(self) -> bool:
        return self.at == self.period


def _adjust(
    station: StationState,
    visits: list[Visit],
    need: Need,
    damaged: int,
    protect_imminent: bool = False,
) -> StationWork:
    key = station.station_no
    if need.source == "closed":
        return StationWork(key, need, (), tuple(v.visit_id for v in visits))
    # 재고 조회 실패 시 기존의 유효한 방문은 보존한다. 독립적인 고장 회수는 계속한다.
    add_damaged = max(0, damaged - sum(v.damaged for v in visits))
    if need.source in ("unknown_inventory", "missing_range"):
        return StationWork(key, need, tuple(visits), (), add_damaged=add_damaged)

    delivery, pickup = need.delivery, need.pickup
    retained = []
    cancelled = []
    wait = False
    # 첫 QR 이후에는 수량도 고정한다. 다음으로 도착 임박, 그 외에는 기존 순서를 보호한다.
    for visit in sorted(visits, key=lambda v: (not v.started, not v.imminent)):
        if visit.started or (protect_imminent and visit.imminent):
            retained.append(visit)
            if (visit.pickup and need.delivery) or (visit.delivery and need.pickup):
                wait = True
            delivery = max(0, delivery - visit.delivery)
            pickup = max(0, pickup - visit.pickup)
            continue
        keep_delivery = min(visit.delivery, delivery)
        keep_pickup = min(visit.pickup, pickup)
        if keep_delivery or keep_pickup or visit.damaged:
            retained.append(replace(visit, delivery=keep_delivery, pickup=keep_pickup))
            delivery -= keep_delivery
            pickup -= keep_pickup
        else:
            cancelled.append(visit.visit_id)
    return StationWork(
        key,
        need,
        tuple(retained),
        tuple(cancelled),
        0 if wait else delivery,
        0 if wait else pickup,
        add_damaged,
        wait,
    )


def plan_work(
    decision: PolicyDecision,
    visits: Iterable[Visit] = (),
    *,
    damaged: Mapping[str, int] | None = None,
    goals: Mapping[str, TruckGoal] | None = None,
    checked_at: datetime | None = None,
    emergency_percent: int = DEFAULT_EMERGENCY_PERCENT,
    emergency_only: bool = False,
    protect_imminent: bool = False,
) -> WorkPlan:
    """전역 결정 한 건에서 모든 센터의 유지·취소·추가분을 산출한다.

    damaged는 대여소별 회수 대상 총수다. goals 생략 시 이번 행동을 변환한다.
    외부에서 확정한 목표를 전달하면 누락·만료 시 기존 재고 기준으로 복귀한다.
    긴급 점검은 방문이 없는 지점의 긴급 정상차 작업만 새로 만든다.
    """
    observation = decision.observation
    snapshot = observation.snapshot
    at = checked_at or snapshot.at
    period = planning_period(at)
    current_period = snapshot.at <= at and planning_period(snapshot.at) == period
    if goals is None:
        goals = policy_goals(decision)
    damaged = {} if damaged is None else damaged
    if (goals.keys() | damaged.keys()) - snapshot.by_station.keys():
        raise ValueError("미등록 대여소의 트럭 목표 또는 고장 회수가 있습니다.")
    for count in damaged.values():
        _count(count)

    grouped = defaultdict(list)
    seen = set()
    for visit in visits:
        station = snapshot.by_station.get(visit.station_no)
        if station is None or station.center_id != visit.center_id:
            raise ValueError(f"담당 센터 밖의 방문입니다: {visit.visit_id}")
        if visit.visit_id in seen:
            raise ValueError(f"중복 방문입니다: {visit.visit_id}")
        seen.add(visit.visit_id)
        grouped[visit.station_no].append(visit)

    centers = {center.center_id: [] for center in snapshot.centers}
    missing = []
    for key in sorted(snapshot.by_station):
        station = snapshot.by_station[key]
        if station.center_id is None:
            missing.append(key)
            continue
        existing = grouped.get(key, [])
        delivery = sum(v.delivery for v in existing)
        pickup = sum(v.pickup for v in existing)
        # 관측 합계는 교차 검증에만 쓴다. 착수 여부를 모르는 잔량을 임의 취소하지 않는다.
        if station.pending_delivery not in (
            None,
            delivery,
        ) or station.pending_pickup not in (None, pickup):
            raise ValueError(f"대여소 {key}의 관측 잔량과 미완료 방문이 다릅니다.")
        # 2시간 계획이 바뀌거나 단축 기준이 만료된 경우 이전 값으로 신규 작업을 만들지 않는다.
        bounds = observation.ranges.get(key) if current_period else None
        plan = observation.range_plans.get(key)
        if plan is not None and (
            plan.expires_at is None or not plan.calculated_at <= at < plan.expires_at
        ):
            bounds = None
        need = normal_need(
            station,
            bounds,
            goals.get(key),
            at,
            pending_delivery=delivery,
            pending_pickup=pickup,
            emergency_percent=emergency_percent,
        )
        if emergency_only:
            if (
                existing
                or need.source != "emergency"
                or not (need.delivery or need.pickup)
            ):
                continue
            centers[station.center_id].append(_adjust(station, [], need, 0))
            continue
        centers[station.center_id].append(
            _adjust(station, existing, need, damaged.get(key, 0), protect_imminent)
        )
    return WorkPlan(
        at,
        period,
        MappingProxyType({key: tuple(value) for key, value in centers.items()}),
        tuple(missing),
    )
