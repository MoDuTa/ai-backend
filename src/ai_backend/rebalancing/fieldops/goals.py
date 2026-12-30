"""정책이 권고한 10분 목표와 FieldOps가 현재 재고로 확정하는 필요량."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from ..contracts import InventoryRange, PolicyDecision, StationState, TruckIntervention
from ..contracts.state import _count
from ..engine.core import planning_period
from .shifts import DEFAULT_EMERGENCY_PERCENT


class Direction(StrEnum):
    DELIVERY = "delivery"
    PICKUP = "pickup"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class TruckGoal:
    """목표가 발행된 결정 시각과 참조한 2시간 기준의 시작 시각(KST)."""

    at: datetime
    period: datetime
    direction: Direction
    target: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.direction, Direction):
            raise TypeError("트럭 목표 방향을 확인하세요.")
        if self.direction is Direction.NONE:
            if self.target is not None:
                raise ValueError("미실시 목표에는 재고를 지정할 수 없습니다.")
        else:
            _count(self.target)

    def valid_for(self, at: datetime, bounds: InventoryRange) -> bool:
        # 늦게 저장된 목표도 다음 10분 경계를 넘길 수 없다.
        if self.period != planning_period(at) or self.at > at:
            return False
        if self.at != at and self.at < at.replace(
            minute=at.minute // 10 * 10, second=0, microsecond=0
        ):
            return False
        if self.direction is Direction.NONE:
            return True
        assert self.target is not None
        if self.direction is Direction.DELIVERY:
            return bounds.minimum <= self.target <= bounds.target
        return bounds.target <= self.target <= bounds.maximum


def policy_goals(decision: PolicyDecision) -> dict[str, TruckGoal]:
    """개입률을 목표로 한 번만 변환한다. 시민의 예상 반응을 미리 빼지 않는다."""
    observation = decision.observation
    snapshot = observation.snapshot
    period = planning_period(snapshot.at)
    goals = {}
    for key, action in decision.actions.items():
        intervention = action.intervention
        bounds = observation.ranges.get(key)
        station = snapshot.by_station[key]
        if intervention is None or bounds is None or bounds.maximum > station.capacity:
            continue
        stock = station.inventory
        assert stock is not None
        gap = bounds.target - stock
        if intervention is TruckIntervention.NONE or gap == 0:
            goals[key] = TruckGoal(snapshot.at, period, Direction.NONE, None)
            continue
        # 기존 배정량을 차감하기 전의 총 이동량이다. 반 대는 올림한다.
        quantity = (abs(gap) * intervention.value + 99) // 100
        direction = Direction.DELIVERY if gap > 0 else Direction.PICKUP
        # 50% 개입으로도 범위 밖에 남는 경우 가장 가까운 유효 경계까지 보정한다.
        target = (
            max(bounds.minimum, stock + quantity)
            if gap > 0
            else min(bounds.maximum, stock - quantity)
        )
        goals[key] = TruckGoal(snapshot.at, period, direction, target)
    return goals


@dataclass(frozen=True, slots=True)
class Need:
    """대여소 기준의 요청량. 기배정 잔량은 이후 단계에서 한 번만 반영한다."""

    source: str
    delivery: int = 0
    pickup: int = 0


def emergency_pickup(station: StationState, *, percent: int) -> bool:
    """긴급 수거의 실재고 문턱. 시민 반납 상한과 권장 재고에는 적용하지 않는다."""
    if type(percent) is not int or percent <= 0:
        raise ValueError("긴급 수거 거치율은 양의 정수로 지정하세요.")
    return (
        station.operating
        and station.capacity > 0
        and station.inventory is not None
        and station.inventory * 100 >= station.capacity * percent
    )


def normal_need(
    station: StationState,
    bounds: InventoryRange | None,
    goal: TruckGoal | None,
    at: datetime,
    *,
    pending_delivery: int,
    pending_pickup: int,
    emergency_percent: int = DEFAULT_EMERGENCY_PERCENT,
) -> Need:
    stock = station.inventory
    if not station.operating or station.capacity == 0:
        return Need("closed")
    if stock is None:
        return Need("unknown_inventory")
    if bounds is None or bounds.maximum > station.capacity:
        return Need("missing_range")
    urgent = stock == 0 or emergency_pickup(station, percent=emergency_percent)
    valid = goal is not None and goal.valid_for(at, bounds)
    if urgent:
        # 긴급 우선순위와 작업량은 별개다. 유효한 같은 방향 목표만 우선한다.
        expected = Direction.DELIVERY if stock == 0 else Direction.PICKUP
        target = bounds.target
        if valid and goal.direction is not Direction.NONE:
            if goal.direction is not expected:
                # 목표 발행 뒤 재고 반전. 기존 지시를 반대 방향 주문으로 바꾸지 않는다.
                return Need("opposite_emergency")
            assert goal.target is not None
            target = goal.target
        return Need("emergency", max(0, target - stock), max(0, stock - target))
    if valid:
        if goal.direction is Direction.NONE:
            return Need("policy_none")
        assert goal.target is not None
        # 시민 이용으로 목표를 지나쳤더라도 반대 방향의 작업을 만들지 않는다.
        if goal.direction is Direction.DELIVERY:
            return Need("policy", delivery=max(0, goal.target - stock))
        return Need("policy", pickup=max(0, stock - goal.target))
    else:
        if bounds.minimum <= stock <= bounds.maximum:
            return Need("in_range")
        source = "rule"
        # 3대 문턱은 신규 후보에만 적용한다. 1~2대 이탈은 유효한 기존분만 유지한다.
        if max(bounds.minimum - stock, stock - bounds.maximum) < 3:
            return Need(
                "below_threshold",
                delivery=min(pending_delivery, max(0, bounds.target - stock)),
                pickup=min(pending_pickup, max(0, stock - bounds.target)),
            )
    return Need(source, max(0, bounds.target - stock), max(0, stock - bounds.target))
