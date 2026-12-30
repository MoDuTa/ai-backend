"""정상 자전거의 정책 요청량, 실제 신규 배정량과 성공한 상하차량."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, fields
from datetime import datetime

from ..engine import StepResult
from .goals import Direction, TruckGoal, policy_goals
from .planning import Visit


@dataclass(frozen=True, slots=True)
class TruckWork:
    requested_delivery: int = 0
    requested_pickup: int = 0
    assigned_delivery: int = 0
    assigned_pickup: int = 0
    completed_delivery: int = 0
    completed_pickup: int = 0

    @classmethod
    def from_result(cls, result: StepResult) -> "TruckWork":
        # 같은 목표를 다음 회차에도 요청할 수 있다. 요청은 매 시점의 총 권장량이다.
        decision = result.plan.decision
        stations = decision.observation.snapshot.by_station
        delivery = pickup = 0
        for key, goal in policy_goals(decision).items():
            if goal.target is not None:
                change = goal.target - stations[key].inventory
                delivery += max(change, 0)
                pickup += max(-change, 0)
        # 중간 점검은 새 정책 요청 없이 규칙 배차만 수행한다.
        assigned = result.new_assignments
        # 긴급 작업이나 전 회차 잔량 완료 때문에 세 값 사이에 대소 관계는 없다.
        return cls(
            delivery,
            pickup,
            sum(task.delivery for task in assigned),
            sum(task.pickup for task in assigned),
            sum(task.delivery for task in result.completed_tasks),
            sum(task.pickup for task in result.completed_tasks),
        )

    @classmethod
    def total(cls, rows: Iterable["TruckWork"]) -> "TruckWork":
        rows = tuple(rows)
        return cls(*(sum(getattr(row, f.name) for row in rows) for f in fields(cls)))


type Assignments = tuple[tuple[str, Visit], ...]


def _normal(v: Visit) -> int:
    return v.delivery + v.pickup


@dataclass(frozen=True, slots=True)
class DispatchCheck:
    """한 지점의 배차 전후 대조. 완료는 이후 QR 사건으로만 확정한다."""

    at: datetime
    center_id: str
    station_no: str
    selected_action: int | None
    goal: TruckGoal | None
    inventory: int | None
    effective_target: int | None
    direction: Direction
    requested_quantity: int
    assigned_quantity: int
    retained_quantity: int
    cancelled_quantity: int
    unassigned_quantity: int
    override_reason: tuple[str, ...]
    before: Assignments
    after: Assignments

    def record(self):
        # 학습 중에는 방문 객체를 참조만 하고 상세 직렬화는 재생 저장 때만 한다.
        def visits(rows):
            return [
                {
                    "truck_id": truck,
                    "visit_id": v.visit_id,
                    "revision": v.revision,
                    "delivery": v.delivery,
                    "pickup": v.pickup,
                    "damaged": v.damaged,
                    "started": v.started,
                    "imminent": v.imminent,
                    "completed": v.completed_units,
                }
                for truck, v in rows
            ]

        return {
            "at": self.at.isoformat(),
            "center_id": self.center_id,
            "station_no": self.station_no,
            "selected_action": self.selected_action,
            "target_at": self.goal.at.isoformat() if self.goal else None,
            "period": self.goal.period.isoformat() if self.goal else None,
            "truck_target": self.goal.target if self.goal else None,
            "target_direction": self.goal.direction if self.goal else None,
            "inventory": self.inventory,
            "effective_target": self.effective_target,
            "direction": self.direction,
            "requested_quantity": self.requested_quantity,
            "assigned_quantity": self.assigned_quantity,
            "retained_quantity": self.retained_quantity,
            "cancelled_quantity": self.cancelled_quantity,
            "unassigned_quantity": self.unassigned_quantity,
            "override_reason": self.override_reason,
            "before": visits(self.before),
            "after": visits(self.after),
        }


def reconcile(
    at, center, items, observation, actions, goals, previous, current, status, held_ids
):
    """요청 Q는 기배정 차감 전이다. 인계·잔량은 같은 방문 ID로 한 번만 계산한다."""
    old, new = defaultdict(list), defaultdict(list)
    for truck, visit in previous.values():
        if visit.center_id == center:
            old[visit.station_no].append((truck, visit))
    for truck, visit in current.values():
        new[visit.station_no].append((truck, visit))
    for item in items:
        key = item.station_no
        before = tuple(old.get(key, ()))
        after = tuple(new.get(key, ()))
        need = item.need
        goal = goals.get(key)
        q = need.delivery + need.pickup
        if not (
            q
            or before
            or after
            or goal
            or item.add_damaged
            or need.source in ("unknown_inventory", "missing_range")
        ):
            continue
        station = observation.snapshot.by_station[key]
        stock = station.inventory
        action = actions.get(key)
        intervention = action.intervention if action else None
        reasons = []
        bounds = observation.ranges.get(key)
        if goal and (
            need.source == "missing_range"
            or bounds is None
            or not goal.valid_for(at, bounds)
        ):
            reasons.append("invalid_or_expired_goal")
        reasons.append(need.source)
        direction = (
            Direction.DELIVERY
            if need.delivery
            else Direction.PICKUP
            if need.pickup
            else Direction.NONE
        )
        target = None
        if need.source == "policy" and goal:
            target = goal.target
        elif need.source in ("rule", "emergency", "below_threshold"):
            target = stock + need.delivery - need.pickup
        if goal and need.source == "policy" and not q:
            reasons.append("target_reached")
        retained = assigned = covered = 0
        for _, v in after:
            if v.visit_id in previous:
                retained += _normal(v)
            else:
                assigned += _normal(v)
            covered += v.delivery if need.delivery else v.pickup
        cancelled = sum(_normal(v) for _, v in before) - retained
        if any(v.started for _, v in before):
            reasons.append("started")
        if any(v.imminent for _, v in before):
            reasons.append("imminent")
        if any(v.visit_id in held_ids for _, v in before):
            reasons.append("shift_hold")
        if item.wait_for_completion:
            reasons.append("wait_for_completion")
        if any(v.visit_id not in current for _, v in before):
            reasons.append("cancelled")
        if any(
            v.visit_id in current and _normal(v) > _normal(current[v.visit_id][1])
            for _, v in before
        ):
            reasons.append("reduced")
        unassigned = max(0, q - covered)
        if unassigned and not item.wait_for_completion:
            if status != "ok":
                reasons.append(status)
            reasons.append("unassigned")
        yield DispatchCheck(
            at,
            center,
            key,
            intervention.value if intervention is not None else None,
            goal,
            stock,
            target,
            direction,
            q,
            assigned,
            retained,
            cancelled,
            unassigned,
            tuple(reasons),
            before,
            after,
        )
