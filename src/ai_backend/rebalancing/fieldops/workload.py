"""정상 자전거의 정책 요청량, 실제 신규 배정량과 성공한 상하차량."""

from collections.abc import Iterable
from dataclasses import dataclass, fields

from ..engine import StepResult
from .goals import policy_goals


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
