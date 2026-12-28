"""성능 측정 전용 합성 권역과 배차. 실제 FieldOps 경로·실적과 구분한다."""

from dataclasses import replace
from datetime import timedelta

from ..contracts import (
    CenterState,
    NetworkSnapshot,
    PolicyDecision,
    TruckTask,
)
from ..engine import SimulationEngine, TruckCompletion
from ..fieldops import WorkPlan, plan_work
from ..fieldops.shifts import DEFAULT_EMERGENCY_PERCENT

TRUCK_CAPACITY = 15
VISIT_DELAY = timedelta(minutes=5)


def mock_network(
    initial: NetworkSnapshot,
    locations: dict[str, tuple[float, float]],
    center_count: int,
) -> NetworkSnapshot:
    """좌표가 있는 지점을 서쪽부터 균등 분할한다. 트럭은 빈 상태로 출발한다."""
    if initial.centers or any(s.center_id is not None for s in initial.stations):
        raise ValueError("기존 센터를 합성 권역으로 대체할 수 없습니다.")
    keys = sorted(locations, key=lambda k: (locations[k][1], locations[k][0], k))
    if not 1 <= center_count <= len(keys):
        raise ValueError(
            "모의 센터 수는 1 이상, 좌표가 있는 대여소 수 이하여야 합니다."
        )
    centers = tuple(
        CenterState(f"mock-{i + 1}", 1, 0, 0, TRUCK_CAPACITY, 0, 0)
        for i in range(center_count)
    )
    assigned = {
        key: centers[i * center_count // len(keys)].center_id
        for i, key in enumerate(keys)
    }
    stations = tuple(
        replace(s, center_id=assigned.get(s.station_no)) for s in initial.stations
    )
    return NetworkSnapshot(initial.at, stations, centers)


class MockDispatcher:
    """센터마다 10분에 한 곳만 방문한다. 긴급도, 목표와의 차이, 번호 순으로 고른다."""

    def __init__(
        self,
        initial: NetworkSnapshot,
        *,
        emergency_percent: int = DEFAULT_EMERGENCY_PERCENT,
    ):
        self.emergency_percent = emergency_percent
        if any(c.active_trucks != 1 for c in initial.centers):
            raise ValueError("모의 배차에는 센터마다 차량 한 대가 필요합니다.")
        self._last: tuple[PolicyDecision, WorkPlan] | None = None

    def plan(self, center_id: str, decision: PolicyDecision) -> tuple[TruckTask, ...]:
        # 5분 뒤 모든 모의 방문이 끝나므로 다음 결정 시 미완료 방문은 없다.
        # 같은 전역 결정을 받는 센터들은 작업량 계산 결과를 공유한다.
        if self._last is None or self._last[0] is not decision:
            self._last = (
                decision,
                plan_work(decision, emergency_percent=self.emergency_percent),
            )
        snapshot = decision.observation.snapshot
        center = next(c for c in snapshot.centers if c.center_id == center_id)
        best = None
        best_rank = None
        for work in self._last[1].by_center[center_id]:
            delivery = min(work.add_delivery, center.bikes_on_trucks or 0)
            pickup = min(work.add_pickup, center.free_slots or 0)
            if not (delivery or pickup):
                continue
            number = work.station_no
            rank = (
                work.need.source != "emergency",
                -(work.add_delivery + work.add_pickup),
                number,
            )
            if best_rank is None or rank < best_rank:
                best = TruckTask(f"{center_id}-truck", number, delivery, pickup)
                best_rank = rank
        return () if best is None else (best,)


def schedule_visits(engine: SimulationEngine) -> int:
    """계획 시점에는 재고를 바꾸지 않는다. 5분 뒤 실행 가능 여부는 엔진이 확인한다."""
    at = engine.snapshot.at + VISIT_DELAY
    visits = 0
    for tasks in engine.plan().by_center.values():
        for task in tasks:
            engine.schedule_completion(
                TruckCompletion(f"{at.isoformat()}/{task.truck_id}", at, task)
            )
            visits += 1
    return visits
