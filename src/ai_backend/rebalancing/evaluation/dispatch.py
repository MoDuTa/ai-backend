"""성능 측정 전용 합성 권역과 배차. 실제 FieldOps 경로·실적과 구분한다."""

from dataclasses import replace
from datetime import timedelta

from ..contracts import (
    CenterState,
    InventoryRange,
    NetworkSnapshot,
    PolicyDecision,
    StationState,
    TruckTask,
)
from ..engine import SimulationEngine, TruckCompletion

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


def _candidate(
    station: StationState, bounds: InventoryRange, center: CenterState
) -> TruckTask | None:
    stock = station.inventory
    if not station.operating or stock is None:
        return None
    # 기준 범위를 3대 이상 벗어나야 방문하되, 0대와 거치대 이상은 즉시 후보에 넣는다.
    if (
        0 < stock < station.capacity
        and max(bounds.minimum - stock, stock - bounds.maximum) < 3
    ):
        return None
    delivery = min(max(0, bounds.target - stock), center.bikes_on_trucks or 0)
    pickup = min(max(0, stock - bounds.target), center.free_slots or 0)
    if not (delivery or pickup):
        return None
    return TruckTask(f"{center.center_id}-truck", station.station_no, delivery, pickup)


class MockDispatcher:
    """센터마다 10분에 한 곳만 방문한다. 긴급도, 목표와의 차이, 번호 순으로 고른다."""

    def __init__(self, initial: NetworkSnapshot):
        self._numbers = {center.center_id: [] for center in initial.centers}
        for station in initial.stations:
            if station.center_id is not None:
                self._numbers[station.center_id].append(station.station_no)

    def plan(self, center_id: str, decision: PolicyDecision) -> tuple[TruckTask, ...]:
        observation = decision.observation
        snapshot = observation.snapshot
        center = next(c for c in snapshot.centers if c.center_id == center_id)
        best = None
        best_rank = None
        for number in self._numbers[center_id]:
            bounds = observation.ranges.get(number)
            if bounds is None:
                continue
            station = snapshot.by_station[number]
            task = _candidate(station, bounds, center)
            if task is None:
                continue
            stock = station.inventory
            assert stock is not None
            rank = (0 < stock < station.capacity, -abs(bounds.target - stock), number)
            if best_rank is None or rank < best_rank:
                best, best_rank = task, rank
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
