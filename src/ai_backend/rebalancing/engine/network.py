"""한 구간의 재고 변경을 격리하고 다음 결정 시각에 새 스냅샷을 만든다."""

from collections import Counter
from dataclasses import replace
from datetime import datetime

from ..contracts import CenterState, NetworkSnapshot, StationState, TruckTask, Usage
from .events import EventKind, EventResult, Outcome, Trip, TruckCompletion


def _transfer(
    center: CenterState, inventory: int, capacity: int, task: TruckTask
) -> tuple[Outcome, CenterState]:
    """센터 합계에서 확인 가능한 제약만 검사한다. 차량별 배정은 FieldOps에서 맡는다."""
    if inventory < task.pickup:
        return Outcome.INSUFFICIENT_STOCK, center
    load, space = center.bikes_on_trucks, center.free_slots
    if load is None:
        return Outcome.UNKNOWN_LOAD, center
    if load < task.delivery:
        return Outcome.INSUFFICIENT_LOAD, center
    change = task.pickup - task.delivery
    if change < 0 and inventory - change > capacity:
        return Outcome.FULL, center
    if space is not None and change > space:
        return Outcome.INSUFFICIENT_SPACE, center
    return Outcome.APPLIED, replace(
        center,
        bikes_on_trucks=load + change,
        free_slots=None if space is None else space - change,
    )


class Interval:
    def __init__(self, snapshot: NetworkSnapshot) -> None:
        self._start = snapshot
        self._stock = {s.station_no: s.inventory for s in snapshot.stations}
        self._centers = {c.center_id: c for c in snapshot.centers}
        self.rentals: Counter[str] = Counter()
        self.returns: Counter[str] = Counter()
        self.truck_change = 0

    def can_return(self, number: str) -> bool:
        station = self._start.by_station[number]
        stock = self._stock[number]
        return station.operating and stock is not None and stock < station.capacity

    def apply(self, kind: EventKind, event: Trip | TruckCompletion) -> EventResult:
        if isinstance(event, TruckCompletion):
            at, key, number = event.at, event.completion_id, event.task.station_no
        elif kind is EventKind.RENTAL:
            at, key, number = event.start, event.trip_id, event.origin
        else:
            at, key, number = event.end, event.trip_id, event.destination

        station = self._start.by_station[number]
        before = after = self._stock[number]
        outcome = Outcome.APPLIED
        if not station.operating:
            outcome = Outcome.CLOSED
        elif before is None:
            outcome = Outcome.UNKNOWN_INVENTORY
        elif isinstance(event, TruckCompletion):
            # 등록된 센터의 완료 사건만 큐에 들어온다.
            assert station.center_id is not None
            center = self._centers[station.center_id]
            outcome, updated = _transfer(center, before, station.capacity, event.task)
            if outcome is Outcome.APPLIED:
                self._centers[center.center_id] = updated
                self.truck_change += (updated.bikes_on_trucks or 0) - (
                    center.bikes_on_trucks or 0
                )
                after = before + event.task.delivery - event.task.pickup
        elif kind is EventKind.RENTAL:
            if before == 0:
                outcome = Outcome.EMPTY
            else:
                after = before - 1
                self.rentals[number] += 1
        elif before >= station.capacity:
            outcome = Outcome.FULL
        else:
            after = before + 1
            self.returns[number] += 1

        self._stock[number] = after
        return EventResult(at, kind, key, number, before, after, outcome)

    def finish(self, stop: datetime) -> NetworkSnapshot:
        def advance(station: StationState) -> StationState:
            number = station.station_no
            observed = station.operating and station.inventory is not None
            usage = (
                Usage(self.rentals[number], self.returns[number])
                if observed
                else Usage()
            )
            # 성공한 시민 사건만 포함한다. 차량 상하차는 재고에만 반영한다.
            history = station.usage_history or (station.recent_10m,)
            return replace(
                station,
                inventory=self._stock[number],
                usage_history=(*history[-5:], usage),
            )

        return NetworkSnapshot(
            stop,
            tuple(advance(s) for s in self._start.stations),
            tuple(self._centers.values()),
        )
