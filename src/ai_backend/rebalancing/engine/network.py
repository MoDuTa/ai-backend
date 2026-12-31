"""한 구간의 재고 변경을 격리하고 다음 결정 시각에 새 스냅샷을 만든다."""

from collections import Counter
from dataclasses import replace
from datetime import datetime
from enum import StrEnum

from ..contracts import CenterState, NetworkSnapshot, StationState, TruckTask, Usage
from ..contracts.state import PendingWork
from .events import EventKind, EventResult, Outcome, Trip, TruckCompletion

EMPTY_WORK = PendingWork()


class ReturnLimit(StrEnum):
    """시민 반납 실험 가정. 거치대 수 자체나 트럭 하차 가능량을 바꾸지 않는다."""

    RACKS = "100%"
    ONE_AND_HALF = "150%"
    DOUBLE = "200%"
    UNLIMITED = "unlimited"

    def allows(self, stock: int, racks: int) -> bool:
        # 홀수 거치대의 150%는 내림한다. 상한을 넘는 기존 재고는 자르지 않는다.
        if racks <= 0:
            return False
        if self is ReturnLimit.UNLIMITED:
            return True
        if self is ReturnLimit.ONE_AND_HALF:
            return stock < racks * 3 // 2
        return stock < (2 * racks if self is ReturnLimit.DOUBLE else racks)


def with_work(station: StationState, work: PendingWork, **changes) -> StationState:
    return replace(
        station,
        pending_delivery=work.delivery,
        pending_pickup=work.pickup,
        in_progress=work.in_progress,
        arrival_protected=work.arrival_protected,
        next_eta=work.next_eta,
        **changes,
    )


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
    if space is not None and change + task.damaged > space:
        return Outcome.INSUFFICIENT_SPACE, center
    if task.damaged and center.damaged_on_trucks is None:
        return Outcome.UNKNOWN_LOAD, center
    return Outcome.APPLIED, replace(
        center,
        bikes_on_trucks=load + change,
        damaged_on_trucks=(center.damaged_on_trucks or 0) + task.damaged
        if task.damaged
        else center.damaged_on_trucks,
        free_slots=None if space is None else space - change - task.damaged,
    )


class Interval:
    def __init__(
        self, snapshot: NetworkSnapshot, return_limit: ReturnLimit = ReturnLimit.RACKS
    ) -> None:
        self._start = snapshot
        self._return_limit = return_limit
        self._stock = {s.station_no: s.inventory for s in snapshot.stations}
        self._damaged = {s.station_no: s.damaged for s in snapshot.stations}
        self.pending: dict[str, PendingWork] | None = None
        self._centers = {c.center_id: c for c in snapshot.centers}
        self.rentals: Counter[str] = Counter()
        self.returns: Counter[str] = Counter()
        self.truck_change = 0

    def transfer_normal(self, center_id: str, delta: int) -> None:
        """센터 내부 이동은 대여소 유출입 합계에 넣지 않는다. 양수는 차량 상차다."""
        c = self._centers[center_id]
        if (
            type(delta) is not int
            or delta == 0
            or delta < -c.bikes_on_trucks
            or delta > min(c.free_slots, c.depot_bikes)
        ):
            raise ValueError("차량 또는 센터 정상 재고 범위를 벗어났습니다.")
        self._centers[center_id] = replace(
            c,
            bikes_on_trucks=c.bikes_on_trucks + delta,
            depot_bikes=c.depot_bikes - delta,
            free_slots=c.free_slots - delta,
        )

    def unload_damaged(self, center_id: str, count: int) -> None:
        """같은 센터의 차량 적재에서 고장 보관으로만 이동한다."""
        center = self._centers[center_id]
        if not 0 < count <= (center.damaged_on_trucks or 0):
            raise ValueError("센터 하차량이 차량의 고장 적재량과 맞지 않습니다.")
        self._centers[center_id] = replace(
            center,
            damaged_on_trucks=center.damaged_on_trucks - count,
            damaged_at_depot=(center.damaged_at_depot or 0) + count,
            free_slots=center.free_slots + count,
        )

    def operating(self, number: str) -> bool:
        station = self._start.by_station[number]
        return station.operating and station.capacity > 0

    def can_rent(self, number: str) -> bool:
        stock = self._stock[number]
        return self.operating(number) and stock is not None and stock > 0

    def can_return(self, number: str) -> bool:
        station = self._start.by_station[number]
        stock = self._stock[number]
        return (
            station.operating
            and stock is not None
            and self._return_limit.allows(stock, station.capacity)
        )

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
        elif (
            isinstance(event, TruckCompletion)
            and event.task.damaged > self._damaged[number]
        ):
            outcome = Outcome.INSUFFICIENT_STOCK
        elif before is None and not (
            isinstance(event, TruckCompletion)
            and not (event.task.pickup or event.task.delivery)
        ):
            outcome = Outcome.UNKNOWN_INVENTORY
        elif isinstance(event, TruckCompletion):
            # 등록된 센터의 완료 사건만 큐에 들어온다.
            assert station.center_id is not None
            center = self._centers[station.center_id]
            outcome, updated = _transfer(
                center, before or 0, station.capacity, event.task
            )
            if outcome is Outcome.APPLIED:
                self._centers[center.center_id] = updated
                self.truck_change += (updated.bikes_on_trucks or 0) - (
                    center.bikes_on_trucks or 0
                )
                # 고장 회수는 대여 가능한 재고를 바꾸지 않는다. 총량은 매 구간 끝에 함께 검사한다.
                self._damaged[number] -= event.task.damaged
                if before is not None:
                    after = before + event.task.delivery - event.task.pickup
        elif kind is EventKind.RENTAL:
            if before == 0:
                outcome = Outcome.EMPTY
            else:
                after = before - 1
                self.rentals[number] += 1
        elif not self.can_return(number):
            outcome = Outcome.FULL
        else:
            after = before + 1
            self.returns[number] += 1

        self._stock[number] = after
        return EventResult(at, kind, key, number, before, after, outcome)

    def dispatch_state(self) -> NetworkSnapshot:
        """10분 결정 시각과 이용 이력을 유지하고, 구간 도중의 재고·차량 잔량만 읽는다."""
        if self.pending is None:
            raise ValueError("차량 잔량을 갱신한 뒤 중간 배차를 점검하세요.")
        return NetworkSnapshot(
            self._start.at,
            tuple(
                with_work(
                    s,
                    self.pending.get(s.station_no, EMPTY_WORK),
                    inventory=self._stock[s.station_no],
                    damaged=self._damaged[s.station_no],
                )
                for s in self._start.stations
            ),
            tuple(self._centers.values()),
        )

    def finish(
        self, stop: datetime, *, previous=None, prefix=None, closing=False
    ) -> NetworkSnapshot:
        def advance(station: StationState) -> StationState:
            number = station.station_no
            observed = station.operating and station.inventory is not None
            usage = (
                Usage(self.rentals[number], self.returns[number])
                if observed
                else Usage()
            )
            # 성공한 시민 사건만 포함한다. 차량 상하차는 재고에만 반영한다.
            # 합계로 주어진 직전 30·60분을 임의로 나누지 않는다. 없는 과거 칸은
            # 미확인으로 밀어 넣고 매 회차 가장 오래된 한 칸만 교체한다.
            prior = previous.by_station[number] if previous is not None else station
            if prefix is not None:
                usage = Usage.total((prefix[number], usage))
            history = prior.usage_history or (prior.recent_10m,)
            if len(history) < 5:
                history = (Usage(),) * (5 - len(history)) + history
            changes = {
                "inventory": self._stock[number],
                "damaged": self._damaged[number],
                "usage_history": (*history[-5:], usage),
            }
            if closing:
                # 정산 기간에는 새 수요가 없어 10분 실적을 만들 수 없다.
                changes.update(
                    usage_history=(),
                    recent_10m=Usage(),
                    recent_30m=Usage(),
                    recent_60m=Usage(),
                )
            if self.pending is None:
                return replace(station, **changes)
            return with_work(station, self.pending.get(number, EMPTY_WORK), **changes)

        return NetworkSnapshot(
            stop,
            tuple(advance(s) for s in self._start.stations),
            tuple(self._centers.values()),
            lead_minutes=previous.lead_minutes if previous is not None else 0,
        )
