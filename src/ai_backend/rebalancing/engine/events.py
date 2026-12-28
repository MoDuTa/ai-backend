"""시간순으로 정렬한 대여 요청과 실행 중 확정되는 반납·차량 작업을 병합한다."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import IntEnum, StrEnum
from heapq import heapify, heappop, heappush

from ..contracts import TruckTask
from ..contracts.state import _identifier


def _check_time(at: datetime) -> None:
    if at.utcoffset() != timedelta(hours=9):
        raise ValueError("사건 시각에는 한국 시간(UTC+09:00)을 지정하세요.")


@dataclass(frozen=True, slots=True)
class Trip:
    """희망 운행 한 건. 성공한 대여만 반납 사건을 만든다."""

    trip_id: str
    start: datetime
    end: datetime
    origin: str
    destination: str
    # 대여 변경·재탐색으로 start가 다음 날로 밀려도 난수 기준일은 그대로 둔다.
    requested_at: datetime | None = None

    def __post_init__(self) -> None:
        _identifier(self.trip_id)
        _identifier(self.origin)
        _identifier(self.destination)
        _check_time(self.start)
        if self.requested_at is not None:
            _check_time(self.requested_at)
            if self.requested_at > self.start:
                raise ValueError("원 요청 시각이 대여보다 늦습니다.")
        _check_time(self.end)
        if self.end < self.start:
            raise ValueError("반납 시각이 대여 시각보다 이릅니다.")


@dataclass(frozen=True, slots=True)
class TruckCompletion:
    """배차 계획과 별개로, 확정한 작업 시각과 실제 상하차 수량을 받는다."""

    completion_id: str
    at: datetime
    task: TruckTask

    def __post_init__(self) -> None:
        _identifier(self.completion_id)
        _check_time(self.at)
        if not isinstance(self.task, TruckTask):
            raise TypeError("차량 완료 사건에 TruckTask가 필요합니다.")


class EventKind(IntEnum):
    RETURN = 0
    TRUCK = 1
    RENTAL = 2


class Outcome(StrEnum):
    APPLIED = "applied"
    CLOSED = "closed"
    UNKNOWN_INVENTORY = "unknown_inventory"
    EMPTY = "empty"
    FULL = "full"
    INSUFFICIENT_STOCK = "insufficient_stock"
    INSUFFICIENT_LOAD = "insufficient_load"
    INSUFFICIENT_SPACE = "insufficient_space"
    UNKNOWN_LOAD = "unknown_load"


@dataclass(frozen=True, slots=True)
class EventResult:
    at: datetime
    kind: EventKind
    event_id: str
    station_no: str
    before: int | None
    after: int | None
    outcome: Outcome
    retry: bool = False
    diverted: bool = False  # 마일리지 제안을 수락하고 이동한 뒤의 첫 거래
    carried_over: bool = False  # 전날 미결 상태였던 첫 우회 요청의 실제 도착
    post_walk_m: float = 0.0  # 반납 완료 후 보행은 재고와 운행시간에 더하지 않는다.


class EventQueue:
    """같은 종류의 사건은 문자열 ID 순으로 실행한다. 완료 ID는 실행 전체에서 유일하다."""

    def __init__(self, trips: Iterable[Trip]) -> None:
        unique: dict[str, Trip] = {}
        for trip in trips:
            if unique.setdefault(trip.trip_id, trip) != trip:
                raise ValueError(f"같은 ID의 운행 내용이 다릅니다: {trip.trip_id}")
        self.trips = sorted(
            unique.values(), key=lambda trip: (trip.start, trip.trip_id)
        )
        self._cursor = 0
        self._completions: dict[str, TruckCompletion] = {}
        self._pending: list[
            tuple[datetime, EventKind, str, Trip | TruckCompletion]
        ] = []

    def schedule(self, event: TruckCompletion, now: datetime) -> None:
        previous = self._completions.get(event.completion_id)
        if previous is not None:
            if previous != event:
                raise ValueError(
                    f"같은 ID의 차량 작업 내용이 다릅니다: {event.completion_id}"
                )
            return
        if event.at < now:
            raise ValueError("이미 처리한 구간에 차량 작업을 추가할 수 없습니다.")
        self._completions[event.completion_id] = event
        heappush(self._pending, (event.at, EventKind.TRUCK, event.completion_id, event))

    def schedule_return(self, trip: Trip) -> None:
        heappush(self._pending, (trip.end, EventKind.RETURN, trip.trip_id, trip))

    def schedule_rental(self, trip: Trip) -> None:
        heappush(self._pending, (trip.start, EventKind.RENTAL, trip.trip_id, trip))

    def close_requests(self, riding: set[str]) -> None:
        """독립일 마감 후에는 대여 전 이동과 다음 날 외부 유입도 실행하지 않는다."""
        self._cursor = len(self.trips)
        self._pending = [
            item
            for item in self._pending
            if item[1] is EventKind.TRUCK
            or (item[1] is EventKind.RETURN and item[2] in riding)
        ]
        heapify(self._pending)

    def pending_rentals(self) -> tuple[Trip, ...]:
        """원본 대여 요청을 제외하고 우회·재탐색으로 예약된 대여만 조회한다."""
        return tuple(
            sorted(
                (
                    event
                    for _, kind, _, event in self._pending
                    if kind is EventKind.RENTAL and isinstance(event, Trip)
                ),
                key=lambda trip: trip.trip_id,
            )
        )

    def pending_trucks(self) -> tuple[TruckCompletion, ...]:
        return tuple(
            event
            for _, _, _, event in self._pending
            if isinstance(event, TruckCompletion)
        )

    def before(
        self, stop: datetime
    ) -> Iterator[tuple[EventKind, Trip | TruckCompletion]]:
        # 매 사건 후 힙을 다시 확인한다. 0초 운행도 대여 후 다음 대여보다 먼저 반납한다.
        while True:
            upcoming = (
                self.trips[self._cursor] if self._cursor < len(self.trips) else None
            )
            if (
                self._pending
                and self._pending[0][0] < stop
                and (
                    upcoming is None
                    or self._pending[0][:3]
                    <= (upcoming.start, EventKind.RENTAL, upcoming.trip_id)
                )
            ):
                _, kind, _, event = heappop(self._pending)
                yield kind, event
            elif upcoming is not None and upcoming.start < stop:
                self._cursor += 1
                yield EventKind.RENTAL, upcoming
            else:
                break
