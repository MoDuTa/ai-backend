"""서울 내부 자전거의 위치를 추적하고 경계 순유입과 실제 수량을 대조한다."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite

from ..contracts import NetworkSnapshot, StationAction
from .citizens import (
    CitizenChoice,
    CitizenResponse,
    Opportunity,
    RentalWalk,
    ReturnOption,
    retry_band,
)
from .events import EventKind, EventQueue, EventResult, Outcome, Trip, TruckCompletion
from .network import Interval


class ConservationError(RuntimeError):
    """재고와 이동 내역이 맞지 않으면 해당 실행을 더 진행할 수 없다."""


@dataclass(frozen=True, slots=True)
class BikeBalance:
    stations: int
    riding: int
    trucks: int
    depots: int
    held: int
    incoming: int
    outgoing: int

    @property
    def total(self) -> int:
        return self.stations + self.riding + self.trucks + self.depots + self.held

    @property
    def net_inflow(self) -> int:
        return self.incoming - self.outgoing


def _ordered_options(
    snapshot: NetworkSnapshot, alternatives: Mapping[str, Iterable[ReturnOption]]
) -> dict[str, tuple[ReturnOption, ...]]:
    ordered = {}
    for key, rows in alternatives.items():
        options = tuple(sorted(rows, key=lambda o: (o.meters, o.station_no)))
        if (
            len({o.station_no for o in options}) != len(options)
            or key not in snapshot.by_station
            or any(
                o.station_no not in snapshot.by_station or o.station_no == key
                for o in options
            )
        ):
            raise ValueError(f"잘못된 재탐색 후보입니다: {key}")
        ordered[key] = options
    return ordered


@dataclass(frozen=True, slots=True, kw_only=True)
class _RedirectedReturn(Trip):
    """반납지 변경을 수락한 운행. 자정이 지나도 도착을 새 요청으로 처리하지 않는다."""

    choice: CitizenChoice
    post_walk_m: float
    # 재탐색 직전 실패한 원요청의 귀속 지점과 관측 여부도 자정을 넘어 보존한다.
    retry_context: tuple[str, bool] | None


class Fleet:
    def __init__(
        self,
        snapshot: NetworkSnapshot,
        queue: EventQueue,
        carry_in: Iterable[Trip],
        external: Iterable[str],
        alternatives: Mapping[str, Iterable[ReturnOption]],
        response: CitizenResponse,
        offer_options: Mapping[str, Iterable[ReturnOption]] | None,
        rentals: tuple[RentalWalk, ...] = (),
    ) -> None:
        self.queue = queue
        self.started_at = snapshot.at
        self.external = frozenset(external)
        if self.external.intersection(snapshot.by_station):
            raise ValueError("서울 대여소를 외부 지점으로 지정할 수 없습니다.")
        self.response = response
        self.citizen_audit = (
            {kind: Counter() for kind in (EventKind.RENTAL, EventKind.RETURN)}
            if response.tashu_operating
            else {}
        )
        self.options = _ordered_options(snapshot, alternatives)
        self.offer_options = (
            self.options
            if offer_options is None
            else _ordered_options(snapshot, offer_options)
        )

        self.riding: dict[str, Trip] = {}
        self.held: dict[str, Trip] = {}
        self.pending: dict[str, CitizenChoice] = {}
        self.incoming = self.outgoing = 0
        self.failed = False
        ids = {trip.trip_id for trip in queue.trips}
        for trip in carry_in:
            if not trip.start < snapshot.at <= trip.end:
                raise ValueError(
                    f"시작 시각에 이동 중인 운행이 아닙니다: {trip.trip_id}"
                )
            if trip.trip_id in ids:
                raise ValueError(f"이동 중 운행 ID 중복: {trip.trip_id}")
            ids.add(trip.trip_id)
            redirected = isinstance(trip, _RedirectedReturn)
            # 외부에서 이미 유입한 뒤 반납지를 바꾼 경우는 다시 유입으로 세지 않는다.
            if trip.destination not in snapshot.by_station or (
                trip.origin not in snapshot.by_station
                and not (redirected and trip.origin in self.external)
            ):
                raise ValueError("초기 이동 중 운행의 출발·도착 지점을 확인하세요.")
            if redirected:
                move = trip.choice
                if (
                    move.kind is not EventKind.RETURN
                    or not move.accepted
                    or move.trip_id != trip.trip_id
                    or move.original not in snapshot.by_station
                    or not trip.start <= move.at < snapshot.at
                    or move.alternative.station_no != trip.destination
                    or move.at + move.alternative.delay != trip.end
                    or move.retry != (trip.retry_context is not None)
                    or (
                        trip.retry_context is not None
                        and trip.retry_context[0] not in snapshot.by_station
                    )
                    or not isfinite(trip.post_walk_m)
                    or trip.post_walk_m < 0
                ):
                    raise ValueError(
                        "이월 운행과 반납지 변경 기록이 일치하지 않습니다."
                    )
            self._ride(trip)

        for walk in rentals:
            trip = walk.trip
            if trip.trip_id in ids:
                raise ValueError(f"이월 대여 예약 ID 중복: {trip.trip_id}")
            ids.add(trip.trip_id)
            if isinstance(trip, _RedirectedReturn):
                raise TypeError("이월 대여 예약에 반납 운행이 있습니다.")
            walk.validate(snapshot, self.external)
            if self.response.tashu_operating:
                from .operating import rental_allowed

                move = walk.choice
                if not rental_allowed(trip.start) or (
                    move.retry
                    and (
                        move.retry_draw is None
                        or not 0 <= move.retry_draw < move.probability
                        or move.probability
                        != self.response.empty_retry_probability(
                            move.alternative.meters
                        )
                    )
                ):
                    raise ValueError("이월 대여 영업 시각·재탐색 추첨 근거가 다릅니다.")
            # 이미 수락한 대안이다. 다시 제안하거나 지연 시간을 두 번 더하지 않는다.
            self.pending[trip.trip_id] = walk.choice
            queue.schedule_rental(trip)

        # 외부 출발은 반납 시각에 처음 서울 재고에 들어온다. 서울 출발은 대여 시각에 이탈한다.
        departures = []
        for trip in queue.trips:
            if isinstance(trip, _RedirectedReturn):
                raise TypeError("반납지 변경 중인 운행은 이월 운행으로 전달하세요.")
            if trip.origin in self.external and trip.destination in snapshot.by_station:
                if trip.end < snapshot.at:
                    raise ValueError("시작 전에 이미 끝난 외부 유입입니다.")
                queue.schedule_return(trip)
                continue
            if trip.start < snapshot.at:
                raise ValueError(f"시작 시각 이전의 운행입니다: {trip.trip_id}")
            if trip.origin not in snapshot.by_station or (
                trip.destination not in snapshot.by_station
                and trip.destination not in self.external
            ):
                raise ValueError(f"미등록 대여소가 포함된 운행입니다: {trip.trip_id}")
            departures.append(trip)
        queue.trips = departures
        self.initial: int | None = None
        self.initial = self.measure(snapshot).total

    def _ride(self, trip: Trip) -> None:
        if isinstance(trip, _RedirectedReturn):
            self.pending[trip.trip_id] = trip.choice
        self.riding[trip.trip_id] = trip
        self.queue.schedule_return(trip)

    def _check(self, at: datetime, expected: int, actual: int, key: str) -> None:
        if actual != expected:
            self.failed = True
            raise ConservationError(
                f"{at.isoformat()} {key} 수량 불일치: 기대 {expected}대, 실제 {actual}대"
            )

    def measure(self, snapshot: NetworkSnapshot) -> BikeBalance:
        # 관측되지 않은 재고는 검증 범위 밖이다. 입력 누락은 어댑터에서 별도로 보고한다.
        balance = BikeBalance(
            sum((s.inventory or 0) + s.damaged for s in snapshot.stations),
            len(self.riding),
            sum(
                (c.bikes_on_trucks or 0) + (c.damaged_on_trucks or 0)
                for c in snapshot.centers
            ),
            sum(
                (c.depot_bikes or 0) + (c.damaged_at_depot or 0)
                for c in snapshot.centers
            ),
            len(self.held),
            self.incoming,
            self.outgoing,
        )
        if self.initial is not None:
            self._check(
                snapshot.at, self.initial + balance.net_inflow, balance.total, "전역"
            )
        return balance

    def _moving_net(self) -> int:
        return len(self.riding) + len(self.held) - self.incoming + self.outgoing

    def _walk_after_retry(self, offer: CitizenChoice, retry: CitizenChoice) -> float:
        """재탐색으로 반납한 지점에서 최초 목적지까지 걸어가는 거리."""
        start, end = retry.alternative.station_no, offer.original
        if start == end:
            return 0.0
        for options in (self.options, self.offer_options):
            for source, target in ((start, end), (end, start)):
                for option in options.get(source, ()):
                    if option.station_no == target:
                        return option.meters
        # 직접 연결이 없으면 실제 두 이동 구간을 거꾸로 따라가는 거리로 근사한다.
        return retry.alternative.meters + offer.alternative.meters

    def _redirect(
        self,
        trip: Trip,
        choice: CitizenChoice,
        *,
        retry_context: tuple[str, bool] | None = None,
    ) -> None:
        """원래 사건은 소비하고 같은 ID로 도착 후의 사건만 한 번 예약한다."""
        option = choice.alternative
        if choice.kind is EventKind.RENTAL:
            self.pending[trip.trip_id] = choice
            # 대여소까지 걷는 동안에는 재고를 선점하지 않는다. 원래 주행 시간은 유지한다.
            self.queue.schedule_rental(
                replace(
                    trip,
                    origin=option.station_no,
                    requested_at=trip.requested_at or trip.start,
                    start=trip.start + option.delay,
                    end=trip.end + option.delay,
                )
            )
        else:
            self._ride(
                _RedirectedReturn(
                    trip_id=trip.trip_id,
                    start=trip.start,
                    end=trip.end + option.delay,
                    origin=trip.origin,
                    destination=option.station_no,
                    requested_at=trip.requested_at,
                    choice=choice,
                    retry_context=retry_context,
                    post_walk_m=self._walk_after_retry(trip.choice, choice)
                    if isinstance(trip, _RedirectedReturn)
                    else option.meters,
                )
            )

    def apply(
        self,
        interval: Interval,
        kind: EventKind,
        event: Trip | TruckCompletion,
        actions: Mapping[str, StationAction],
        choices: list[CitizenChoice],
        opportunities: list[Opportunity],
        *,
        closing: bool = False,
    ) -> EventResult | None:
        before = self._moving_net() + interval.truck_change
        arrival = None
        if isinstance(event, Trip):
            key = event.trip_id
            arrival = self.pending.pop(key, None)
            # 외부 출발분은 첫 도착 시 유입한다. 이동을 수락하면 그동안 운행 중으로 센다.
            if (
                kind is EventKind.RETURN
                and event.origin in self.external
                and arrival is None
            ):
                self.incoming += 1
            if arrival is None and not closing:
                choice = self.response.choose(
                    event,
                    kind,
                    interval,
                    self.offer_options,
                    actions,
                    opportunities=opportunities,
                    operating_start=self.started_at
                    if self.response.tashu_operating
                    else None,
                    audit=self.citizen_audit.get(kind),
                )
                if choice is not None:
                    choices.append(choice)
                    if choice.accepted:
                        self._redirect(event, choice)
                        self._check(
                            choice.at,
                            before,
                            self._moving_net() + interval.truck_change,
                            key,
                        )
                        return None
        result = interval.apply(kind, event)
        if isinstance(event, Trip):
            if arrival is not None:
                result = replace(
                    result,
                    retry=arrival.retry,
                    diverted=not arrival.retry,
                    post_walk_m=event.post_walk_m
                    if isinstance(event, _RedirectedReturn)
                    and result.outcome is Outcome.APPLIED
                    else 0.0,
                    carried_over=not arrival.retry
                    and (
                        arrival.at < self.started_at
                        if self.response.tashu_operating
                        else arrival.at.date() < result.at.date()
                    ),
                )
            if self.citizen_audit:
                audit = self.citizen_audit[kind]
                if result.retry:
                    band = retry_band(arrival.alternative.meters)
                    audit[f"band_{band}_{result.outcome.value}"] += 1
                if kind is EventKind.RETURN and result.outcome is Outcome.APPLIED:
                    duration = (result.at - event.start).total_seconds()
                    if duration > 3600:
                        audit[
                            "diverted_late" if result.diverted else "original_late"
                        ] += 1
                    elif duration < 300:
                        audit["short_trip"] += 1
            if kind is EventKind.RETURN and (
                event.origin not in self.external or arrival is not None
            ):
                self.riding.pop(event.trip_id)
            if result.outcome is not Outcome.APPLIED:
                # 재고 미확인·미운영은 확인된 고갈/만차가 아니다.
                retry = None
                if not result.retry and (
                    self.response.retry_profile is None
                    or result.outcome in (Outcome.EMPTY, Outcome.FULL)
                ):
                    retry = self.response.choose(
                        event,
                        kind,
                        interval,
                        self.options,
                        actions,
                        retry=True,
                        audit=self.citizen_audit.get(kind),
                    )
                if retry is not None:
                    choices.append(retry)
                    origin = (
                        arrival.original if arrival is not None else result.station_no
                    )
                    self._redirect(
                        event,
                        retry,
                        retry_context=(
                            origin,
                            result.outcome is not Outcome.UNKNOWN_INVENTORY,
                        ),
                    )
                elif kind is EventKind.RETURN:
                    self.held[event.trip_id] = event
            elif kind is EventKind.RENTAL:
                if event.destination in self.external:
                    self.outgoing += 1
                else:
                    self._ride(event)

        station_change = (result.after or 0) - (result.before or 0)
        self._check(
            result.at,
            before,
            self._moving_net() + interval.truck_change + station_change,
            result.event_id,
        )
        return result
