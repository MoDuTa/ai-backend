"""시민의 대여·반납 제안과 이동. 실제 지급은 거래가 성공한 시점에 따로 판단한다."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import blake2b
from math import exp, isfinite

from ..contracts import Mileage, StationAction
from .events import EventKind, Trip
from .network import Interval

SECONDS_PER_METER = 0.75  # 100m에 1.25분
RADIUS_M = 300
MAX_OPTIONS = 3


@dataclass(frozen=True, slots=True)
class ReturnOption:
    """기존 반납 재탐색 후보를 대여에도 사용한다. 실제 거리는 초 단위 반올림 전에 보존한다."""

    station_no: str
    delay: timedelta
    distance_m: float | None = None

    def __post_init__(self) -> None:
        if self.delay <= timedelta(0):
            raise ValueError("재탐색 이동 시간은 양수여야 합니다.")
        if self.distance_m is not None and (
            not isfinite(self.distance_m) or self.distance_m < 0
        ):
            raise ValueError("대안 지점까지의 거리를 확인하세요.")

    @property
    def meters(self) -> float:
        if self.distance_m is not None:
            return self.distance_m
        return self.delay.total_seconds() / SECONDS_PER_METER

    @classmethod
    def from_meters(cls, station_no: str, meters: float) -> "ReturnOption":
        return cls(
            station_no,
            timedelta(seconds=max(1, round(meters * SECONDS_PER_METER))),
            meters,
        )


@dataclass(frozen=True, slots=True)
class CitizenChoice:
    at: datetime
    trip_id: str
    kind: EventKind
    original: str
    alternative: ReturnOption
    original_points: int
    offered_points: int
    probability: float
    draw: float | None

    @property
    def retry(self) -> bool:
        """무상 재탐색에는 난수를 쓰지 않는다."""
        return self.draw is None

    @property
    def accepted(self) -> bool:
        return self.draw is None or self.draw < self.probability


# 사용자별 한도 등을 반영할 때는 표시 가능한 금액만 조회한다. 이 단계에서 차감하지 않는다.
type Quote = Callable[[str, EventKind, str, datetime, int], int]


@dataclass(frozen=True, slots=True)
class CitizenResponse:
    seed: int = 0
    intercept: float = -1.5
    quote: Quote | None = None

    def __post_init__(self):
        if type(self.seed) is not int or not isfinite(self.intercept):
            raise ValueError("시민 반응 시드와 절편을 확인하세요.")

    def probability(self, delta_points: int, distance_m: float) -> float:
        if delta_points <= 0 or not 0 <= distance_m <= RADIUS_M:
            return 0.0
        z = self.intercept + delta_points / 100 - 0.8 * distance_m / 100
        return 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))

    def draw(self, at: datetime, trip_id: str, kind: EventKind) -> float:
        # 대여가 지연되어 반납 시각이 달라져도 같은 날 같은 요청의 방향별 난수는 같다.
        key = f"{self.seed}/{at.date()}/{kind.name}/{trip_id}".encode()
        bits = int.from_bytes(blake2b(key, digest_size=8).digest(), "big")
        return (bits >> 11) / (1 << 53)

    def _points(
        self,
        actions: Mapping[str, StationAction],
        station: str,
        trip_id: str,
        at: datetime,
        kind: EventKind,
    ) -> int:
        action = actions.get(station)
        target = Mileage.RENTAL_100 if kind is EventKind.RENTAL else Mileage.RETURN_100
        if action is None or action.mileage is not target:
            return 0
        points = (
            100 if self.quote is None else self.quote(trip_id, kind, station, at, 100)
        )
        if type(points) is not int or not 0 <= points <= 100:
            raise ValueError("표시 가능액은 0~100의 정수여야 합니다.")
        return points

    def choose(
        self,
        trip: Trip,
        kind: EventKind,
        interval: Interval,
        options: Mapping[str, tuple[ReturnOption, ...]],
        actions: Mapping[str, StationAction],
        *,
        retry: bool = False,
    ) -> CitizenChoice | None:
        rental = kind is EventKind.RENTAL
        at, original = (
            (trip.start, trip.origin) if rental else (trip.end, trip.destination)
        )
        available = interval.can_rent if rental else interval.can_return
        if not retry and not actions:
            return None
        base = 0 if retry else self._points(actions, original, trip.trip_id, at, kind)
        checked = 0
        for option in options.get(original, ()):
            station = option.station_no
            if not interval.operating(station):
                continue
            # 무상 재탐색은 실패 지점 주변에서 가장 가까운 가용 지점을 딱 한 번 찾는다.
            if not retry:
                if checked >= MAX_OPTIONS or option.meters > RADIUS_M:
                    break
                checked += 1
            if not available(station):
                continue
            if retry:
                return CitizenChoice(
                    at, trip.trip_id, kind, original, option, 0, 0, 0, None
                )
            points = self._points(actions, station, trip.trip_id, at, kind)
            if points > base:
                return CitizenChoice(
                    at,
                    trip.trip_id,
                    kind,
                    original,
                    option,
                    base,
                    points,
                    self.probability(points - base, option.meters),
                    self.draw(at, trip.trip_id, kind),
                )
        return None
