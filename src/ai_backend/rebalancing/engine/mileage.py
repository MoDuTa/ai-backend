"""시뮬레이션 한 회의 서울 공통 지급 원장. 제안에는 잔액을 예약하지 않는다."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import blake2b, sha256
from types import MappingProxyType

from ..contracts import CityBudget, Mileage, StationAction
from ..contracts.state import _count, _identifier
from .events import EventKind, EventResult, Outcome, _check_time

DEFAULT_DAILY_BUDGET = 30_000  # 서울 학습·검증 실험 가정(P)


def policy_points(action: StationAction | None, kind: EventKind) -> int:
    if action is None:
        return 0
    if kind is EventKind.RENTAL and action.mileage is Mileage.RENTAL_100:
        return 100
    if kind is EventKind.RETURN and action.mileage is Mileage.RETURN_100:
        return 100
    return 0


@dataclass(frozen=True, slots=True)
class MileageLimits:
    per_event: int = 300
    per_trip: int = 300
    daily: int = 600
    monthly: int = 6000
    city_daily: int | None = None
    partial: bool = False
    show_available: bool = False

    def __post_init__(self):
        for value in (self.per_event, self.per_trip, self.daily, self.monthly):
            _count(value)
        if self.city_daily is not None:
            _count(self.city_daily)
        if type(self.partial) is not bool or type(self.show_available) is not bool:
            raise ValueError("부분 승인과 잔액 표시 여부는 bool로 지정하세요.")


def experiment_limits(budget: int) -> MileageLimits:
    """학습과 검증은 같은 전액 승인·잔액 표시 규칙을 사용한다."""
    if budget is None:
        raise ValueError("지역 일 예산을 지정하세요.")
    return MileageLimits(city_daily=budget, show_available=True)


@dataclass(frozen=True, slots=True)
class Payment:
    at: datetime
    trip_id: str
    kind: EventKind
    station_no: str
    rider_id: str
    requested: int
    approved: int
    reason: str


@dataclass(frozen=True, slots=True)
class MileageState:
    """at 직전 누적액. 월액은 당일분을 포함하며, 거래 키는 자정에도 유지한다."""

    at: datetime
    monthly: Mapping[str, int]
    daily: Mapping[str, int] = field(default_factory=dict)
    paid: Mapping[tuple[str, EventKind], tuple[str, int]] = field(default_factory=dict)
    synthetic_riders: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        """개인별 복원 전용이다. 익명 집계 보고서에는 이 내용을 넣지 않는다."""
        return {
            "version": 1,
            "at": self.at.isoformat(),
            "monthly": dict(self.monthly),
            "daily": dict(self.daily),
            "paid": [
                [trip, kind.name, rider, points]
                for (trip, kind), (rider, points) in self.paid.items()
            ],
            "synthetic_riders": self.synthetic_riders,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MileageState":
        if data["version"] != 1:
            raise ValueError("지원하지 않는 지급 이력 버전입니다.")
        paid = {}
        for trip, direction, rider, points in data["paid"]:
            key = (trip, EventKind[direction])
            if key in paid:
                raise ValueError("지급 이력에 같은 이용·방향이 중복됩니다.")
            paid[key] = rider, points
        synthetic = data["synthetic_riders"]
        return cls(
            datetime.fromisoformat(data["at"]),
            data["monthly"],
            data["daily"],
            paid,
            tuple(synthetic) if synthetic is not None else None,
        )


def _bucket(key: str, size: int) -> int:
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % size


class MileageLedger:
    """모든 센터가 하나의 원장을 사건 순서대로 사용한다. 정책에는 개인 이력을 전달하지 않는다."""

    def __init__(
        self,
        at: datetime,
        trip_ids: Iterable[str],
        *,
        limits: MileageLimits = MileageLimits(),
        rider_ids: Mapping[str, str] | None = None,
        opening: MileageState | None = None,
        seed: int = 0,
        pool_size: int = 50_000,
    ):
        _check_time(at)
        if type(seed) is not int or type(pool_size) is not int or pool_size < 1:
            raise ValueError("합성 이용자 시드와 인원 수를 확인하세요.")
        self.at = at
        self.limits = limits
        self._synthetic = (seed, pool_size) if rider_ids is None else None
        self._riders = {}
        for trip_id in trip_ids:
            if rider_ids is None:
                rider = f"sim-{_bucket(f'{seed}/rider/{trip_id}', pool_size)}"
            else:
                if trip_id not in rider_ids:
                    raise ValueError(f"이용자 매핑 누락: {trip_id}")
                rider = rider_ids[trip_id]
                _identifier(rider)
            self._riders[trip_id] = rider

        # 실측 이력이 없으면 월초부터 전날까지 받을 수 있었던 범위에서만 합성한다.
        upper = min((at.day - 1) * limits.daily, limits.monthly) // 100
        if opening is None:
            self._monthly = Counter(
                {
                    rider: 100 * _bucket(f"{seed}/{at:%Y-%m}/{rider}", upper + 1)
                    for rider in set(self._riders.values())
                }
            )
            self._daily = Counter()
            self._paid = {}
        else:
            _check_time(opening.at)
            if opening.at != at:
                raise ValueError("지급 이력의 기준 시각이 실행 시작과 다릅니다.")
            if (
                opening.synthetic_riders is not None
                and opening.synthetic_riders != self._synthetic
            ):
                raise ValueError("이전 실행과 합성 이용자 시드·인원 수가 다릅니다.")
            self._monthly = Counter(opening.monthly)
            self._daily = Counter(opening.daily)
            self._paid = dict(opening.paid)
            self._validate_opening()

        self._city = self._daily.total()
        if limits.city_daily is not None and self._city > limits.city_daily:
            raise ValueError("초기 도시 지급액이 예산을 초과합니다.")
        self.assumptions = {
            "limits": asdict(limits),
            "riders": "synthetic_hash" if rider_ids is None else "provided",
            "pool_size": pool_size if rider_ids is None else None,
            "seed": seed if rider_ids is None or opening is None else None,
            "history": "synthetic_uniform_100" if opening is None else "restored",
            "synthetic_max": upper * 100 if opening is None else None,
            "opening_monthly_histogram": dict(
                sorted(
                    Counter(
                        self._monthly[user] for user in set(self._riders.values())
                    ).items()
                )
            ),
            "opening_city_daily": self._city,
        }

    def _validate_opening(self) -> None:
        for rider in self._monthly.keys() | self._daily.keys():
            _identifier(rider)
            _count(self._monthly[rider])
            _count(self._daily[rider])
            if (
                self._daily[rider] > min(self.limits.daily, self._monthly[rider])
                or self._monthly[rider] > self.limits.monthly
            ):
                raise ValueError("개인별 초기 누적액을 확인하세요.")
        owners = dict(self._riders)
        totals = Counter()
        for (trip_id, kind), (rider, amount) in self._paid.items():
            _identifier(trip_id)
            _identifier(rider)
            _count(amount)
            totals[trip_id] += amount
            if (
                kind is not EventKind.RENTAL
                and kind is not EventKind.RETURN
                or owners.setdefault(trip_id, rider) != rider
                or not 0 < amount <= self.limits.per_event
                or totals[trip_id] > self.limits.per_trip
            ):
                raise ValueError("기존 거래의 이용자·방향·승인액을 확인하세요.")

    def advance(self, at: datetime) -> None:
        _check_time(at)
        if at < self.at:
            raise ValueError("지급 시각을 거꾸로 이동할 수 없습니다.")
        if at.date() != self.at.date():
            self._daily.clear()
            self._city = 0
            if (at.year, at.month) != (self.at.year, self.at.month):
                self._monthly.clear()
        self.at = at

    @property
    def budget(self) -> CityBudget | None:
        limit = self.limits.city_daily
        if limit is None:
            return None
        return CityBudget(limit, limit - self._city, self.limits.partial)

    def input_digest(self) -> str:
        """개인별 매핑과 시작 잔액은 파일에 쓰지 않고 재개 조건에만 포함한다."""
        h = sha256(repr(self._synthetic).encode())
        for table in (self._riders, self._daily, self._monthly, self._paid):
            h.update(
                repr(sorted(table.items(), key=lambda item: repr(item[0]))).encode()
            )
        return h.hexdigest()

    def snapshot(self) -> MileageState:
        return MileageState(
            self.at,
            MappingProxyType(dict(self._monthly)),
            MappingProxyType(dict(self._daily)),
            MappingProxyType(self._paid.copy()),
            self._synthetic,
        )

    def _amount(self, trip_id: str, kind: EventKind, requested: int) -> tuple[int, str]:
        if (trip_id, kind) in self._paid:
            return 0, "duplicate"
        rider = self._riders[trip_id]
        other = EventKind.RETURN if kind is EventKind.RENTAL else EventKind.RENTAL
        _, previous = self._paid.get((trip_id, other), (rider, 0))
        limits = self.limits
        remaining = {
            "event": limits.per_event,
            "trip": limits.per_trip - previous,
            "daily": limits.daily - self._daily[rider],
            "monthly": limits.monthly - self._monthly[rider],
        }
        if limits.city_daily is not None:
            remaining["city_daily"] = limits.city_daily - self._city
        reason = min(remaining, key=remaining.get)
        if remaining[reason] >= requested:
            return requested, "approved"
        return (remaining[reason] if limits.partial else 0), reason

    def quote(
        self, trip_id: str, kind: EventKind, station: str, at: datetime, nominal: int
    ) -> int:
        """표시 시점에는 한도를 차감하지 않는다."""
        self.advance(at)
        return self._amount(trip_id, kind, nominal)[0]

    def settle(self, event: EventResult, requested: int) -> Payment | None:
        """실제 성공한 시민 거래에 대해서만 현재 정책 금액을 심사한다."""
        _count(requested)
        if (
            not requested
            or event.kind is EventKind.TRUCK
            or event.outcome is not Outcome.APPLIED
        ):
            return None
        self.advance(event.at)
        key, kind = event.event_id, event.kind
        rider = self._riders[key]
        amount, reason = self._amount(key, kind, requested)
        if amount:
            self._paid[key, kind] = rider, amount
            self._daily[rider] += amount
            self._monthly[rider] += amount
            self._city += amount
        return Payment(
            event.at, key, kind, event.station_no, rider, requested, amount, reason
        )
