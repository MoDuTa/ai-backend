"""공통 월 원장. 대여 시 조건만 기록하고 정상 반납 후 대여부터 한 번 심사한다."""

from calendar import monthrange
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from hashlib import blake2b, sha256
from math import isfinite

from ..contracts import CityBudget, StationAction
from ..contracts.state import _count, _identifier
from .budget import BudgetPlan
from .events import EventKind, EventResult, Outcome, _check_time
from .seoul_mileage import SeoulMileage, distribute_opening

DEFAULT_MONTHLY_BUDGET = 900_000  # 실험용 고정 월액. 이전 30,000P × 30일
MIN_POINTS = 10
RETURN_STATUSES = ("normal", "late", "withdrawn", "admin", "theft")
# 반납이 성사되지 않았고 도시 내 다음 반납 사건도 없다. 대여 조건은 미승인으로 보존한다.
UNSCHEDULED_STATUSES = ("held", "outgoing")


def policy_points(action: StationAction | None, kind: EventKind) -> int:
    if action is None:
        return 0
    if kind is EventKind.RENTAL:
        return action.mileage.rental_points
    if kind is EventKind.RETURN:
        return action.mileage.return_points
    return 0


@dataclass(frozen=True, slots=True)
class MileageLimits:
    per_event: int = 300
    per_trip: int = 300
    daily: int = 600
    monthly: int = 6000
    # None은 예산 제약을 두지 않는 학습·시험용. 0은 무배정, 미저장은 별도 상태다.
    city_monthly: int | None = None
    show_available: bool = False
    allocation_pending: bool = False

    def __post_init__(self):
        for value in (self.per_event, self.per_trip, self.daily, self.monthly):
            _count(value)
        if self.city_monthly is not None:
            _count(self.city_monthly)
        if (
            type(self.allocation_pending) is not bool
            or type(self.show_available) is not bool
        ):
            raise ValueError("배정 대기와 개인 잔액 반영 여부를 확인하세요.")

    def valid_saved_amount(self, amount: int) -> bool:
        # 원장에는 최소 제안액을 검사한 뒤 방향별 상한을 적용한 결과가 저장된다.
        return amount in (0, self.per_event) or MIN_POINTS <= amount <= self.per_event

    def safe(self, points: float | None) -> int:
        if points is None:
            return 0
        if type(points) not in (int, float) or not isfinite(points):
            raise ValueError("제안액을 확인하세요.")
        return min(int(points), self.per_event) if points >= MIN_POINTS else 0


TRAINING_BUDGET_MODE = "uncapped-training"


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingLimits(MileageLimits):
    """개인·거래 제약을 유지하고 지자체 한도만 해제한 E0-A 독립일 원장."""

    region: str
    month: str
    budget_mode: str = field(default=TRAINING_BUDGET_MODE, init=False)
    city_monthly: None = field(default=None, init=False)
    allocation_pending: bool = field(default=False, init=False)


def experiment_limits(budget: int) -> MileageLimits:
    if budget is None:
        raise ValueError("지역 월 예산을 지정하세요.")
    return MileageLimits(city_monthly=budget)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedLimits(MileageLimits):
    """사전 등록한 모의 월 배정표. 다른 지역의 지급 내역은 원장에 넘기지 않는다."""

    region: str
    month: str
    # (대상 월, 지역 배정액 또는 미배정, 전국 계획 해시). 입력 순서와 무관하게 정렬한다.
    schedule: tuple[tuple[str, int | None, str], ...]
    city_daily: bool = False

    def __post_init__(self):
        MileageLimits.__post_init__(self)
        _identifier(self.region)
        if type(self.city_daily) is not bool:
            raise ValueError("지자체 일일 한도 설정은 ON/OFF만 허용합니다.")
        amounts = {}
        for month, amount, digest in self.schedule:
            if month in amounts:
                raise ValueError("같은 달의 월 예산표가 중복됩니다.")
            _identifier(digest)
            if amount is not None:
                _count(amount)
            amounts[month] = amount
        if (
            not amounts
            or self.city_monthly != amounts.get(self.month)
            or (self.allocation_pending != (self.city_monthly is None))
        ):
            raise ValueError("현재 월의 지자체 배정액이 월 예산표와 다릅니다.")

    def for_month(self, month: str) -> "PlannedLimits":
        amount = next((v for m, v, _ in self.schedule if m == month), None)
        # 신규 월 계획이 없으면 전월 금액 재사용과 무제한 적립을 모두 차단한다.
        return replace(
            self, month=month, city_monthly=amount, allocation_pending=amount is None
        )


def planned_limits(
    region: str, at: datetime, plans: Iterable[BudgetPlan]
) -> PlannedLimits:
    """독립일과 연속 검증 모두 동일한 예산표를 사용하고 승인액은 각 원장에만 누적한다."""
    _check_time(at)
    month = at.strftime("%Y-%m")
    rows = tuple(
        sorted(
            ((p.month, p.amount(region), p.digest) for p in plans),
            key=lambda row: row[0],
        )
    )
    amount = next((v for m, v, _ in rows if m == month), None)
    if amount is None:
        raise ValueError(f"{region} {month}의 월 예산 배정이 없습니다.")
    return PlannedLimits(region=region, month=month, city_monthly=amount, schedule=rows)


def _limits_data(limits: MileageLimits) -> dict:
    data = asdict(limits)
    if isinstance(limits, PlannedLimits):
        data["schedule"] = [list(row) for row in limits.schedule]
        if not limits.city_daily:
            data.pop("city_daily", None)
    return data


def _restore_limits(data: dict) -> MileageLimits:
    if data.get("budget_mode") == TRAINING_BUDGET_MODE:
        limits = TrainingLimits(region=data["region"], month=data["month"])
        if data != asdict(limits):
            raise ValueError("학습 원장의 한도 설정이 다릅니다.")
        return limits
    if "schedule" not in data:
        return MileageLimits(**data)
    return PlannedLimits(
        **{**data, "schedule": tuple(tuple(row) for row in data["schedule"])}
    )


@dataclass(frozen=True, slots=True)
class Terms:
    """실제 거래 당시의 정책. 운영 이력이 없으면 0P로 확정하지 않는다."""

    at: datetime
    station_no: str
    points: int
    operating: bool | None = True
    route: str = "original"

    def __post_init__(self):
        _check_time(self.at)
        _identifier(self.station_no)
        _count(self.points)
        if self.operating is not None and type(self.operating) is not bool:
            raise ValueError("운영 여부를 확인하세요.")
        if self.route not in ("original", "diverted", "retry"):
            raise ValueError("거래 경로를 확인하세요.")


@dataclass(frozen=True, slots=True)
class Payment:
    at: datetime  # 승인 처리 시각
    trip_id: str
    kind: EventKind
    station_no: str
    rider_id: str
    requested: int
    approved: int
    reason: str
    potential: int
    transaction_at: datetime
    returned_at: datetime
    route: str


@dataclass(frozen=True, slots=True)
class Claim:
    rider: str
    rental: Terms
    returned: Terms | None = None
    status: str = "normal"


@dataclass(frozen=True, slots=True)
class MileageState:
    """개인별 원장 복원 전용. 진행 중인 운행과 0P로 끝난 운행도 구분한다."""

    at: datetime
    monthly: Mapping[str, int]
    daily: Mapping[str, int] = field(default_factory=dict)
    paid: Mapping[tuple[str, EventKind], tuple[str, int]] = field(default_factory=dict)
    synthetic_riders: tuple[int, int] | None = None
    city_spent: int = 0
    city_potential: int = 0
    pending: Mapping[str, Claim] = field(default_factory=dict)
    finished: frozenset[str] = frozenset()
    # 날짜가 바뀐 후 처리할 때는 반납일과 반납월의 개인 누적액을 사용한다.
    history: Mapping[str, dict[str, int]] = field(default_factory=dict)
    region: str | None = None
    limits: MileageLimits | None = None
    seoul: SeoulMileage | None = None
    city_day_opening_spent: int | None = None
    tashu_history: str | None = None
    # 개인 반납일과 도시 처리일이 달랐던 승인 키만 연결한다. 금액은 paid에서 읽는다.
    delayed: Mapping[tuple[str, EventKind], tuple[date, date]] = field(
        default_factory=dict
    )

    def delayed_total(self, *, monthly=False):
        today = self.at.date()
        total = 0
        for key, (returned, processed) in self.delayed.items():
            if (
                key not in self.paid
                or not returned < processed <= today
                or not self.tashu_history
            ):
                raise ValueError("지연 승인 키와 귀속일이 다릅니다.")
            if monthly:
                period = today.replace(day=1)
                include = returned < period <= processed
            else:
                include = processed == today
            if include:
                total += self.paid[key][1]
        return total

    def to_dict(self) -> dict:
        return {
            "version": 2,
            **(
                {
                    "delayed": [
                        [k, kind.name, r.isoformat(), p.isoformat()]
                        for (k, kind), (r, p) in sorted(self.delayed.items())
                    ]
                }
                if self.delayed
                else {}
            ),
            **({"tashu_history": self.tashu_history} if self.tashu_history else {}),
            **({"seoul": asdict(self.seoul)} if self.seoul else {}),
            "at": self.at.isoformat(),
            "monthly": dict(self.monthly),
            "daily": dict(self.daily),
            "paid": [
                [key, kind.name, rider, points]
                for (key, kind), (rider, points) in self.paid.items()
            ],
            "synthetic_riders": self.synthetic_riders,
            "city_spent": self.city_spent,
            **(
                {"city_day_opening_spent": self.city_day_opening_spent}
                if self.city_day_opening_spent is not None
                else {}
            ),
            "city_potential": self.city_potential,
            "pending": {
                key: {
                    "rider": c.rider,
                    "status": c.status,
                    "rental": {**asdict(c.rental), "at": c.rental.at.isoformat()},
                    "returned": {**asdict(c.returned), "at": c.returned.at.isoformat()}
                    if c.returned
                    else None,
                }
                for key, c in self.pending.items()
            },
            "finished": sorted(self.finished),
            "history": dict(self.history),
            "region": self.region,
            "limits": _limits_data(self.limits) if self.limits else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MileageState":
        if data["version"] != 2:
            raise ValueError("즉시 지급 원장은 월 원장으로 복원할 수 없습니다.")
        paid = {}
        for trip, direction, rider, points in data["paid"]:
            key = (trip, EventKind[direction])
            if key in paid:
                raise ValueError("지급 이력에 같은 이용·방향이 중복됩니다.")
            paid[key] = rider, points

        def terms(row):
            return Terms(**{**row, "at": datetime.fromisoformat(row["at"])})

        pending = {
            key: Claim(
                c["rider"],
                terms(c["rental"]),
                terms(c["returned"]) if c["returned"] else None,
                c["status"],
            )
            for key, c in data["pending"].items()
        }
        delayed = {}
        for key, kind, returned, processed in data.get("delayed", ()):
            pair = key, EventKind[kind]
            if pair in delayed or pair not in paid or not data.get("tashu_history"):
                raise ValueError("지연 승인 근거가 중복되거나 누락됐습니다.")
            delayed[pair] = date.fromisoformat(returned), date.fromisoformat(processed)
        synthetic = data["synthetic_riders"]
        return cls(
            datetime.fromisoformat(data["at"]),
            data["monthly"],
            data["daily"],
            paid,
            tuple(synthetic) if synthetic is not None else None,
            data["city_spent"],
            data["city_potential"],
            pending,
            frozenset(data["finished"]),
            data["history"],
            data["region"],
            _restore_limits(data["limits"]) if data["limits"] else None,
            SeoulMileage(**data["seoul"]) if "seoul" in data else None,
            data.get("city_day_opening_spent"),
            data.get("tashu_history"),
            delayed,
        )


def _bucket(key: str, size: int) -> int:
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % size


class MileageLedger:
    """모든 센터가 같은 지역 월 예산을 공유한다. 정책에는 원장 정보를 전달하지 않는다."""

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
        seoul: SeoulMileage | None = None,
        region: str = "seoul",
        operating: bool = False,
    ):
        _check_time(at)
        self._tashu_history = None
        if operating:
            if (
                region != "daejeon"
                or seoul
                or rider_ids is not None
                or pool_size != 50_000
                or not isinstance(limits, (TrainingLimits, PlannedLimits))
                or (limits.per_trip, limits.daily, limits.monthly) != (300, 600, 6000)
                or limits.region != region
                or limits.month != at.strftime("%Y-%m")
                or limits.allocation_pending
            ):
                raise ValueError(
                    "대전 운영일의 지역·월 배정과 합성 이용자 설정을 확인하세요."
                )
            self._tashu_history = "U0" if isinstance(limits, TrainingLimits) else "U2"
            if opening is not None and (
                opening.region != region
                or opening.limits != limits
                or opening.synthetic_riders != (seed, pool_size)
                or sum(opening.monthly.values()) + opening.delayed_total(monthly=True)
                != opening.city_spent
            ):
                raise ValueError("대전 원장 복원 근거 또는 개인별 월 합계가 다릅니다.")
        if opening is not None and opening.tashu_history != self._tashu_history:
            raise ValueError("대전 운영일 원장 판본이 다릅니다.")
        if seoul is not None:
            if region != "seoul" or rider_ids is not None:
                raise ValueError(
                    "서울 모의 원장은 서울 자동 이용자 배정에서만 사용합니다."
                )
            pool_size = seoul.pool_size
        if opening is not None and opening.seoul != seoul:
            raise ValueError("서울 모의 원장 복원 설정이 다릅니다.")
        self._seoul = seoul
        if type(seed) is not int or type(pool_size) is not int or pool_size < 1:
            raise ValueError("합성 이용자 시드와 인원 수를 확인하세요.")
        self.at = at
        self.region = region
        self.limits = limits
        if isinstance(limits, PlannedLimits) and (
            limits.region != region or limits.month != at.strftime("%Y-%m")
        ):
            raise ValueError("월 예산표가 원장의 지역 또는 기준 월과 다릅니다.")
        self._synthetic = (seed, pool_size) if rider_ids is None else None
        self._riders = {}
        for trip_id in trip_ids:
            if seoul is not None:
                rider = seoul.rider(seed, trip_id)
            elif rider_ids is None:
                rider = f"sim-{_bucket(f'{seed}/{region}/rider/{trip_id}', pool_size)}"
            else:
                if trip_id not in rider_ids:
                    raise ValueError(f"이용자 매핑 누락: {trip_id}")
                rider = rider_ids[trip_id]
                _identifier(rider)
            self._riders[trip_id] = rider

        upper = min((at.day - 1) * limits.daily, limits.monthly) // 100
        synthetic = opening is None
        history = "synthetic_uniform_100" if synthetic else "restored"
        remainder = 0
        if opening is None:
            # 독립일은 전날까지의 월 집행액을 경과일에 비례해 가정한다.
            spent = (
                (limits.city_monthly or 0)
                * (at.day - 1)
                // monthrange(at.year, at.month)[1]
            )
            if operating:
                history = self._tashu_history
            elif seoul:
                history = seoul.history
            if history == "U0":
                monthly = {}
            elif history in ("U2", "U3"):
                if limits.city_monthly is None:
                    raise ValueError("서울 U2·U3에 월 배정액이 필요합니다.")
                remainder = spent % 100
                spent -= remainder
                monthly = (
                    distribute_opening(region, seed, at, spent, upper, pool_size)
                    if operating
                    else seoul.opening(seed, at, spent, upper)
                )
            else:
                monthly = {
                    rider: 100
                    * _bucket(f"{seed}/{region}/{at:%Y-%m}/{rider}", upper + 1)
                    for rider in set(self._riders.values())
                }
            opening = MileageState(at, monthly, city_spent=spent, seoul=seoul)
        elif seoul or operating:
            history = "U4"
        _check_time(opening.at)
        if opening.at != at or opening.region not in (None, region):
            raise ValueError("원장 지역 또는 기준 시각이 다릅니다.")
        if opening.limits is not None and opening.limits != limits:
            raise ValueError("지급 이력의 한도 설정이 다릅니다.")
        if (
            opening.synthetic_riders is not None
            and opening.synthetic_riders != self._synthetic
        ):
            raise ValueError("이전 실행과 합성 이용자 시드·인원 수가 다릅니다.")
        self._monthly = Counter(opening.monthly)
        self._daily = Counter(opening.daily)
        self._paid = dict(opening.paid)
        self._delayed = dict(opening.delayed)
        self._city = opening.city_spent
        self._potential = opening.city_potential
        self._pending = dict(opening.pending)
        self._finished = set(opening.finished)
        self._history = {k: Counter(v) for k, v in opening.history.items()}
        self._validate_opening()
        self._day_opening = opening.city_day_opening_spent
        if isinstance(limits, PlannedLimits) and limits.city_daily:
            if synthetic:
                self._day_opening = self._city
            if self._day_opening is None:
                raise ValueError("일일 한도 복원에 필요한 자정 집행액이 없습니다.")
            _count(self._day_opening)
            if self._day_opening > self._city:
                raise ValueError("자정 집행액이 현재 월 집행액을 초과합니다.")
            # 복원 시 당일 집행액이 한도를 넘었으면 CityBudget에서 거부한다.
            _ = self.daily_budget
            if (
                operating
                and self._city - self._day_opening
                != sum(self._daily.values()) + opening.delayed_total()
            ):
                raise ValueError(
                    "대전 자정 이후 개인 일 합계와 도시 집행액이 다릅니다."
                )
        elif self._day_opening is not None:
            raise ValueError("일일 한도 설정과 저장한 자정 집행액이 다릅니다.")
        self._missing_departures = 0
        self._normal_returns = 0
        self.assumptions = {
            "limits": _limits_data(limits),
            "region": region,
            "riders": "synthetic_hash" if rider_ids is None else "provided",
            **({"seoul": asdict(seoul)} if seoul else {}),
            **({"tashu_history": self._tashu_history} if operating else {}),
            "pool_size": pool_size if rider_ids is None else None,
            "seed": seed if rider_ids is None or synthetic else None,
            "history": history,
            **(
                {
                    "opening_rounding_points": remainder,
                    "opening_personal_total": sum(opening.monthly.values()),
                }
                if seoul or operating
                else {}
            ),
            "synthetic_max": upper * 100 if synthetic else None,
            "opening_monthly_histogram": dict(
                sorted(
                    Counter(
                        self._monthly[user] for user in set(self._riders.values())
                    ).items()
                )
            ),
            "opening_city_monthly": self._city,
            "opening_city_source": "elapsed_days" if synthetic else "provided",
            "eligibility": (
                "tashu_5_to_60_minutes_inclusive"
                if operating
                else f"simulated_{seoul.late}"
                if seoul and seoul.late != "L0"
                else "normal_member_on_time_assumed"
            ),
        }

    def _validate_opening(self):
        _count(self._city)
        _count(self._potential)
        if (
            self.limits.city_monthly is not None
            and self._city > self.limits.city_monthly
        ):
            raise ValueError("초기 월 집행액이 예산을 초과합니다.")
        for rider in self._monthly.keys() | self._daily.keys():
            _identifier(rider)
            _count(self._monthly[rider])
            _count(self._daily[rider])
            if (
                self._daily[rider] > min(self.limits.daily, self._monthly[rider])
                or self._monthly[rider] > self.limits.monthly
            ):
                raise ValueError("개인별 초기 누적액을 확인하세요.")
        for period, counts in self._history.items():
            for amount in counts.values():
                _count(amount)
                if amount > (
                    self.limits.daily if len(period) == 10 else self.limits.monthly
                ):
                    raise ValueError("과거 개인별 누적액을 확인하세요.")
        for key in self._finished:
            _identifier(key)
        owners = dict(self._riders)
        totals = Counter()
        for (key, kind), (rider, amount) in self._paid.items():
            _identifier(key)
            _identifier(rider)
            _count(amount)
            totals[key] += amount
            if (
                kind not in (EventKind.RENTAL, EventKind.RETURN)
                or owners.setdefault(key, rider) != rider
                or key not in self._finished
                or not 0 < amount <= self.limits.per_event
                or totals[key] > self.limits.per_trip
            ):
                raise ValueError("기존 거래의 이용자·방향·승인액을 확인하세요.")
        for key, c in self._pending.items():
            _identifier(key)
            _identifier(c.rider)
            if c.returned:
                returned = c.returned.at.date().isoformat()
                today = self.at.date().isoformat()
                for width in (10, 7):
                    if (
                        returned[:width] != today[:width]
                        and returned[:width] not in self._history
                    ):
                        raise ValueError(
                            "이월 반납의 기존 개인 한도 이력이 누락됐습니다."
                        )
            if (
                key in self._finished
                or self._riders.setdefault(key, c.rider) != c.rider
                or c.rental.at > self.at
                or (
                    c.returned is None
                    and c.status not in ("normal", *UNSCHEDULED_STATUSES)
                )
                or (c.returned is not None and c.status not in RETURN_STATUSES)
                or c.returned
                and not c.rental.at <= c.returned.at <= self.at
                or any(
                    t and not self.limits.valid_saved_amount(t.points)
                    for t in (c.rental, c.returned)
                )
            ):
                raise ValueError("이월 중인 운행 정보를 확인하세요.")

    def advance(self, at: datetime) -> None:
        _check_time(at)
        if at < self.at:
            raise ValueError("지급 시각을 거꾸로 이동할 수 없습니다.")
        if (
            at.date() != self.at.date()
            and self._tashu_history
            and isinstance(self.limits, PlannedLimits)
            and at.strftime("%Y-%m") != self.limits.month
            and self.limits.for_month(at.strftime("%Y-%m")).allocation_pending
        ):
            raise ValueError("대전 운영일 다음 달 배정이 없습니다.")
        if at.date() != self.at.date():
            # 미결 반납에 필요한 과거 한도만 보관한다. 대여만 한 운행은 반납일에 귀속된다.
            needed = {
                c.returned.at.date() for c in self._pending.values() if c.returned
            }
            if self.at.date() in needed:
                self._history[self.at.date().isoformat()] = self._daily
            self._daily = Counter()
            if (at.year, at.month) != (self.at.year, self.at.month):
                if any(
                    (d.year, d.month) == (self.at.year, self.at.month) for d in needed
                ):
                    self._history[self.at.strftime("%Y-%m")] = self._monthly
                self._monthly = Counter()
                self._city = self._potential = 0
                if isinstance(self.limits, PlannedLimits):
                    self.limits = self.limits.for_month(at.strftime("%Y-%m"))
                elif self._tashu_history:
                    self.limits = replace(self.limits, month=at.strftime("%Y-%m"))
            if self._day_opening is not None:
                self._day_opening = self._city
        self.at = at

    @property
    def daily_budget(self) -> CityBudget | None:
        """모의 검증 전용. 자정 잔액을 오늘을 포함한 남은 달력 일수로 나눈다."""
        monthly = self.limits.city_monthly
        if self._day_opening is None or monthly is None:
            return None
        days = monthrange(self.at.year, self.at.month)[1] - self.at.day + 1
        limit = (monthly - self._day_opening) // days
        return CityBudget(limit, limit - (self._city - self._day_opening))

    @property
    def budget(self) -> CityBudget | None:
        limit = self.limits.city_monthly
        if limit is None:
            return None
        return CityBudget(limit, limit - self._city)

    @property
    def counts(self) -> dict[str, int]:
        """현재 실행에서 가정한 반납 건수와 마감 시점 미결 건수를 구분한다."""
        return {
            "normal_returns": self._normal_returns,
            "missing_departure_terms": self._missing_departures,
            "unsettled_trips": len(self._pending),
        }

    def input_digest(self) -> str:
        """개인별 매핑과 시작 잔액은 파일에 쓰지 않고 재개 조건에만 포함한다."""
        import json

        state = self.snapshot().to_dict()
        state["paid"].sort()
        h = sha256(json.dumps(state, sort_keys=True).encode())
        h.update(repr(sorted(self._riders.items())).encode())
        return h.hexdigest()

    def snapshot(self) -> MileageState:
        return MileageState(
            self.at,
            dict(self._monthly),
            dict(self._daily),
            self._paid.copy(),
            self._synthetic,
            self._city,
            self._potential,
            self._pending.copy(),
            frozenset(self._finished),
            {k: dict(v) for k, v in self._history.items()},
            self.region,
            self.limits,
            self._seoul,
            self._day_opening,
            self._tashu_history,
            self._delayed.copy(),
        )

    def quote(
        self, trip_id: str, kind: EventKind, station: str, at: datetime, nominal: int
    ) -> int:
        """표시에는 배정 및 잔액만 적용한다. 개인 한도 인지 비교는 따로 켠다."""
        self.advance(at)
        amount = self.limits.safe(nominal)
        if self.limits.allocation_pending or self._insufficient(amount):
            return 0
        if not self.limits.show_available:
            return amount
        rider = self._riders[trip_id]
        start = self._pending.get(trip_id)
        previous = (
            start.rental.points
            if start and start.rental.operating and kind is EventKind.RETURN
            else 0
        )
        return max(
            0,
            min(
                amount,
                self.limits.per_trip - previous,
                self.limits.daily - self._daily[rider] - previous,
                self.limits.monthly - self._monthly[rider] - previous,
            ),
        )

    def _insufficient(self, amount) -> str | None:
        budget = self.limits.city_monthly
        if budget is not None and budget - self._city < amount:
            return "city_monthly"
        if self._day_opening is not None:
            daily = self.daily_budget
            if daily is not None and daily.remaining < amount:
                return "city_daily"
        return None

    def mark_unscheduled(self, key: str, reason: str) -> None:
        """외부 유출 또는 재탐색까지 끝난 반납 보류만 예약 검사에서 구분한다."""
        if reason not in UNSCHEDULED_STATUSES:
            raise ValueError("반납 예약이 없는 사유를 확인하세요.")
        claim = self._pending.get(key)
        # 외부 유입처럼 이 원장에 대여 이력이 없는 경우에는 청구를 만들지 않는다.
        if claim and claim.returned is None and claim.status == "normal":
            self._pending[key] = replace(claim, status=reason)

    def settle(
        self,
        event: EventResult,
        requested: float | None,
        *,
        start: datetime | None = None,
        origin: str | None = None,
        operating: bool | None = True,
        status: str = "normal",
        processed_at: datetime | None = None,
    ) -> tuple[Payment, ...]:
        """거래 성공 시점의 방향별 조건을 저장한다. 재시도 실패와 중복 종료는 무시한다."""
        if event.kind is EventKind.TRUCK or event.outcome is not Outcome.APPLIED:
            return ()
        key = event.event_id
        claim = self._pending.get(key)
        if (
            key in self._finished
            or claim
            and (
                event.kind is EventKind.RENTAL
                or claim.returned
                or claim.status in UNSCHEDULED_STATUSES
            )
        ):
            return ()
        if status not in RETURN_STATUSES:
            raise ValueError("종료 사유를 확인하세요.")
        route = "retry" if event.retry else "diverted" if event.diverted else "original"
        terms = Terms(
            event.at, event.station_no, self.limits.safe(requested), operating, route
        )
        if event.kind is EventKind.RENTAL:
            self.advance(event.at)
            self._pending[key] = Claim(self._riders[key], terms)
            return ()
        if not claim:
            # 원장이 없는 이월·외부 유입은 출발 시각만 알려져 있다. 대여액을 소급하지 않는다.
            if start is None or origin is None:
                raise ValueError(
                    "반납 심사에 대여 이력 또는 이월 출발 시각이 필요합니다."
                )
            claim = Claim(self._riders[key], Terms(start, origin, 0))
        processed_at = processed_at or event.at
        _check_time(processed_at)
        if not claim.rental.at <= event.at <= processed_at:
            raise ValueError("대여·반납·처리 시각을 확인하세요.")
        self.advance(event.at)
        self._missing_departures += int(key not in self._pending)
        self._normal_returns += int(status == "normal")
        self._pending[key] = replace(claim, returned=terms, status=status)
        self.advance(processed_at)
        return self._review(key)

    def resolve(
        self,
        key: str,
        at: datetime,
        *,
        operating: tuple[bool, bool] | None = None,
        correct_theft: bool = False,
    ) -> tuple[Payment, ...]:
        """운영 이력 복구·월 배정 저장·도난 종료 정정 후 원 거래를 한 번만 재심사한다."""
        claim = self._pending.get(key)
        if not claim or not claim.returned:
            return ()
        self.advance(at)
        if operating is not None:
            rental, returned = claim.rental, claim.returned
            if rental.operating is None:
                rental = replace(rental, operating=operating[0])
            if returned.operating is None:
                returned = replace(returned, operating=operating[1])
            claim = replace(claim, rental=rental, returned=returned)
        if correct_theft and claim.status == "theft":
            claim = replace(claim, status="normal")
        self._pending[key] = claim
        return self._review(key)

    def allocate(self, at: datetime, points: int):
        if isinstance(self.limits, PlannedLimits):
            raise TypeError("고정 예산표의 월 배정액은 수동으로 바꿀 수 없습니다.")
        _count(points)
        self.advance(at)
        if not self.limits.allocation_pending or points < self._city:
            raise ValueError("월 배정 대기 상태와 누적액을 확인하세요.")
        self.limits = replace(
            self.limits, city_monthly=points, allocation_pending=False
        )

    def cancel_pending(self, key: str, at: datetime) -> bool:
        """미결 운행 취소는 한 번만 종결한다. 이미 승인한 액수는 취소로 소급 변경하지 않는다."""
        if key not in self._pending:
            return False
        self.advance(at)
        del self._pending[key]
        self._finished.add(key)
        return True

    def release_before(self, stop: datetime) -> tuple[Payment, ...]:
        """추가 관찰이 필요한 정책만 구간 종료 전에 보류 건을 심사한다."""
        return ()

    def _review(self, key):
        return self._approve(key)

    def _approve(
        self, key, *, minimum_minutes=5, exclusion=None, annual_remaining=None
    ):
        claim = self._pending[key]
        first, last = claim.rental, claim.returned
        assert last is not None
        if (
            claim.status == "theft"
            or self.limits.allocation_pending
            or None in (first.operating, last.operating)
        ):
            return ()
        reason = claim.status if claim.status != "normal" else exclusion
        if last.at - first.at < timedelta(minutes=minimum_minutes):
            reason = "short_trip"
        elif (
            self._tashu_history
            and not reason
            and last.at - first.at > timedelta(minutes=60)
        ) or (
            self._seoul and not reason and self._seoul.assumed_late(last.at - first.at)
        ):
            reason = "late"
        # 개인은 반납일 기준, 지자체는 처리월 기준이다.
        date = last.at.date().isoformat()
        today = self.at.date().isoformat()
        daily = self._daily if date == today else self._history[date]
        monthly = self._monthly if date[:7] == today[:7] else self._history[date[:7]]
        rider = claim.rider
        approved = potential = 0
        payments = []
        for kind, terms in ((EventKind.RENTAL, first), (EventKind.RETURN, last)):
            amount = terms.points
            if not amount:
                continue
            denied = reason or (None if terms.operating else "suspended")
            eligible = 0 if denied else min(amount, self.limits.per_trip - potential)
            potential += eligible
            # 지자체는 감액 전 방향별 금액 전부를 감당해야 한다. 한도는 실제 적립분만 소진한다.
            denied = denied or self._insufficient(amount)
            if denied:
                award, why = 0, denied
            else:
                available = {
                    "trip": self.limits.per_trip - approved,
                    "daily": self.limits.daily - daily[rider],
                    "monthly": self.limits.monthly - monthly[rider],
                }
                if annual_remaining is not None:
                    available["annual"] = annual_remaining - approved
                why = min(available, key=available.get)
                award = min(amount, available[why])
                if award == amount:
                    why = "approved"
            if award:
                self._paid[key, kind] = rider, award
                if self._tashu_history and date != today:
                    self._delayed[key, kind] = last.at.date(), self.at.date()
                daily[rider] += award
                monthly[rider] += award
                self._city += award
                approved += award
            payments.append(
                Payment(
                    self.at,
                    key,
                    kind,
                    terms.station_no,
                    rider,
                    amount,
                    award,
                    why,
                    eligible,
                    terms.at,
                    last.at,
                    terms.route,
                )
            )
        self._potential += potential
        self._finished.add(key)
        del self._pending[key]
        return tuple(payments)
