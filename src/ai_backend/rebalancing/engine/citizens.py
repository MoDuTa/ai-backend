"""시민의 대여·반납 제안과 이동. 실제 지급은 거래가 성공한 시점에 따로 판단한다."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from hashlib import blake2b
from math import exp, isfinite
from types import MappingProxyType

from ..contracts import NetworkSnapshot, StationAction
from .events import EventKind, Trip
from .mileage import policy_points
from .network import Interval, ReturnLimit
from .operating import rental_allowed

SECONDS_PER_METER = 0.75  # 100m에 1.25분
RADIUS_M = 300
# Vélib 설문 표 1의 양 끝점 평균. 100m 단위 (하한, 상한] 구간이며 서울 실측값은 아니다.
EMPTY_RETRY_BANDS = (0.965, 0.89, 0.74, 0.535, 0.35)
EMPTY_RETRY_RADIUS_M = 100 * len(EMPTY_RETRY_BANDS)
MAX_OPTIONS = 3
BIKE_SECONDS_PER_METER = 3.6 / 15
# 화면과 저장 설정은 기존 절편 키를 유지한다. R0은 절편을 사용하지 않는다.
PROFILES = {None: ("R0", 0.0), -2.5: ("R1", 0.1), -1.5: ("R2", 0.3), -0.5: ("R3", 0.5)}


@dataclass(frozen=True, slots=True)
class OfferNetwork:
    """한 기준판의 시민 제안 후보를 정책에서도 공유한다. 재고와 운영 여부는 회차별로 읽는다."""

    # 매 회차 전체 간선을 해싱하지 않는다. 캐시 적중 여부는 실제 후보와 거리까지 비교한다.
    options: Mapping[str, tuple["ReturnOption", ...]] = field(hash=False)
    limit: ReturnLimit
    missing_locations: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(
            self,
            "options",
            MappingProxyType({k: tuple(v) for k, v in self.options.items()}),
        )
        object.__setattr__(self, "missing_locations", frozenset(self.missing_locations))
        object.__setattr__(self, "limit", ReturnLimit(self.limit))


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """조건부 수락 점수의 P당 이득과 m당 부담. M1의 거리는 지점 간 거리로 근사한다."""

    per_point: float = 0.01
    per_meter: float = 0.008

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in (self.per_point, self.per_meter)):
            raise ValueError("보상·거리 민감도는 0 이상의 유한한 값이어야 합니다.")


M0 = Sensitivity()
M1 = Sensitivity(0.002, 0.004)  # 반납지 선택 기울기, κ=1 가정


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

    def travel(self, kind: EventKind) -> "ReturnOption":
        # 명시적으로 초만 준 경로는 입력 시간을 보존한다.
        if kind is EventKind.RENTAL or self.distance_m is None:
            return self
        return replace(
            self,
            delay=timedelta(
                seconds=max(1, round(self.meters * BIKE_SECONDS_PER_METER))
            ),
        )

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
    original_points: float
    offered_points: float
    probability: float
    draw: float | None
    original_nominal: int = 0
    offered_nominal: int = 0
    retry_draw: float | None = None

    @property
    def incremental_points(self) -> float:
        return self.offered_points - self.original_points

    @property
    def retry(self) -> bool:
        """무상 이동은 마일리지 수락 추첨과 구분해 실제 출발한 건만 기록한다."""
        return self.draw is None

    @property
    def accepted(self) -> bool:
        return self.draw is None or self.draw < self.probability


@dataclass(frozen=True, slots=True)
class RentalWalk:
    """보행 시간을 반영한 대여 예약. 자전거는 도착 후에만 인수한다."""

    trip: Trip
    choice: CitizenChoice
    retry_context: tuple[str, bool] | None

    def validate(self, snapshot: NetworkSnapshot, external: frozenset[str]) -> None:
        trip, move, context = self.trip, self.choice, self.retry_context
        if (
            move.kind is not EventKind.RENTAL
            or not move.accepted
            or move.trip_id != trip.trip_id
            or move.original not in snapshot.by_station
            or trip.origin not in snapshot.by_station
            or (
                trip.destination not in snapshot.by_station
                and trip.destination not in external
            )
            or trip.requested_at is None
            or not trip.requested_at <= move.at < snapshot.at <= trip.start
            or move.alternative.station_no != trip.origin
            or move.at + move.alternative.delay != trip.start
            or move.retry != (context is not None)
            or (
                context is not None
                and (
                    len(context) != 2
                    or context[0] not in snapshot.by_station
                    or type(context[1]) is not bool
                )
            )
        ):
            raise ValueError("이월 대여 예약과 보행 기록이 일치하지 않습니다.")


# 사용자별 한도 등을 반영할 때는 표시 가능한 금액만 조회한다. 이 단계에서 차감하지 않는다.
type Quote = Callable[[str, EventKind, str, datetime, int], float]


@dataclass(frozen=True, slots=True)
class Opportunity:
    """재시도와 도착 사건을 제외한 최초 요청. 미인지자의 유효 후보도 따로 센다."""

    trip_id: str
    kind: EventKind
    awareness_draw: float
    aware: bool
    candidate: bool
    carry_in: bool


RESPONSE_MULTIPLIERS = (1.0, 0.5, 0.0)


@dataclass(frozen=True, slots=True)
class CitizenResponse:
    seed: int = 0
    intercept: float | None = -1.5
    quote: Quote | None = None
    awareness: float | None = None
    region: str = "seoul"
    rental_sensitivity: Sensitivity = M0
    return_sensitivity: Sensitivity = M0
    maximize_utility: bool = False
    response_multiplier: float = 1.0
    retry_profile: str | None = None
    tashu_operating: bool = False

    def for_operating_day(self):
        if self.tashu_operating:
            return self
        return replace(
            self,
            tashu_operating=True,
            rental_sensitivity=M0,
            return_sensitivity=M1,
            maximize_utility=True,
            retry_profile="distance_v1",
        )

    def __post_init__(self):
        if (
            type(self.response_multiplier) not in (int, float)
            or self.response_multiplier not in RESPONSE_MULTIPLIERS
        ):
            raise ValueError("시민 반응 배율은 0·0.5·1 중 하나입니다.")
        if self.tashu_operating and (
            self.region != "daejeon"
            or self.retry_profile not in ("nearby", "distance_v1")
            or not self.maximize_utility
            or self.rental_sensitivity != M0
            or self.return_sensitivity not in (M0, M1)
        ):
            raise ValueError("대전 운영일 시민 반응 판본을 확인하세요.")
        if (
            self.retry_profile is not None
            and not self.tashu_operating
            and (
                self.region != "seoul"
                or self.retry_profile not in ("nearby", "distance_v1", "half_v1", "off")
            )
        ):
            raise ValueError("서울 대여 재탐색 조건을 확인하세요.")
        if type(self.seed) is not int or (
            self.intercept is not None and not isfinite(self.intercept)
        ):
            raise ValueError("시민 반응 시드와 절편을 확인하세요.")
        if not 0 <= self.awareness_rate <= 1 or (
            self.intercept is None and self.awareness_rate
        ):
            raise ValueError("인지율은 0~1이고 R0에서는 0이어야 합니다.")
        if not self.region or "/" in self.region:
            raise ValueError("시민 난수의 지역을 확인하세요.")

    @property
    def awareness_rate(self) -> float:
        if self.awareness is not None:
            return self.awareness
        return PROFILES.get(self.intercept, PROFILES[-1.5])[1]

    def settings(self) -> dict:
        return {
            "region": self.region,
            "awareness": self.awareness_rate,
            "intercept": self.intercept,
            "rental": asdict(self.rental_sensitivity),
            "return": asdict(self.return_sensitivity),
            "maximize_utility": self.maximize_utility,
            **({"tashu_operating": "D-1"} if self.tashu_operating else {}),
            **({"retry_profile": self.retry_profile} if self.retry_profile else {}),
            **(
                {"response_multiplier": float(self.response_multiplier)}
                if self.response_multiplier != 1
                else {}
            ),
        }

    def empty_retry_probability(self, meters: float) -> float:
        """첫 고갈 이후 가장 가까운 한 곳에 갈 확률. 두 번째 후보로 다시 추첨하지 않는다."""
        if self.retry_profile == "off":
            return 0.0
        if self.retry_profile == "nearby":
            return float(meters <= RADIUS_M)
        for band, probability in enumerate(EMPTY_RETRY_BANDS, 1):
            if meters <= 100 * band:
                return probability * (0.5 if self.retry_profile == "half_v1" else 1.0)
        return 0.0

    def _utility(self, delta_points, distance_m, kind):
        coefficients = (
            self.rental_sensitivity
            if kind is EventKind.RENTAL
            else self.return_sensitivity
        )
        return (
            coefficients.per_point * delta_points - coefficients.per_meter * distance_m
        )

    def probability(
        self, delta_points: float, distance_m: float, kind: EventKind = EventKind.RENTAL
    ) -> float:
        if (
            self.intercept is None
            or delta_points <= 0
            or not 0 <= distance_m <= RADIUS_M
        ):
            return 0.0
        z = self.intercept + self._utility(delta_points, distance_m, kind)
        # 인지·후보·난수는 유지하고 유효 제안을 수락하는 확률만 바꾼다.
        base = 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))
        return base * self.response_multiplier

    def draw(
        self,
        at: datetime,
        trip_id: str,
        kind: EventKind,
        decision: str = "accept",
        attempt: int = 0,
    ) -> float:
        # 가변 길이 운행 ID는 맨 끝에 둔다. 정책·처리 순서·도착일은 키에 넣지 않는다.
        key = f"{self.region}/{at.date()}/{self.seed}/{kind.name}/{decision}/{attempt}/{trip_id}".encode()
        bits = int.from_bytes(blake2b(key, digest_size=8).digest(), "big")
        return (bits >> 11) / (1 << 53)

    def _points(
        self,
        actions: Mapping[str, StationAction],
        station: str,
        trip_id: str,
        at: datetime,
        kind: EventKind,
    ) -> float:
        nominal = policy_points(actions.get(station), kind)
        if not nominal:
            return 0
        points = (
            nominal
            if self.quote is None
            else self.quote(trip_id, kind, station, at, nominal)
        )
        if type(points) not in (int, float) or not 0 <= points <= nominal:
            raise ValueError(f"기대 적립액은 0~{nominal} 범위여야 합니다.")
        return points

    def _candidate(self, trip, kind, at, original, interval, options, actions, audit):
        """인지와 무관한 기회 집계도 같은 후보 규칙을 쓴다. 추첨이나 예약은 하지 않는다."""
        available = (
            interval.can_rent if kind is EventKind.RENTAL else interval.can_return
        )
        if not actions or not available(original):
            return None
        trip_id = trip.trip_id
        base = self._points(actions, original, trip_id, at, kind)
        if audit is not None:
            audit["original_nominal"] += policy_points(actions.get(original), kind)
            audit["original_displayed"] += base
        best = None
        best_score = -float("inf")
        checked = 0
        for option in options:
            if checked >= MAX_OPTIONS or option.meters > RADIUS_M:
                break
            station = option.station_no
            if station == original or not interval.operating(station):
                continue
            checked += 1
            if audit is not None:
                audit["screened"] += 1
            if not available(station):
                continue
            if (
                self.tashu_operating
                and kind is EventKind.RENTAL
                and not rental_allowed(at + option.delay)
            ):
                if audit is not None:
                    audit["paid_closed"] += 1
                continue
            points = self._points(actions, station, trip_id, at, kind)
            if (
                self.tashu_operating
                and kind is EventKind.RETURN
                and points > base
                and at - trip.start + option.travel(kind).delay > timedelta(minutes=60)
            ):
                if audit is not None:
                    audit["d1_excluded"] += 1
                continue
            if points <= base:
                continue
            if not self.maximize_utility:
                return option, base, points
            score = self._utility(points - base, option.meters, kind)
            if best is None or score > best_score:
                best, best_score = (option, base, points), score
        return best

    def choose(
        self,
        trip: Trip,
        kind: EventKind,
        interval: Interval,
        options: Mapping[str, tuple[ReturnOption, ...]],
        actions: Mapping[str, StationAction],
        *,
        retry: bool = False,
        opportunities: list[Opportunity] | None = None,
        operating_start: datetime | None = None,
        audit=None,
    ) -> CitizenChoice | None:
        rental = kind is EventKind.RENTAL
        at, original = (
            (trip.start, trip.origin) if rental else (trip.end, trip.destination)
        )
        nearby = options.get(original, ())
        if retry:
            # 실패 후 무상 재탐색은 지급액과 무관하며 새로운 선택 기회로 세지 않는다.
            available = interval.can_rent if rental else interval.can_return
            closed = False
            if self.tashu_operating and not rental:
                return None
            for option in nearby:
                if self.tashu_operating and option.meters > (
                    RADIUS_M if self.retry_profile == "nearby" else EMPTY_RETRY_RADIUS_M
                ):
                    break
                if interval.operating(option.station_no) and available(
                    option.station_no
                ):
                    if self.tashu_operating and not rental_allowed(at + option.delay):
                        closed = True
                        continue
                    probability = 1.0
                    draw = None
                    if self.retry_profile is not None:
                        if rental:
                            probability = self.empty_retry_probability(option.meters)
                            draw = self.draw(
                                trip.requested_at or trip.start,
                                trip.trip_id,
                                kind,
                                "empty_retry",
                            )
                            if audit is not None:
                                band = retry_band(option.meters)
                                audit[f"band_{band}_eligible"] += 1
                                audit[f"band_{band}_probability"] = probability
                                audit[
                                    f"band_{band}_started"
                                    if draw < probability
                                    else f"band_{band}_declined"
                                ] += 1
                                audit[
                                    "started" if draw < probability else "declined"
                                ] += 1
                            if draw >= probability:
                                return None
                        elif option.meters > RADIUS_M:
                            return None
                    return CitizenChoice(
                        at,
                        trip.trip_id,
                        kind,
                        original,
                        option.travel(kind),
                        0,
                        0,
                        probability if self.retry_profile else 0,
                        None,
                        retry_draw=draw if self.tashu_operating else None,
                    )
            if audit is not None:
                audit["closed" if closed else "no_candidate"] += 1
            return None
        requested = trip.requested_at or trip.start
        awareness_draw = self.draw(requested, trip.trip_id, kind, "aware")
        aware = awareness_draw < self.awareness_rate
        best = self._candidate(
            trip, kind, at, original, interval, nearby, actions, audit
        )
        if opportunities is not None:
            opportunities.append(
                Opportunity(
                    trip.trip_id,
                    kind,
                    awareness_draw,
                    aware,
                    best is not None,
                    requested < operating_start
                    if operating_start is not None
                    else requested.date() < at.date(),
                )
            )
        if not aware or best is None:
            return None
        option, base, points = best
        if audit is not None:
            audit["offered_nominal"] += policy_points(
                actions.get(option.station_no), kind
            )
            audit["offered_displayed"] += points
        return CitizenChoice(
            at,
            trip.trip_id,
            kind,
            original,
            option.travel(kind),
            base,
            points,
            self.probability(points - base, option.meters, kind),
            self.draw(requested, trip.trip_id, kind),
            policy_points(actions.get(original), kind),
            policy_points(actions.get(option.station_no), kind),
        )


def retry_band(meters):
    return next(
        edge for edge in range(100, EMPTY_RETRY_RADIUS_M + 1, 100) if meters <= edge
    )
