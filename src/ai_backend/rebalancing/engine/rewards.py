"""실제 사건으로 계산하는 10분 도시 보상과 센터별 원항목."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from math import fsum
from types import MappingProxyType

from ..contracts import PolicyInput
from .citizens import SECONDS_PER_METER, CitizenChoice, RentalWalk
from .events import EventKind, EventResult, Outcome
from .mileage import Payment

REWARD_WEIGHTS = MappingProxyType(
    {
        "failures": 1.0,
        "abandonments": 1.0,
        "empty_minutes": 0.002,
        "excess_minutes": 0.0005,
        "approved_points": 0.0002,
        "distance_km": 0.04,
        "handling_minutes": 0.005,
        "detour_minutes": 0.01,
    }
)

# 시민 반납 상한과 트럭 긴급 수거선은 다른 설정이다.
EXCESS_PERCENT = MappingProxyType({"seoul": 200, "daejeon": 100})


@dataclass(frozen=True, slots=True)
class RewardTerms:
    failures: int = 0
    abandonments: int = 0
    empty_minutes: float = 0
    excess_minutes: float = 0
    approved_points: int = 0
    distance_km: float = 0
    handling_minutes: float = 0
    detour_minutes: float = 0
    # 아래는 점검용이다. 미판정·보류·무상 우회·권장 범위 이탈은 직접 감점하지 않는다.
    unknown_attempts: int = 0
    held_returns: int = 0
    retry_minutes: float = 0
    empty_coverage_minutes: float = 0
    excess_coverage_minutes: float = 0
    imbalance_minutes: float = 0
    covered_station_minutes: float = 0

    def losses(self, *, weights=REWARD_WEIGHTS) -> dict[str, float]:
        return {key: weights[key] * getattr(self, key) for key in REWARD_WEIGHTS}

    def score(
        self,
        *,
        include_imbalance: bool = True,
        cost_scale: float = 1.0,
        weights=REWARD_WEIGHTS,
    ) -> float:
        losses = self.losses(weights=weights)
        if not include_imbalance:
            losses["empty_minutes"] = losses["excess_minutes"] = 0
        # 운영비 민감도에서는 시민 부담과 실패 계수를 바꾸지 않는다.
        for key in ("approved_points", "distance_km", "handling_minutes"):
            losses[key] *= cost_scale
        return -fsum(losses.values())

    @classmethod
    def total(cls, rows: Iterable["RewardTerms"]) -> "RewardTerms":
        rows = tuple(rows)
        totals = {}
        for f in fields(cls):
            aggregate = sum if f.type is int else fsum
            totals[f.name] = aggregate(getattr(row, f.name) for row in rows)
        return cls(**totals)


@dataclass(frozen=True, slots=True)
class StepReward:
    seoul: RewardTerms
    by_center: Mapping[str | None, RewardTerms]

    def with_settlement(self, extra: "StepReward") -> "StepReward":
        if self.by_center.keys() != extra.by_center.keys():
            raise ValueError("정산 전후 센터가 다릅니다.")
        rows = {
            key: RewardTerms.total((terms, extra.by_center[key]))
            for key, terms in self.by_center.items()
        }
        return StepReward(RewardTerms.total(rows.values()), MappingProxyType(rows))


@dataclass(frozen=True, slots=True)
class WalkOpening:
    """자전거를 보유하지 않은 시민의 반납 후 잔여 보행과 대여 전 예약을 인계한다."""

    at: datetime
    walks: tuple[tuple[str, datetime, bool], ...]
    rentals: tuple[RentalWalk, ...] = ()

    def restore(self, snapshot) -> list[tuple[str, datetime, bool]]:
        if snapshot.at != self.at:
            raise ValueError("보행 인계 시각이 초기 재고 시각과 다릅니다.")
        for origin, end, retry in self.walks:
            if (
                origin not in snapshot.by_station
                or not isinstance(end, datetime)
                or end.utcoffset() is None
                or end <= self.at
                or type(retry) is not bool
            ):
                raise ValueError(
                    "이월 보행의 원요청 지점·종료 시각·재탐색 여부를 확인하세요."
                )
        return list(self.walks)


@dataclass(slots=True)
class RewardState:
    """직전 구간에서 아직 결과가 나지 않은 재탐색과 반납 후 보행만 유지한다."""

    retries: dict[tuple[EventKind, str], tuple[str, bool]] = field(default_factory=dict)
    walks: list[tuple[str, datetime, bool]] = field(default_factory=list)


def _citizen_terms(events, moves, state, start, stop, stations, totals):
    # 유도 후 실패하면 무료 재탐색의 출발지와 원요청 지점이 다를 수 있다.
    origins = {}
    retries = set()
    for move in moves:
        if not move.accepted:
            continue
        key = (move.kind, move.trip_id)
        if move.retry:
            retries.add(key)
        else:
            origins[key] = move.original
        end = min(stop, move.at + move.alternative.delay)
        seconds = max(0, (end - max(start, move.at)).total_seconds())
        origin = origins.get(key, state.retries.get(key, (move.original, True))[0])
        row = totals[stations[origin].center_id]
        row["retry_minutes" if move.retry else "detour_minutes"] += seconds / 60

    def walk(origin, at, end, retry):
        row = totals[stations[origin].center_id]
        row["retry_minutes" if retry else "detour_minutes"] += (
            min(stop, end) - at
        ).total_seconds() / 60
        if end > stop:
            state.walks.append((origin, end, retry))

    ongoing, state.walks = state.walks, []
    for origin, end, retry in ongoing:
        walk(origin, start, end, retry)

    for event in events:
        if event.kind is EventKind.TRUCK:
            continue
        key = (event.kind, event.event_id)
        row = totals[stations[event.station_no].center_id]
        known = event.outcome is not Outcome.UNKNOWN_INVENTORY
        origin = origins.get(key, event.station_no)
        if event.retry:
            origin, first_known = state.retries.pop(key)
            known = known and first_known
        if event.post_walk_m:
            end = event.at + timedelta(seconds=event.post_walk_m * SECONDS_PER_METER)
            walk(origin, event.at, end, event.retry)
        if event.outcome is Outcome.APPLIED:
            continue
        if event.outcome is Outcome.UNKNOWN_INVENTORY:
            row["unknown_attempts"] += 1
        elif not event.retry:
            row["failures"] += 1
        if not event.retry and key in retries:
            state.retries[key] = (origin, known)
        elif event.kind is EventKind.RETURN:
            # 반납 미해결 자전거는 엔진의 보류 수량에 남는다.
            row["held_returns"] += 1
        elif known:
            totals[stations[origin].center_id]["abandonments"] += 1


def score_interval(
    observation: PolicyInput | None,
    stop: datetime,
    events: Iterable[EventResult],
    payments: Iterable[Payment],
    moves: Iterable[CitizenChoice],
    distance_m: Mapping[str, int],
    *,
    handling_seconds: Mapping[str, int] | None = None,
    excess_percent: int = 200,
    state: RewardState | None = None,
    actual=None,
) -> StepReward:
    """정책의 관측 마감 시각과 구분해 실제 적용 시점부터 사건 사이 재고를 적분한다."""
    # 종료 정산은 새 정책 관측을 만들지 않으며 재고 노출 시간을 연장하지 않는다.
    if observation is None and actual is None:
        raise ValueError("정산에는 자정 실측 상태가 필요합니다.")
    snapshot = actual if actual is not None else observation.snapshot
    stations, start = snapshot.by_station, snapshot.at
    duration = (stop - start).total_seconds() / 60
    handling_seconds = handling_seconds or {}
    totals = {c.center_id: Counter() for c in snapshot.centers}
    if (distance_m.keys() | handling_seconds.keys()) - totals.keys():
        raise ValueError("미등록 센터의 차량 주행거리 또는 작업시간입니다.")
    for center, row in totals.items():
        row["distance_km"] = distance_m.get(center, 0) / 1000
        row["handling_minutes"] = handling_seconds.get(center, 0) / 60
    changes = defaultdict(list)
    events = tuple(events)
    for event in events:
        if event.outcome is Outcome.APPLIED and event.before != event.after:
            changes[event.station_no].append(event)

    for number, station in stations.items():
        center = station.center_id
        if center not in totals:
            totals[center] = Counter()
        stock = station.inventory
        if observation is None or not station.operating or stock is None:
            continue
        row = totals[center]
        row["empty_coverage_minutes"] += duration
        capacity = station.capacity
        bounds = observation.ranges.get(number)
        if capacity:
            row["excess_coverage_minutes"] += duration
            if bounds is not None:
                row["covered_station_minutes"] += duration
        since = start
        for event in (*changes.get(number, ()), None):
            until = event.at if event else stop
            minutes = (until - since).total_seconds() / 60
            if stock == 0:
                row["empty_minutes"] += minutes
            if capacity and stock * 100 >= capacity * excess_percent:
                row["excess_minutes"] += minutes
            if capacity and bounds and not bounds.minimum <= stock <= bounds.maximum:
                row["imbalance_minutes"] += minutes
            if event:
                since, stock = until, event.after

    _citizen_terms(
        events,
        moves,
        state if state is not None else RewardState(),
        start,
        stop,
        stations,
        totals,
    )
    for payment in payments:
        totals[stations[payment.station_no].center_id]["approved_points"] += (
            payment.approved
        )
    rows = {
        key: RewardTerms(**totals[key]) for key in sorted(totals, key=lambda k: k or "")
    }
    return StepReward(RewardTerms.total(rows.values()), MappingProxyType(rows))
