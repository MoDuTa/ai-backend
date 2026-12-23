"""한 구간의 실제 사건을 서울 공통 보상과 센터별 기여분으로 분해한다."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from types import MappingProxyType

from ..contracts import PolicyInput
from .citizens import CitizenChoice
from .events import EventKind, EventResult, Outcome
from .mileage import Payment

REWARD_WEIGHTS = MappingProxyType(
    {
        "failures": 5,
        "imbalance_minutes": 0.1,
        "approved_points": 0.001,
        "distance_km": 0.2,
        "detour_minutes": 0.05,
    }
)


@dataclass(frozen=True, slots=True)
class RewardTerms:
    failures: int = 0
    imbalance_minutes: float = 0
    approved_points: int = 0
    distance_km: float = 0
    detour_minutes: float = 0
    # 기준이 없는 지점을 정상으로 해석하지 않도록 B의 관측 범위도 함께 기록한다.
    covered_station_minutes: float = 0

    def score(
        self,
        *,
        include_imbalance: bool = True,
        cost_scale: float = 1.0,
        weights=REWARD_WEIGHTS,
    ) -> float:
        cost = (
            weights["approved_points"] * self.approved_points
            + weights["distance_km"] * self.distance_km
            + weights["detour_minutes"] * self.detour_minutes
        )
        imbalance = (
            weights["imbalance_minutes"] * self.imbalance_minutes
            if include_imbalance
            else 0
        )
        return -(weights["failures"] * self.failures + imbalance + cost_scale * cost)

    @classmethod
    def total(cls, rows: Iterable["RewardTerms"]) -> "RewardTerms":
        rows = tuple(rows)
        return cls(
            sum(r.failures for r in rows),
            fsum(r.imbalance_minutes for r in rows),
            sum(r.approved_points for r in rows),
            fsum(r.distance_km for r in rows),
            fsum(r.detour_minutes for r in rows),
            fsum(r.covered_station_minutes for r in rows),
        )


@dataclass(frozen=True, slots=True)
class StepReward:
    seoul: RewardTerms
    by_center: Mapping[str | None, RewardTerms]


def score_interval(
    observation: PolicyInput,
    stop: datetime,
    events: Iterable[EventResult],
    payments: Iterable[Payment],
    moves: Iterable[CitizenChoice],
    distance_m: Mapping[str, int],
    *,
    midnight_pending: Iterable[CitizenChoice] = (),
    actual=None,
) -> StepReward:
    """자정 미완료는 최초 요청 센터에 실패 1건으로 귀속하고 이월 도착은 재평가하지 않는다."""
    # 보상은 관측 마감이 아닌 실제 적용 시점 재고에서 적분한다.
    snapshot = actual if actual is not None else observation.snapshot
    stations = snapshot.by_station
    start = snapshot.at
    duration = (stop - start).total_seconds()
    failures = Counter(stations[move.original].center_id for move in midnight_pending)
    points = Counter()
    walking = Counter()
    covered = Counter()
    outside = Counter()
    centers = {c.center_id for c in snapshot.centers}
    if not centers.issuperset(distance_m):
        raise ValueError("미등록 센터의 차량 주행거리입니다.")
    # 마지막 재고 변경 시각부터 다음 변경까지 구간을 나눠 적분한다.
    changes = defaultdict(list)
    for event in events:
        if event.outcome is Outcome.APPLIED:
            if event.before != event.after:
                changes[event.station_no].append(event)
        elif (
            event.kind is not EventKind.TRUCK
            and not event.retry
            and not event.carried_over
        ):
            failures[stations[event.station_no].center_id] += 1

    for number, station in stations.items():
        center = station.center_id
        centers.add(center)
        bounds = observation.ranges.get(number)
        stock = station.inventory
        if (
            bounds is None
            or not station.operating
            or stock is None
            or station.capacity == 0
        ):
            continue
        covered[center] += duration
        since = start
        for event in changes.get(number, ()):
            if not bounds.minimum <= stock <= bounds.maximum:
                outside[center] += (event.at - since).total_seconds()
            since, stock = event.at, event.after
        if not bounds.minimum <= stock <= bounds.maximum:
            outside[center] += (stop - since).total_seconds()

    for payment in payments:
        points[stations[payment.station_no].center_id] += payment.approved
    for move in moves:
        if move.retry or not move.accepted:
            continue
        # 10분 경계를 넘은 이동은 이번 구간과 겹친 시간만 원래 지점에 귀속한다.
        end = min(stop, move.at + move.alternative.delay)
        walking[stations[move.original].center_id] += (
            end - max(start, move.at)
        ).total_seconds()

    rows = {
        key: RewardTerms(
            failures[key],
            outside[key] / 60,
            points[key],
            distance_m.get(key, 0) / 1000,
            walking[key] / 60,
            covered[key] / 60,
        )
        for key in sorted(centers, key=lambda k: k or "")
    }
    return StepReward(RewardTerms.total(rows.values()), MappingProxyType(rows))
