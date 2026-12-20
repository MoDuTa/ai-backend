"""Compare return incentives against identical historical rental requests."""

import heapq
import math
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

from ai_backend.features.regions import SEOUL, regional_output
from ai_backend.simulation import DAY, EPOCH
from ai_backend.simulation.replay import ReplayInputs, source_for
from ai_backend.simulation.return_policy import (
    Candidate,
    Diversion,
    PolicyTrace,
    ReturnObservation,
    ReturnPolicy,
    choose,
    load_policy,
)

LOW = 2
HIGH = 15

# Within one second, finish earlier rides before lending their bikes again.
# Zero-duration rides sort by trip ID, with each departure before its own return.
OBSERVATION, EARLIER_RIDE_RETURN, ZERO_DURATION_RIDE, NEW_DEPARTURE = range(4)


def fixed_return(obs: ReturnObservation) -> int | None:
    if obs.stock + 1 >= HIGH:
        return next((c.station_no for c in obs.candidates if c.stock <= LOW), None)
    return None


def nearby(points, radius_m):
    radians = np.radians(points[["latitude", "longitude"]].to_numpy(dtype=float))
    earth = 6_371_000
    indices, distances = BallTree(radians, metric="haversine").query_radius(
        radians, r=radius_m / earth, return_distance=True, sort_results=True
    )
    ids = points.index.to_list()
    return {
        ids[i]: [
            (ids[j], max(1, math.ceil(d * earth / (10_000 / 3600))))
            for j, d in zip(js, ds)
            if i != j
        ]
        for i, (js, ds) in enumerate(zip(indices, distances))
    }


class Scenario:
    def __init__(
        self,
        stock,
        start,
        neighbors,
        reward,
        acceptance,
        policy,
        offer_limit,
        daily_budget,
        inputs,
    ):
        self.stock = stock.copy()
        self.neighbors = neighbors
        self.reward = reward
        self.acceptance = acceptance
        self.policy = policy
        self.offer_limit = offer_limit
        self.daily_budget = daily_budget
        self.offers_today = self.committed_today = self.offers = 0
        self.trace = PolicyTrace(inputs)
        self.blocked = set()
        self.pending = []
        self.clock = start
        self.low = sum(n <= LOW for n in stock.values())
        self.high = sum(n >= HIGH for n in stock.values())
        self.low_seconds = self.high_seconds = self.missed = self.paid_returns = 0

    def advance(self, t):
        self.low_seconds += (t - self.clock) * self.low
        self.high_seconds += (t - self.clock) * self.high
        self.clock = t

    def change(self, station, count):
        old = self.stock[station]
        new = old + count
        self.low += int(new <= LOW) - int(old <= LOW)
        self.high += int(new >= HIGH) - int(old >= HIGH)
        self.stock[station] = new

    def flush_before(self, t):
        while self.pending and self.pending[0][0] < t:
            arrival, station = heapq.heappop(self.pending)
            self.advance(arrival)
            self.change(station, 1)
            self.paid_returns += 1

    def event(self, t, is_return, trip_id, station, has_return):
        self.flush_before(t + 1)
        self.advance(t)
        if is_return and trip_id in self.blocked:
            self.blocked.remove(trip_id)
            return
        if station not in self.stock:
            return
        if not is_return:
            if self.stock[station] > 0:
                self.change(station, -1)
                self.trace.record(trip_id, PolicyTrace.DEPARTURE)
            else:
                self.missed += 1
                self.trace.missed.add(trip_id)
                if has_return:
                    self.blocked.add(trip_id)
            return
        self.trace.record(trip_id, PolicyTrace.RETURN)
        if self.offer_return(t, trip_id, station):
            return
        self.change(station, 1)

    def offer_return(self, t, trip_id, station):
        if (
            self.policy is None
            or self.offers_today >= self.offer_limit
            or self.committed_today + self.reward > self.daily_budget
        ):
            return False
        candidates = tuple(
            Candidate(target, self.stock[target], seconds)
            for target, seconds in self.neighbors[station]
        )
        if not candidates:
            return False
        destination = choose(
            self.policy,
            ReturnObservation(
                t,
                station,
                self.stock[station],
                candidates,
                self.reward,
                self.offer_limit - self.offers_today,
                self.daily_budget - self.committed_today,
            ),
        )
        if destination is None:
            return False
        self.offers_today += 1
        self.offers += 1
        arrival = t + destination.detour_seconds
        move = Diversion(station, destination.station_no, t, arrival)
        # Sampling by trip keeps a rider's response the same across policy runs.
        if random.Random(int(trip_id) ^ 42).random() >= self.acceptance:
            self.trace.declined[trip_id] = move
            return False
        self.committed_today += self.reward
        self.trace.diversions[trip_id] = move
        heapq.heappush(self.pending, (arrival, destination.station_no))
        return True

    def metrics(self):
        return {
            "low": self.low_seconds / 60,
            "high": self.high_seconds / 60,
            "missed": self.missed,
            "redirected": self.paid_returns,
            "points": self.paid_returns * self.reward,
        }


def compare(
    drive: Path,
    first: date,
    last: date,
    cache: Path,
    reward: int,
    acceptance: float,
    radius_m: int,
    progress=lambda day: None,
    *,
    rl_factory: str = "",
    offer_limit: int = 100,
    daily_budget: int = 30_000,
    region: str = SEOUL,
) -> dict:
    if (
        last < first
        or reward <= 0
        or not 0 <= acceptance <= 1
        or radius_m <= 0
        or offer_limit < 0
        or daily_budget < 0
    ):
        raise ValueError("기간과 고정 지급 조건을 확인하세요.")
    source = source_for(region)
    if source is None or source.observations is None:
        raise ValueError(f"기간 비교를 지원하지 않는 지역입니다. {region}")
    cache = regional_output(cache, region)
    snapshot, points = source.stations(drive, first)
    inputs = ReplayInputs(region, drive.resolve(), first, last, snapshot, points)
    initial = source.observations(drive, first)
    initial = initial[initial.observed_at_kst == first.isoformat() + " 00:00:00"]
    stock = {
        int(s): int(v)
        for s, v in initial[["station_no", "stock_count"]].itertuples(
            index=False, name=None
        )
        if s in points.index
    }
    if not stock:
        raise ValueError(
            f"{first} 00:00에 좌표와 실측 재고가 함께 있는 대여소가 없습니다."
        )
    neighbors = nearby(points.loc[list(stock)], radius_m)
    start = (first - EPOCH).days * DAY
    policies: dict[str, ReturnPolicy | None] = {"baseline": None, "fixed": fixed_return}
    if rl_factory:
        policies["rl"] = load_policy(rl_factory)
    scenarios = {
        key: Scenario(
            stock,
            start,
            neighbors,
            reward,
            acceptance,
            policy,
            offer_limit,
            daily_budget,
            inputs,
        )
        for key, policy in policies.items()
    }
    baseline = scenarios["baseline"]
    days = []
    errors = samples = opportunities = 0
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        progress(day)
        begin = start + offset * DAY
        stop = begin + DAY
        previous = {key: s.metrics() for key, s in scenarios.items()}
        for s in scenarios.values():
            s.offers_today = s.committed_today = 0
        events = []
        for trip, depart, arrive, origin, destination in source.daily_trips(
            drive, day, cache, months=inputs.months
        ).itertuples(index=False, name=None):
            if begin <= depart < stop:
                order = ZERO_DURATION_RIDE if depart == arrive else NEW_DEPARTURE
                events.append((depart, order, trip, False, origin, arrive >= depart))
            if begin <= arrive < stop:
                order = ZERO_DURATION_RIDE if depart == arrive else EARLIER_RIDE_RETURN
                events.append((arrive, order, trip, True, destination, False))
        observed = source.observations(drive, day)
        hourly = {}
        for stamp, rows in observed.groupby("observed_at_kst"):
            t = begin + stamp.hour * 3600
            if t > start:
                hourly[t] = rows
                events.append((t, OBSERVATION, 0, False, 0, False))
        opportunities += len(stock) * (23 if offset == 0 else 24)
        for t, order, trip, is_return, station, has_return in sorted(events):
            if order == OBSERVATION:
                for key, value in hourly[t][["station_no", "stock_count"]].itertuples(
                    index=False, name=None
                ):
                    if key in stock:
                        errors += abs(baseline.stock[key] - int(value))
                        samples += 1
            else:
                for scenario in scenarios.values():
                    scenario.event(t, is_return, trip, station, has_return)
        row = {"day": day.isoformat()}
        for key, scenario in scenarios.items():
            scenario.flush_before(stop)
            scenario.advance(stop)
            row[key] = {k: v - previous[key][k] for k, v in scenario.metrics().items()}
        days.append(row)
    return {
        **{key: s.metrics() for key, s in scenarios.items()},
        "offers": {key: s.offers for key, s in scenarios.items()},
        "traces": {key: s.trace for key, s in scenarios.items()},
        "days": days,
        "stations": len(stock),
        "samples": samples,
        "coverage": samples / opportunities,
        "mae": errors / samples if samples else None,
    }
