"""2시간 재고 기준의 수명과 10분마다 이동하는 시민 이용량 구간."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryProjection,
    InventoryRange,
    NetworkSnapshot,
    RangeStatus,
    StationForecast,
    StationState,
    TruckTask,
    Usage,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip, TruckCompletion
from ai_backend.rebalancing.engine.inventory import cumulative_net
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 12, 8, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
A = StationState("A", "east", 20, 2, True, neighbor_ids=("B",))
B = StationState("B", "west", 20, 0, True, neighbor_ids=("A",))
CENTERS = (CenterState("east", 1, 2, 0, 4), CenterState("west"))
CITY = NetworkSnapshot(AT, (A, B), CENTERS)
ZERO = Demand(0, 0)
BASE = StationForecast(Demand(3, 0), Demand(0, 2), Demand(0, 4))


def test_rf_example_reaches_policy_and_never_changes_physical_inventory():
    received = []

    class Policy:
        def decide(self, observation):
            received.append(observation)
            return {}

    engine = SimulationEngine(
        CITY, [], predictor=FixedDemandPredictor(BASE), policy=Policy()
    )
    step = engine.step()
    obs = received[0]
    assert obs is step.plan.decision.observation
    assert cumulative_net(BASE) == (0, -3, -1, 3)
    assert obs.projections["A"] == InventoryProjection(-1, 1, 5)
    assert obs.ranges["A"] == InventoryRange(5, 10, 15)
    assert obs.range_status["A"] == RangeStatus.COMPUTED
    assert step.snapshot.by_station["A"].inventory == 2
    with pytest.raises(TypeError):
        obs.projections["A"] = InventoryProjection(0, 0)


def test_margins_fractional_demand_and_starting_zero():
    forecast = StationForecast(Demand(-2, 1.25), Demand(0, 0.5), Demand(0, 1.5))
    assert cumulative_net(forecast) == (0, 1.25, 1.75, 3.25)
    obs = SimulationEngine(
        CITY,
        [],
        predictor=FixedDemandPredictor(forecast),
        safety_stock=1,
        spare_capacity=0,
    ).observe()
    assert obs.ranges["B"] == InventoryRange(1, 8, 16)
    assert obs.projections["B"] == InventoryProjection(1.25, 1.75, 3.25)
    outflow = StationForecast(Demand(2.1, -1), ZERO, ZERO)
    obs = SimulationEngine(CITY, [], predictor=FixedDemandPredictor(outflow)).observe()
    assert obs.ranges["A"] == InventoryRange(5, 11, 18)
    assert obs.projections["B"].after_30m == -2.1
    with pytest.raises(ValueError):
        SimulationEngine(CITY, [], safety_stock=-1)


def test_distinguish_impossible_ranges_from_missing_forecasts():
    forecasts = {
        "A": StationForecast(Demand(30, 0), ZERO, ZERO),
        "B": StationForecast(ZERO, ZERO),
    }
    obs = SimulationEngine(
        CITY, [], predictor=FixedDemandPredictor(by_station=forecasts)
    ).observe()
    assert not obs.ranges
    assert obs.range_status == {
        "A": RangeStatus.INFEASIBLE,
        "B": RangeStatus.MISSING_120M,
    }
    assert obs.projections["A"].after_30m == -28
    assert obs.projections["B"] == InventoryProjection(0, 0)
    unknown = replace(CITY, stations=(replace(A, inventory=None), B))
    assert SimulationEngine(unknown, []).observe().range_status == {
        "A": RangeStatus.UNAVAILABLE,
        "B": RangeStatus.MISSING_FORECAST,
    }


def test_expiry_and_reforecast_use_current_inventory():
    class Predictor:
        def predict(self, snapshot, *, full_plan):
            if snapshot.at == AT:
                return {"A": BASE}
            if full_plan:
                return {"B": StationForecast(ZERO, ZERO, ZERO)}
            return {"A": StationForecast(ZERO, ZERO)}

    engine = SimulationEngine(
        CITY, [Trip("t", AT, AT + M, "A", "B")], predictor=Predictor()
    )
    initial = engine.step().plan.decision.observation
    for _ in range(11):
        partial = engine.step().plan.decision.observation
        assert partial.ranges == initial.ranges
        assert partial.projections["A"] == InventoryProjection(1, 1)
    updated = engine.observe()
    assert updated.snapshot.at == AT + 120 * M
    assert updated.ranges == {"B": InventoryRange(2, 10, 18)}
    assert updated.range_status["A"] == RangeStatus.MISSING_FORECAST
    assert initial.ranges == {"A": InventoryRange(5, 10, 15)}


def test_current_operating_range_precedes_computed_until_it_expires():
    supplied = InventoryRange(1, 4, 6)

    def operating(snapshot):
        return (
            {"A": supplied, "B": InventoryRange(0, 10, 21)} if snapshot.at == AT else {}
        )

    engine = SimulationEngine(
        CITY, [], predictor=FixedDemandPredictor(BASE), operating_ranges=operating
    )
    obs = engine.step().plan.decision.observation
    assert obs.ranges == {"A": supplied, "B": InventoryRange(5, 10, 15)}
    assert obs.range_status["A"] == RangeStatus.OPERATING
    assert engine.observe().ranges["A"] == InventoryRange(5, 10, 15)
    late = SimulationEngine(
        replace(CITY, at=AT + 10 * M), [], operating_ranges=lambda _: {"B": supplied}
    )
    assert late.observe().range_status["A"] == RangeStatus.WAITING_FOR_PLAN
    assert late.observe().ranges == {"B": supplied}


def test_partial_plan_does_not_expose_extra_horizon_or_invent_starting_range():
    class AllHorizons:
        def predict(self, snapshot, *, full_plan):
            return {"A": BASE}

    engine = SimulationEngine(
        replace(CITY, at=AT + 10 * M), [], predictor=AllHorizons()
    )
    obs = engine.observe()
    assert obs.forecasts["A"].last_60m is None
    assert obs.projections["A"] == InventoryProjection(-1, 1)
    assert obs.range_status["A"] == RangeStatus.WAITING_FOR_PLAN
    assert not obs.ranges


def test_recent_usage_counts_only_successful_rider_events_and_ages_out():
    trips = [
        Trip("ok", AT, AT + 9 * M, "A", "B"),
        Trip("failed", AT, AT + 2 * M, "B", "A"),
        Trip("edge", AT + 10 * M, AT + 11 * M, "B", "A"),
    ]
    engine = SimulationEngine(CITY, trips)
    engine.schedule_completion(
        TruckCompletion("t", AT, TruckTask("truck", "A", delivery=2))
    )
    assert engine.observe().snapshot.by_station["A"].recent_10m == Usage()
    first = engine.step().snapshot
    assert first.by_station["A"].recent_10m == Usage(1, 0)
    assert first.by_station["A"].inventory == 3
    assert first.neighbor_10m["A"] == Usage(0, 1)
    assert first.neighbor_10m["B"] == Usage(1, 0)
    assert first.by_station["A"].recent_30m == Usage()
    engine.step()
    at_30 = engine.step().snapshot
    assert at_30.by_station["A"].recent_30m == Usage(1, 1)
    assert at_30.by_station["A"].recent_60m == Usage()
    assert engine.step().snapshot.by_station["A"].recent_30m == Usage(0, 1)
    engine.step()
    at_60 = engine.step().snapshot
    assert at_60.by_station["A"].recent_60m == Usage(1, 1)
    assert engine.step().snapshot.by_station["A"].recent_60m == Usage(0, 1)
    assert at_60.by_station["A"].recent_60m == Usage(1, 1)


def test_midnight_seed_preserves_missing_direction_and_station_identity():
    station = replace(
        A, usage_history=(Usage(4, 4),) * 4 + (Usage(2, None), Usage(1, 0))
    )
    initial = NetworkSnapshot(AT.replace(hour=0), (B, station), CENTERS)
    engine = SimulationEngine(initial, [])
    after = engine.step().snapshot.by_station["A"]
    assert after.recent_30m == Usage(3, None)
    assert after.recent_60m == Usage(15, None)
    assert engine.step().snapshot.by_station["A"].recent_30m == Usage(1, 0)
    assert engine.snapshot.neighbor_10m["B"] == Usage(0, 0)
    assert len(after.usage_history) == 6
    with pytest.raises(ValueError, match="이웃"):
        replace(A, neighbor_ids=("A",))
    with pytest.raises(ValueError, match="이웃"):
        replace(CITY, stations=(A,))
