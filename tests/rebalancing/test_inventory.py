"""2시간 재고 기준의 수명과 10분마다 이동하는 시민 이용량 구간."""

from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryProjection,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    RangeStatus,
    StationForecast,
    StationState,
    TruckTask,
    Usage,
)
from ai_backend.rebalancing.engine import (
    ReturnLimit,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.engine.inventory import cumulative_net
from ai_backend.rebalancing.fieldops.goals import emergency_pickup
from ai_backend.rebalancing.policies import ForecastMileage, RiskRule, remaining_limits
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 12, 8, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
A = StationState("A", "east", 20, 2, True, neighbor_ids=("B",))
B = StationState("B", "west", 20, 0, True, neighbor_ids=("A",))
CENTERS = (CenterState("east", 1, 2, 0, 4), CenterState("west"))
CITY = NetworkSnapshot(AT, (A, B), CENTERS)
ZERO = Demand(0, 0)
BASE = StationForecast(Demand(3, 0), Demand(0, 2), Demand(0, 4))


@pytest.mark.parametrize("outflow", [True, False])
def test_rule_does_not_count_first_half_hour_twice(outflow):
    # P11: 누적 변화 0, -6, -8, -4와 그 반대 방향.
    forecast = (
        StationForecast(Demand(6, 0), Demand(2, 0), Demand(0, 4))
        if outflow
        else StationForecast(Demand(0, 6), Demand(0, 2), Demand(4, 0))
    )
    city = replace(CITY, stations=(replace(A, inventory=12 if outflow else 8), B))
    obs = SimulationEngine(city, [], predictor=FixedDemandPredictor(forecast)).observe()
    assert obs.ranges["A"] == (
        InventoryRange(10, 14, 18) if outflow else InventoryRange(2, 6, 10)
    )
    assert obs.projections["A"].after_30m == (6 if outflow else 14)
    assert ForecastMileage().decide(obs)["A"].mileage == Mileage.NONE
    assert remaining_limits(obs, "A") == (4, 16)
    assert ForecastMileage(RiskRule.REMAINING).decide(obs)["A"].mileage == Mileage.NONE


def test_remaining_demand_and_midperiod_fallback_use_latest_stock():
    base = StationForecast(Demand(6, 0), Demand(2, 0), Demand(0, 4))
    city = replace(CITY, stations=(replace(A, inventory=9), B))
    engine = SimulationEngine(
        city, [Trip("ride", AT, AT + M, "A", "B")], predictor=FixedDemandPredictor(base)
    )
    engine.schedule_completion(
        TruckCompletion("t", AT + 2 * M, TruckTask("truck", "A", delivery=2))
    )
    obs = engine.step().plan.decision.observation
    rule_b = ForecastMileage(RiskRule.REMAINING)
    # 3대는 안전 재고 이상이지만 남은 수요까지 고려하면 하한 4대에 미달한다.
    assert ForecastMileage().decide(obs)["A"].mileage == Mileage.NONE
    assert rule_b.decide(obs)["A"].mileage == Mileage.RETURN_100
    now = engine.observe()
    assert now.snapshot.by_station["A"].inventory == 10
    assert now.projections["A"].after_30m == 4
    assert now.ranges == obs.ranges
    assert remaining_limits(now, "A") is None
    assert "A" not in rule_b.decide(now)
    audit = Counter()
    fallback = ForecastMileage(RiskRule.REMAINING_OR_SAFETY, audit=audit)
    assert fallback.decide(now)["A"].mileage == Mileage.NONE
    assert audit["eligible"] == audit["fallback"] == 2
    for _ in range(5):
        engine.step()
    assert remaining_limits(engine.observe(), "A") == (4, 18)


def test_safety_thresholds_follow_engine_but_zero_stock_still_counts():
    city = replace(CITY, stations=(replace(A, inventory=19), B))
    obs = SimulationEngine(
        city,
        [],
        predictor=FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO)),
        safety_stock=0,
        spare_capacity=1,
    ).observe()
    actions = ForecastMileage().decide(obs)
    assert actions["A"].mileage == Mileage.NONE
    assert actions["B"].mileage == Mileage.RETURN_200


def test_shortening_uses_same_forecast_and_refreshes_only_expired_station():
    calls = []

    class Predictor:
        def predict(self, snapshot, *, full_plan):
            minute = (snapshot.at - AT) // M
            if full_plan:
                calls.append(minute)
            first = StationForecast(ZERO, ZERO, Demand(20, 0))
            second = StationForecast(Demand(3, 0), Demand(17, 0), ZERO)
            return {
                "A": first if minute in (0, 90) else second,
                "B": BASE if minute == 0 else first,
            }

    engine = SimulationEngine(CITY, [], predictor=Predictor())
    views = {
        minute: engine.step().plan.decision.observation for minute in range(0, 131, 10)
    }
    assert calls == [0, 60, 90, 120]
    first = views[0].range_plans["A"]
    assert first.conflict == 4 and first.horizon_minutes == 60
    assert views[50].range_plans["A"] == first
    assert views[50].ranges["A"] == InventoryRange(2, 10, 18)
    assert views[60].range_status["A"] == RangeStatus.SHORTENED
    assert views[60].range_plans["A"].horizon_minutes == 30
    assert views[60].ranges["A"] == InventoryRange(5, 11, 18)
    assert views[60].projections["A"].after_120m is None
    assert views[90].range_plans["A"].expires_at == AT + 120 * M
    assert views[110].range_plans["B"] == views[0].range_plans["B"]
    assert views[120].range_plans["B"].calculated_at == AT + 120 * M
    assert views[130].range_plans == views[120].range_plans
    assert engine.range_statistics["exception_refreshes"] == 2


def test_expired_range_is_not_extended_when_long_forecast_is_missing():
    class Predictor:
        def predict(self, snapshot, *, full_plan):
            if snapshot.at == AT:
                return {"A": StationForecast(ZERO, Demand(20, 0), ZERO)}
            return {"A": StationForecast(ZERO, ZERO)}

    held = SimulationEngine(
        CITY, [], predictor=Predictor(), shorten_ranges=False
    ).observe()
    assert held.range_status["A"] == RangeStatus.INFEASIBLE
    assert held.range_plans["A"].conflict == 4
    assert not held.ranges
    engine = SimulationEngine(CITY, [], predictor=Predictor())
    for _ in range(3):
        assert "A" in engine.step().plan.decision.observation.ranges
    obs = engine.observe()
    assert obs.range_status["A"] == RangeStatus.MISSING_120M
    assert not obs.ranges and not obs.range_plans and not ForecastMileage().decide(obs)


def test_seoul_emergency_pickup_does_not_cap_returns_or_change_forecast_threshold():
    for n in (0, 19, 20, 21, 29, 30, 40, 49, 50, 51):
        assert emergency_pickup(replace(B, inventory=n), percent=250) == (n >= 50)
    for n in (17, 18):
        assert emergency_pickup(replace(B, capacity=7, inventory=n), percent=250) == (
            n >= 18
        )
    assert not emergency_pickup(replace(B, capacity=0), percent=250)
    assert not emergency_pickup(replace(B, inventory=None), percent=250)
    city = replace(CITY, stations=(A, replace(B, inventory=50)))
    engine = SimulationEngine(
        city,
        [Trip("ride", AT, AT + M, "A", "B")],
        predictor=FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO)),
        return_limit=ReturnLimit.UNLIMITED,
    )
    assert engine.observe().ranges["B"].maximum == 18
    assert engine.step().snapshot.by_station["B"].inventory == 51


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


def test_seoul_compromise_bounded_integer_minimax():
    from ai_backend.rebalancing.engine.inventory import compromise_range

    assert compromise_range(20, 15, 10) == InventoryRange(11, 12, 14)
    for capacity in (1, 2, 20):
        for lo, hi in ((15, 10), (1, -55), (90, 10), (200, -100), (3, 2)):
            band = compromise_range(capacity, lo, hi)
            costs = {x: max(lo - x, x - hi) for x in range(1, capacity + 1)}
            best = min(costs.values())
            assert band.target == min(x for x, v in costs.items() if v == best)
            assert list(range(band.minimum, band.maximum + 1)) == [
                x for x, v in costs.items() if v <= best + 1
            ]


def test_seoul_inventory_cases_keep_missing_and_conflict_separate():
    from ai_backend.rebalancing.engine.inventory import InventoryPlanner
    from ai_backend.rebalancing.evaluation.seoul_sensitivity import CASES

    f = StationForecast(Demand(13, 0), ZERO, Demand(0, 21))
    for name, expected in (
        ("I00", RangeStatus.INFEASIBLE),
        ("I01", RangeStatus.SHORTENED),
        ("I02", RangeStatus.COMPROMISE),
    ):
        planner = InventoryPlanner(2, 2, None, **CASES[name].inventory_options())
        result = planner.observe(
            CITY, {"A": f, "B": StationForecast(ZERO, ZERO)}, full_plan=True
        )
        assert result.range_status["A"] == expected
        assert result.range_plans["A"].conflict == 5
        assert result.range_status["B"] == RangeStatus.MISSING_120M
        assert "B" not in result.ranges
    assert result.ranges["A"] == InventoryRange(11, 12, 14)
    assert result.range_plans["A"].expires_at == AT + 120 * M
    with pytest.raises(ValueError, match="서울"):
        planner.observe(CITY, {}, full_plan=True, region="daejeon")
    with pytest.raises(ValueError, match="단축"):
        InventoryPlanner(2, 2, None, seoul_compromise=True, shorten_ranges=True)


def test_margins_audit_uses_a_common_valid_forecast(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.rebalancing.adapters import seoul, seoul_average
    from ai_backend.rebalancing.evaluation.seoul_sensitivity import inventory_margins

    capacities = SimpleNamespace(dropna=lambda: {"A": 20, "B": 0})
    monkeypatch.setattr(
        seoul,
        "_basis",
        lambda drive, day: ("2024-12", SimpleNamespace(capacity=capacities)),
    )
    forecast = StationForecast(Demand(17, 0), ZERO, ZERO)
    monkeypatch.setattr(
        seoul_average,
        "load_seoul_average",
        lambda drive, day: FixedDemandPredictor(forecast),
    )
    rows = list(inventory_margins(None, [AT.date().replace(month=1, day=20)]))
    assert [r["samples"] for r in rows] == [7] * 5
    assert [r["conflicts"] for r in rows] == [7, 0, 0, 0, 0]
