"""손으로 확인할 수 있는 배차와 60분 공통 표본."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.engine import Outcome, SimulationEngine, Trip
from ai_backend.rebalancing.evaluation.day import run_day, score_hourly
from ai_backend.rebalancing.evaluation.dispatch import (
    MockDispatcher,
    mock_network,
    schedule_visits,
)
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
A = StationState("1", None, 10, 10, True)
B = StationState("2", None, 10, 0, True)
CITY = NetworkSnapshot(AT, (A, B))
LOCATIONS = {"1": (37.5, 127.2), "2": (37.5, 127.1)}
BOUNDS = InventoryRange(1, 5, 9)


def _engine(initial=CITY, bounds=BOUNDS, trips=()):
    mock = mock_network(initial, LOCATIONS, 1)
    return SimulationEngine(
        mock,
        trips,
        dispatcher=MockDispatcher(mock, emergency_percent=100),
        operating_ranges=lambda _: {"1": bounds, "2": bounds},
    )


@pytest.mark.parametrize(("stock", "expected"), [(8, 0), (9, 1)])
def test_at_least_three_beyond_range(stock, expected):
    initial = NetworkSnapshot(AT, (replace(A, inventory=stock), B))
    engine = _engine(initial, InventoryRange(4, 5, 6))
    assert schedule_visits(engine) == expected
    result = engine.step()
    assert result.snapshot.by_station["1"].inventory == (5 if expected else stock)


def test_mock_seoul_rack_full_is_not_an_emergency():
    mock = mock_network(CITY, LOCATIONS, 1)
    engine = SimulationEngine(
        mock,
        [],
        dispatcher=MockDispatcher(mock),
        operating_ranges=lambda _: {"1": BOUNDS, "2": BOUNDS},
    )
    assert schedule_visits(engine) == 0


def test_full_and_empty_override_threshold_only_change_on_completion():
    engine = _engine()
    for index, (key, before, after, load) in enumerate(
        [("1", 10, 5, 5), ("2", 0, 5, 0)]
    ):
        assert schedule_visits(engine) == 1
        assert engine.snapshot.by_station[key].inventory == before
        (event,) = engine.step().events
        assert event.at == AT + timedelta(minutes=10 * index + 5)
        assert (event.station_no, event.before, event.after) == (key, before, after)
        assert engine.balance.trucks == load
        assert engine.balance.total == 10
    assert schedule_visits(engine) == 0


def test_stock_can_change_before_truck_arrives():
    trips = [
        Trip(str(i), AT + timedelta(minutes=1), AT + timedelta(minutes=9), "1", "2")
        for i in range(6)
    ]
    engine = _engine(trips=trips)
    assert schedule_visits(engine) == 1
    event = engine.step().events[6]
    assert event.outcome is Outcome.INSUFFICIENT_STOCK
    assert event.before == event.after == 4
    assert engine.balance.trucks == 0


def test_each_mock_center_has_its_own_truck_and_missing_ranges_block_visits():
    mock = mock_network(
        NetworkSnapshot(AT, (A, replace(B, inventory=10))), LOCATIONS, 2
    )
    assert mock.by_station["2"].center_id == "mock-1"
    dispatcher = MockDispatcher(mock, emergency_percent=100)
    assert schedule_visits(SimulationEngine(mock, [], dispatcher=dispatcher)) == 0
    engine = SimulationEngine(
        mock,
        [],
        dispatcher=dispatcher,
        operating_ranges=lambda _: {"1": BOUNDS, "2": BOUNDS},
    )
    assert schedule_visits(engine) == 2
    assert engine.step().balance.trucks == 10
    with pytest.raises(ValueError):
        mock_network(mock, LOCATIONS, 2)


def test_both_modes_finish_at_midnight_and_conserve_bikes():
    plain = run_day(SimulationEngine(CITY, []), mock=False)
    mock = run_day(_engine(), mock=True)
    for report in (plain, mock):
        assert report["steps"] == 144 and report["coverage"]["full_plans"] == 12
        assert report["balance_error"] == 0 and report["final"]["total"] == 10
        assert report["first_rental"]["failure_rate"] is None
        assert report["steps_per_second"] > 0
    assert plain["dispatch"]["planned"] == 0
    assert mock["dispatch"] == {
        "planned": 2,
        "outcomes": {"applied": 2},
        "picked_up": 5,
        "delivered": 5,
    }
    with pytest.raises(ValueError, match="자정"):
        run_day(
            SimulationEngine(replace(CITY, at=AT + timedelta(hours=1)), []), mock=False
        )


def test_hourly_score_restarts_from_measurement_and_uses_common_samples():
    forecaster = FixedDemandPredictor(
        by_station={"1": StationForecast(Demand(0, 3), Demand(1, 0))}
    )
    hourly = {
        AT: {"1": 2, "2": 0},
        AT + timedelta(hours=1): {"1": 5, "2": 2},
        AT + timedelta(hours=2): {"1": 6},
    }
    score = score_hourly(CITY, forecaster, hourly)
    assert score["common_samples"] == 2 and score["observed_pairs"] == 3
    assert score["station_coverage"] == 0.5 and score["slot_coverage"] == 2 / 48
    assert score["metrics"]["historical_average"] == {"mae": 1, "rmse": 1}
    assert score["metrics"]["persistence"] == {"mae": 2, "rmse": pytest.approx(5**0.5)}
    missing = score_hourly(CITY, forecaster, {AT: hourly[AT]})
    assert (
        missing["common_samples"] == 0
        and missing["metrics"]["persistence"]["mae"] is None
    )
