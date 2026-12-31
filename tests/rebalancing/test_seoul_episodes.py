"""서울 독립일 학습·연속 검증의 경계 검산."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.engine.settlement import check_seoul_settlement
from ai_backend.rebalancing.evaluation.seoul_horizon import check_inputs

START = datetime(2025, 1, 12, tzinfo=KST)
END = START + timedelta(days=1)


def snapshot():
    return NetworkSnapshot(START, (StationState("a", None, 10, 4, True),))


def test_request_boundaries():
    trip = Trip(
        "ride", END - timedelta(minutes=40), END + timedelta(minutes=100), "a", "a"
    )
    data = SimpleNamespace(initial=snapshot(), trips=(trip,), carry_in=(), external=())
    check_inputs(START.date(), data)
    data.trips = (replace(trip, start=END),)
    with pytest.raises(ValueError, match="원 요청"):
        check_inputs(START.date(), data)
    data.trips = (trip, trip)
    with pytest.raises(ValueError, match="중복"):
        check_inputs(START.date(), data)


def test_half_open_settlement_and_double_count():
    trips = [
        Trip(str(m), END - timedelta(minutes=40), END + timedelta(minutes=m), "a", "a")
        for m in (100, 120)
    ]
    engine = SimulationEngine(snapshot(), trips)
    for _ in range(144):
        engine.step({})
    result = engine.settle_day()
    check_seoul_settlement(result)
    assert engine.settle_day() is result
    assert [t.trip_id for t in result.final.riding] == ["120"]
    assert len(result.events) == 1
    p = SimpleNamespace(trip_id="100", kind=result.events[0].kind)
    with pytest.raises(ValueError, match="중복 반납"):
        check_seoul_settlement(replace(result, events=result.events * 2))
    with pytest.raises(ValueError, match="중복 지급"):
        check_seoul_settlement(replace(result, payments=(p, p)))


def test_midnight_mass_accounting():
    from ai_backend.rebalancing.engine.balance import BikeBalance
    from ai_backend.rebalancing.evaluation.seoul_boundary import movement

    start = BikeBalance(10, 1, 2, 3, 1, 0, 0)
    end = BikeBalance(11, 1, 2, 3, 1, 2, 1)
    assert movement(start, end)["net_flow"] == 1
    new = replace(start, stations=14)
    assert movement(end, new, reset=True)["reset_delta"] == 3
    assert movement(end, new, rollover=True, registered=4, retired=1)["error"] == 0
    with pytest.raises(ValueError, match="수량"):
        movement(end, new, rollover=True)
