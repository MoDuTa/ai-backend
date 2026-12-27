from dataclasses import replace
from datetime import timedelta

import pytest
from test_vehicle_routing import AT, setup

from ai_backend.rebalancing.fieldops.routing_settings import routing_settings
from ai_backend.rebalancing.fieldops.snapshot import DispatchInput, compare_snapshot


def test_identical_pre_solver_snapshot_and_comparison():
    engine, fleet, truck = setup(service_seconds=45)
    truck.skipped_until["other"] = AT + timedelta(minutes=30)
    captured = []
    fleet.capture = captured.append
    engine.step()
    case = DispatchInput.loads(captured[0])
    assert case.dumps() == captured[0]
    assert case.trucks[0].normal == 8 and truck.normal == 0
    assert case.strategy(routing_settings("R03")).service_seconds == 45
    strategies = {
        key: replace(routing_settings(key), solution_limit=1, full_ms=100)
        for key in ("R01", "R02")
    }
    results = compare_snapshot(captured[0], strategies)
    for routes, status in results.values():
        assert status == "ok"
        assert sum(v.delivery for v in routes["T"]) == 8
    assert case.dumps() == captured[0]
    with pytest.raises(ValueError):
        DispatchInput.loads("{}")


def test_identical_previous_fallback():
    engine, fleet, _ = setup(service_seconds=500)
    captured = []
    fleet.capture = captured.append
    engine.step()
    engine.step()
    case = DispatchInput.loads(captured[-1])

    def fail(*args):
        raise TimeoutError

    routes, status = case.plan(case.settings, fail)
    assert status == "timeout" and routes == case.previous and routes["T"]
