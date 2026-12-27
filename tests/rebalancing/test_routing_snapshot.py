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


def test_live_and_replayed_quality_and_budget():
    from ai_backend.rebalancing.evaluation.routing_metrics import (
        distribution,
        measure,
        replay,
        summarize,
    )

    engine, fleet, _ = setup(normal=3)
    captured = []
    live = []
    fleet.capture = captured.append
    fleet.measure = lambda *args: live.append(measure(*args))
    engine.step()
    row = replay(captured[0], fleet.settings)
    assert row["normal_unassigned"] == live[0]["normal_unassigned"] == 5
    assert row["visits"] == live[0]["visits"]
    assert 0 <= row["search_ms"] <= row["elapsed_ms"]
    assert row["capacity_violations"] == row["protection_violations"] == 0
    assert summarize([row, dict(row, status="timeout")])["timeout_rate"] == 0.5
    assert summarize([])["failure_rate"] is None
    assert distribution(range(1, 21))["p95"] == 19
