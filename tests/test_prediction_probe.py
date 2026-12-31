"""Prediction 재시도와 FieldOps v2.4 대조. 네트워크와 실제 지급은 사용하지 않는다."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import TypeAdapter

from ai_backend.api.benchmark import summarize
from ai_backend.api.full_plan import JointPolicy, PredictionService, TenantModels
from ai_backend.api.main import create_app
from ai_backend.api.prediction_input import PredictRequest
from ai_backend.api.probe import PERIOD, PredictionProbe
from ai_backend.rebalancing.contracts import (
    Demand,
    Mileage,
    StationAction,
    StationForecast,
    TruckIntervention,
)
from ai_backend.rebalancing.fieldops import Visit, plan_work
from ai_backend.rebalancing.predictors import FixedDemandPredictor

PAIRS = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
REQUEST = TypeAdapter(PredictRequest)


def run(probe, name, handler, *, data=None, now=None):
    request = REQUEST.validate_python(data or PAIRS[name]["request"])

    async def send():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            return await probe.submit(
                client, request, now or (lambda: request.base_time)
            )

    return asyncio.run(send())


def success(name):
    return lambda _: httpx.Response(200, json=PAIRS[name]["response"])


@pytest.mark.parametrize("failure", [500, 503, "timeout", "connection"])
def test_transient_retry_same_bytes_publish_once(failure):
    probe = PredictionProbe("001")
    bodies = []
    traces = []

    def post(r):
        bodies.append(r.content)
        traces.append(r.headers["X-Request-ID"])
        assert r.extensions["timeout"]["read"] == 30
        if len(bodies) == 1:
            if failure == "timeout":
                raise httpx.ReadTimeout("30s")
            if failure == "connection":
                raise httpx.ConnectError("down")
            return httpx.Response(failure)
        return success("full")(r)

    assert len(run(probe, "full", post)) == 2
    assert run(probe, "full", post) == []
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert traces[0] and traces[0] == traces[1]
    assert probe.published == {PAIRS["full"]["request"]["requestId"]}


@pytest.mark.parametrize(
    "status,count",
    [
        (400, 1),
        (401, 1),
        (403, 1),
        (422, 1),
        (429, 1),
        (500, 2),
        (502, 1),
        (503, 2),
        (200, 1),
    ],
)
def test_failure_no_publish_and_recovery(status, count):
    probe = PredictionProbe("001")
    assert len(run(probe, "full", lambda _: httpx.Response(status, json={}))) == count
    assert not probe.plans and not probe.published
    assert run(probe, "targets", success("targets")) == []
    run(probe, "recovery", success("recovery"))
    assert probe.latest.response.plan_type == "FULL_PLAN"
    assert probe.latest.response.policy_until.strftime("%H:%M") == "08:20"
    assert probe.plans["C01"].valid_until.strftime("%H:%M") == "10:00"


def test_early_response_waits_until_boundary_and_never_extends_expiry():
    probe = PredictionProbe("001")
    at = REQUEST.validate_python(PAIRS["full"]["request"]).base_time
    early = at - timedelta(minutes=2)
    assert not run(
        probe, "full", success("full"), now=lambda: early - timedelta(seconds=1)
    )
    assert len(run(probe, "full", success("full"), now=lambda: early)) == 1
    assert not probe.latest and not probe.plans and not probe.published
    assert not probe.publish_due(at - timedelta(microseconds=1))
    assert probe.publish_due(at + timedelta(seconds=1))
    assert (
        probe.latest.applied_at == at
        and probe.latest.response.policy_until == at + PERIOD
    )
    assert not probe.publish_due(at + timedelta(seconds=2))
    assert len(probe.published) == 1

    probe = PredictionProbe("001")
    run(probe, "full", success("full"), now=lambda: early)
    assert not probe.publish_due(at + PERIOD)
    assert not probe.plans and not probe.published


def test_pending_targets_recheck_plan_before_publish():
    probe = PredictionProbe("001")
    run(probe, "full", success("full"))
    original = probe.latest
    at = original.response.policy_until
    run(probe, "targets", success("targets"), now=lambda: at - timedelta(minutes=2))
    probe.plans["C01"].plan_id = "replacement"
    assert not probe.publish_due(at)
    assert probe.latest == original and len(probe.published) == 1


def test_late_result_and_no_retry_after_expiry():
    probe = PredictionProbe("001")
    at = REQUEST.validate_python(PAIRS["full"]["request"]).base_time
    late = at + timedelta(seconds=4)
    run(probe, "full", success("full"), now=lambda: late)
    assert (
        probe.latest.applied_at == late
        and probe.latest.response.policy_until == at + PERIOD
    )
    probe = PredictionProbe("001")
    current = at

    def expired(_):
        nonlocal current
        current = at + PERIOD
        return httpx.Response(503)

    assert len(run(probe, "full", expired, now=lambda: current)) == 1
    assert not probe.latest


def test_old_response_arriving_after_newer_round_cannot_overwrite():
    probe = PredictionProbe("001")
    first, second = [
        REQUEST.validate_python(PAIRS[k]["request"]) for k in ("full", "recovery")
    ]

    async def check():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def post(r):
            if json.loads(r.content)["requestId"] == first.request_id:
                entered.set()
                await release.wait()
                return success("full")(r)
            return success("recovery")(r)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(post), base_url="http://test"
        ) as client:
            task = asyncio.create_task(
                probe.submit(client, first, lambda: first.base_time)
            )
            await entered.wait()
            await probe.submit(client, second, lambda: second.base_time)
            release.set()
            await task

    asyncio.run(check())
    assert probe.published == {second.request_id}
    assert run(probe, "full", success("full")) == []


def test_policy_expiration_during_request():
    probe = PredictionProbe("001")
    current = REQUEST.validate_python(PAIRS["full"]["request"]).base_time

    def post(r):
        nonlocal current
        current += PERIOD
        return success("full")(r)

    run(probe, "full", post, now=lambda: current)
    assert not probe.published


def test_delivery_update_protection_expiry_and_fallback():
    probe = PredictionProbe("001")
    run(probe, "full", success("full"))
    first = REQUEST.validate_python(PAIRS["full"]["request"])
    snapshot = first.snapshot()

    def work(city, visits=(), checked=None):
        decision, goals = probe.fieldops(city, checked_at=checked)
        return plan_work(decision, visits, goals=goals, checked_at=checked).by_center[
            "C01"
        ][0]

    # T01. 수신 후 10분 경계 전에는 기존 3대 임계치를 적용하지 않는다.
    assert (
        work(snapshot, checked=first.base_time + timedelta(seconds=20)).add_delivery
        == 4
    )
    changed = deepcopy(PAIRS["targets"]["request"])
    changed["centers"][0]["currentPlan"]["planId"] = "old"
    assert not run(probe, "targets", success("targets"), data=changed)
    assert len(run(probe, "targets", lambda _: httpx.Response(503))) == 2
    assert len(probe.published) == 1
    later = replace(snapshot, at=snapshot.at + PERIOD)
    assert work(later).add_delivery == 8
    inside = replace(later, stations=(replace(later.stations[0], inventory=3),))
    assert work(inside).add_delivery == 0
    assert (
        work(replace(snapshot, at=snapshot.at + 12 * PERIOD)).need.source
        == "missing_range"
    )

    # 후속 회차에서 유효한 기준을 재사용한다. T06은 미착수분만 4 → 3대로 조정한다.
    pair = deepcopy(PAIRS["targets"])
    for value in pair.values():
        value.update(
            requestId="later", policySeq=44, baseTime="2027-01-09T08:20:00+09:00"
        )
    pair["request"]["centers"][0]["snapshotAt"] = pair["request"]["baseTime"]
    pair["response"]["policyUntil"] = "2027-01-09T08:30:00+09:00"
    run(
        probe,
        "targets",
        lambda _: httpx.Response(200, json=pair["response"]),
        data=pair["request"],
    )
    assert probe.latest.response.request_id == "later"
    site = REQUEST.validate_python(pair["request"]).snapshot()
    visit = Visit("job", "C01", "101", delivery=4)
    assert work(site, [visit]).retained[0].delivery == 3
    assert work(site, [replace(visit, started=True)]).retained[0].delivery == 4


@pytest.mark.parametrize("age,available", [(599, True), (600, False), (601, False)])
def test_stale_center_keeps_forecast_and_withholds_both_actions(age, available):
    data = deepcopy(PAIRS["full"]["request"])
    base = REQUEST.validate_python(data).base_time
    data["centers"][0]["snapshotAt"] = (base - timedelta(seconds=age)).isoformat()

    class Joint:
        def decide(self, obs):
            assert available
            return {"101": StationAction(Mileage.NONE, TruckIntervention.NONE)}

    config = TenantModels(
        "seoul",
        FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3)),
        "v",
        JointPolicy(Joint(), "F", {"101": "C01"}),
    )
    app = create_app(PredictionService({"001": config}))

    async def check():
        probe = PredictionProbe("001")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            await probe.submit(client, REQUEST.validate_python(data), lambda: base)
        response = probe.latest.response
        assert response.stations[0].prediction_available
        assert response.stations[0].rl_available is available
        assert (response.stations[0].mileage is not None) is available
        assert hasattr(response.centers[0].stations[0], "truck_action") is available

    asyncio.run(check())


def test_summary_keeps_failure_denominator_and_slowest_center():
    row = {
        "plan": "FULL_PLAN",
        "published": True,
        "attempts": [{"seconds": 0.4, "response_bytes": 90}],
        "total_seconds": 2,
        "predictions": 1,
        "centers": [
            {"status": "ok", "seconds": 0.1, "over_budget": False},
            {"status": "ok", "seconds": 0.2, "over_budget": True},
        ],
    }
    report = summarize([row, {**row, "published": False, "total_seconds": 610}])[
        "FULL_PLAN"
    ]
    assert report["publish_rate"] == 0.5
    assert report["total_seconds"]["p95"] == 610
    assert report["slowest_center"]["seconds"] == 0.2
    assert report["routing_over_budget"] == 2
    assert not report["within_limits"]
    assert not summarize([{**row, "predictions": 0}])["FULL_PLAN"]["within_limits"]
    assert summarize([row])["FULL_PLAN"]["within_limits"]
