"""운영 E0-A의 관측, 행동표와 정책 단독 장애를 합성 회차로 확인한다."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from ai_backend.api.full_plan import RoundPolicy, TenantModels, truck_targets
from ai_backend.api.prediction_input import PredictRequest
from ai_backend.api.prediction_output import checked_response
from ai_backend.api.probe import PredictionProbe
from ai_backend.inference import releases
from ai_backend.inference.artifacts import HORIZON, Component, Reference
from ai_backend.inference.features import FeatureInputs
from ai_backend.inference.mileage import MileageInputs, _observations, predict_mileage
from ai_backend.inference.package_e0a import policy_schema
from ai_backend.inference.releases import Bundle, Release
from ai_backend.inference.server import create_server
from ai_backend.inference.stations import parse_table
from ai_backend.inference.truck import TruckInputs
from ai_backend.rebalancing.contracts import Demand, StationForecast
from ai_backend.rebalancing.engine.citizens import OfferNetwork, ReturnOption
from ai_backend.rebalancing.engine.network import ReturnLimit
from ai_backend.rebalancing.fieldops.goals import Direction, TruckGoal
from ai_backend.rebalancing.predictors import (
    FixedDemandPredictor,
    HistoricalAveragePredictor,
)

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)


def sample(region="seoul", kind="full"):
    tenant, key = ("001", "101") if region == "seoul" else ("002", "ST0003")
    body = json.loads(json.dumps(SAMPLES[kind]["request"]).replace('"101"', f'"{key}"'))
    body["tenantId"] = tenant
    req = TypeAdapter(PredictRequest).validate_python(body)
    at = req.base_time
    cutoff = at - timedelta(minutes=2)
    table = parse_table(
        tenant,
        at.date(),
        f"stationId,stationNo,centerId,changedAt\nsvc,{key},C01,2027-01-09T01:00:00+09:00\n".encode(),
    )
    ref = Reference(version="e01", sha256="a" * 64)
    release = Release(
        version="r01",
        approved=True,
        validFrom=at.isoformat(),
        validUntil=(at + timedelta(hours=2)).isoformat(),
        forecast=ref,
        mileage=ref,
    )
    spec = {
        "region": region,
        "holidays": ["2026-01-01"],
        "policy": policy_schema([key], ["C01"]),
    }
    policy = Component(ref, {"spec": spec}, {})
    bundle = Bundle(region, release, Component(ref, {}, {}), policy, table)
    inputs = MileageInputs(
        tenant,
        at,
        table.digest,
        OfferNetwork({}, ReturnLimit.UNLIMITED),
        "2027-01",
        "b1",
        cutoff,
        cutoff,
        500,
        200,
    )
    return req, bundle, inputs


def _calendar(request, bundle):
    at = request.base_time
    return FeatureInputs(
        bundle.region,
        at,
        at - timedelta(minutes=2),
        bundle.stations.digest,
        "calendar1",
        holidays={at.date(): ("모의 공휴일",)},
    )


def actor():
    torch = pytest.importorskip("torch")
    state = {"mean": torch.zeros(26), "scale": torch.ones(26)}
    for key, width, units in (
        ("encoder.0", 26, 128),
        ("actor.0", 256, 128),
        ("actor.2", 128, 5),
    ):
        state[key + ".weight"] = torch.zeros(units, width)
        state[key + ".bias"] = torch.zeros(units)
    return state


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("kind", ["full", "targets"])
def test_five_actions_and_budget(region, kind):
    req, bundle, inputs = sample(region, kind)
    weights = bundle.mileage.models
    weights.update(actor())
    key = req.stations[0].station_id
    for index, expected in enumerate([(0, 0), (100, 0), (200, 0), (0, 100), (0, 200)]):
        weights["actor.2.bias"].zero_()[index] = 1

        def run(remaining):
            return predict_mileage(
                req,
                bundle,
                lambda *_: replace(inputs, remaining=remaining),
                sources=_calendar(req, bundle),
            )

        result = run(200)
        assert result.status == "available" and result.budget_version == "b1"
        offer = result.offers[key]
        assert offer.original == offer.display
        assert (
            offer.original.rental_mileage,
            offer.original.return_mileage,
        ) == expected
        assert offer.original.rental_mileage_enabled == bool(expected[0])
        assert offer.original.return_mileage_enabled == bool(expected[1])
        depleted = run(0)
        assert depleted.status == "exhausted"
        assert depleted.offers[key].original == offer.original
        assert (
            depleted.offers[key].display.rental_mileage
            == depleted.offers[key].display.return_mileage
            == 0
        )
    assert run(199).offers[key].display.return_mileage == 0
    weights["actor.2.bias"][0] = float("nan")
    assert run(200).status == "error"


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_mileage_uses_operating_calendar_across_years(region):
    req, bundle, inputs = sample(region)
    weights = bundle.mileage.models
    weights.update(actor())
    # 공휴일 열만 100P 대여 행동에 연결한다.
    weights["encoder.0.weight"][0, 17] = 1
    weights["actor.0.weight"][0, 0] = 1
    weights["actor.2.weight"][1, 0] = 1
    sources = _calendar(req, bundle)
    day = req.base_time.date()
    key = req.stations[0].station_id

    def run(calendar):
        return predict_mileage(req, bundle, lambda *_: inputs, sources=calendar)

    assert run(sources).offers[key].display.rental_mileage == 100
    assert (
        run(replace(sources, holidays={day: ()})).offers[key].display.rental_mileage
        == 0
    )
    for calendar in (
        None,
        replace(sources, holidays={day.replace(year=2026): ("과거",)}),
        replace(sources, holidays={day: ("",)}),
        replace(sources, available_at=req.base_time),
    ):
        result = run(calendar)
        assert result.status == "missing_calendar" and not result.offers


def test_observation_cutoff_neighbors_and_missing_windows():
    req, bundle, inputs = sample()
    s = req.stations[0]

    def peer(key, **kw):
        return s.model_copy(update={"station_id": key, **kw})

    stations = [
        peer("101", rentals=[None, 9, 14]),
        peer("102", normal_inventory=0),
        peer("103", operating=False),
        peer("104", snapshot_at=req.base_time),
        peer("105"),
        peer("106"),
        peer("107", normal_inventory=80),
        peer("108", snapshot_at=inputs.snapshot_at - timedelta(minutes=10)),
    ]
    options = tuple(
        ReturnOption(str(i), timedelta(seconds=1), distance)
        for i, distance in enumerate([120, 1, 2, 300, 205, 301, 3], start=102)
    )
    inputs = replace(
        inputs, network=OfferNetwork({"101": options}, ReturnLimit.UNLIMITED)
    )
    spec = bundle.mileage.manifest["spec"]
    spec["policy"] = policy_schema(["108", "104", "103", "101", "109"], ["C01"])
    req = req.model_copy(update={"stations": stations[::-1]})
    keys, rows, centers = _observations(req, inputs, spec, is_holiday=True)
    assert keys == ["101"] and centers == [0]
    np.testing.assert_allclose(
        rows[0],
        [
            2,
            20,
            0.1,
            0,
            0,
            0,
            9,
            3,
            14,
            8,
            0,
            1,
            1,
            np.sin(2 * np.pi / 3),
            -0.5,
            5,
            1,
            1,
            3,
            120,
            1 / 15,
            1,
            np.log1p(27),
            np.log1p(9),
            0.4,
            1 - (8 + 1 / 3) / 31,
        ],
    )
    stations[1] = peer("102", returns=[1, None, 8])
    req = req.model_copy(update={"stations": stations})
    assert _observations(req, inputs, spec, is_holiday=True)[1][0, 22:24].tolist() == [
        -1,
        -1,
    ]


def test_center_mean_only_uses_active_stations_and_masked_inputs():
    req, bundle, inputs = sample()
    component = bundle.mileage
    component.manifest["spec"]["policy"] = policy_schema(
        ["103", "102", "101", "104"], ["C01", "C02"]
    )
    weights = component.models
    weights.update(actor())
    # 센터 평균의 첫 값에만 반응한다. 결측 실적은 평균을 빼고도 0으로 남아야 한다.
    weights["mean"][4] = 1
    weights["encoder.0.weight"][0, 4] = 1
    weights["actor.0.weight"][0, 128] = 1
    weights["actor.2.weight"][1, 0] = 1
    weights["actor.2.bias"][0] = 0.22
    s = req.stations[0]
    missing = s.model_copy(update={"rentals": [None, 9, 14]})
    stations = [
        s,
        missing.model_copy(update={"station_id": "102"}),
        missing.model_copy(update={"station_id": "103", "center_id": "C02"}),
        missing.model_copy(update={"station_id": "104", "operating": False}),
    ]

    def run(items):
        return predict_mileage(
            req.model_copy(update={"stations": items}),
            bundle,
            lambda *_: inputs,
            sources=_calendar(req, bundle),
        )

    result = run(stations)
    assert result == run(stations[::-1])
    assert {k: v.original.rental_mileage for k, v in result.offers.items()} == {
        "101": 100,
        "102": 100,
        "103": 0,
    }


def test_invalid_action_score_is_withheld_not_zero(monkeypatch):
    req, bundle, inputs = sample()
    component = bundle.mileage
    weights = actor()
    component.models.update(weights)
    component.manifest["spec"]["policy"] = policy_schema(["101", "102"], ["C01"])
    req.stations.append(req.stations[0].model_copy(update={"station_id": "102"}))
    from torch.nn import functional

    linear = functional.linear

    def corrupt_one_row(x, weight, bias):
        output = linear(x, weight, bias)
        if weight is weights["actor.2.weight"]:
            output[0, 1] = float("nan")
        return output

    monkeypatch.setattr(functional, "linear", corrupt_one_row)
    result = predict_mileage(
        req, bundle, lambda *_: inputs, sources=_calendar(req, bundle)
    )
    assert set(result.offers) == {"102"}
    assert result.offers["102"].display.rental_mileage == 0


def _install_models(monkeypatch, bundle, predict=None):
    bundle.mileage.models.update(actor())
    bundle.mileage.models["actor.2.bias"][4] = 1
    scorer = Mock()
    scorer.predict.side_effect = predict or (
        lambda batch: {k: [1.0] * len(batch) for k in HORIZON.targets}
    )
    forecast = replace(
        bundle.forecast,
        scorer=scorer,
        manifest={
            "region": bundle.region,
            "feature_columns": ["slot_10min"],
            "algorithm": "lightgbm",
            "category_values": {},
            "categorical": [],
        },
    )

    @asynccontextmanager
    async def open_models(bucket):
        yield {
            bundle.region: SimpleNamespace(
                select=lambda at: replace(bundle, forecast=forecast),
                stations=SimpleNamespace(select=lambda at: bundle.stations),
            )
        }

    monkeypatch.setattr(releases, "open_models", open_models)
    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test")
    for tenant in ("001", "002"):
        monkeypatch.setenv(
            f"MODUTA_AI_TOKEN_SHA256_{tenant}", sha256(tenant.encode()).hexdigest()
        )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_missing_calendar_still_serves_forecasts(monkeypatch, region, caplog):
    _, body, inputs = _mixed_request(monkeypatch, region, "full")
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    with TestClient(
        create_server(mileage_provider=lambda *_: inputs, truck_provider=_averages)
    ) as client:
        response = _post(client, body)
    assert _summaries(caplog)[0]["mileageStatus"] == "missing_calendar"
    for station in response["stations"]:
        assert station["predictionAvailable"] and not station["rlAvailable"]
        assert station["mileage"] is None


def test_server_runs_policy_but_waits_for_truck_target(monkeypatch, caplog):
    req, bundle, inputs = sample()
    _install_models(monkeypatch, bundle)
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    body = json.loads(req.model_dump_json(by_alias=True).replace('"101"', '"svc"'))
    with TestClient(
        create_server(feature_provider=_calendar, mileage_provider=lambda *_: inputs)
    ) as client:
        response = client.post(
            "/api/v1/tenants/001/predict",
            json=body,
            headers={
                "X-Tenant-ID": "001",
                "X-Internal-Service": "prediction",
                "X-Internal-Token": "001",
                "X-Request-ID": "test",
            },
        )
    assert response.status_code == 200, response.text
    (row,) = _summaries(caplog)
    assert row["region"] == "seoul" and row["mileageVersion"] == "e01"
    assert row["mileageStatus"] == "available" and row["mileageCount"] == 1
    assert row["truckStatus"] == "missing_average" and row["policyRate"] == 0
    (station,) = response.json()["stations"]
    assert station["stationId"] == "svc" and station["predictionAvailable"]
    assert not station["rlAvailable"] and station["mileage"] is None


def _summaries(caplog):
    return [
        json.loads(row.getMessage())
        for row in caplog.records
        if row.name == "ai_backend.inference.telemetry"
    ]


def _averages(request, bundle):
    at = request.base_time
    slot = 6 * at.hour + at.minute // 10
    average = HistoricalAveragePredictor(
        at.date(),
        [
            (
                s.station_id,
                at.isoweekday(),
                slot + i,
                Demand(3 if i == 0 else 0, 6 if i == 3 else 0),
            )
            for s in request.stations
            for i in range(12)
        ],
    )
    return TruckInputs(
        request.tenant_id,
        at,
        bundle.stations.digest,
        "avg1",
        at.date().replace(day=1) - timedelta(days=1),
        at - timedelta(minutes=2),
        average,
    )


def _mixed_request(monkeypatch, region, kind, predict=None):
    req, bundle, inputs = sample(region, kind)
    tenant, key = req.tenant_id, req.stations[0].station_id
    other = "102" if region == "seoul" else "ST0004"
    # 두 번째 대여소는 예측·배차 가능하지만 E0-A 학습 슬롯에는 없다.
    table = parse_table(
        tenant,
        req.base_time.date(),
        (
            "stationId,stationNo,centerId,changedAt\n"
            f"svc,{key},field,2027-01-09T01:00:00+09:00\n"
            f"svc2,{other},field,2027-01-09T01:00:00+09:00\n"
        ).encode(),
    )
    bundle = replace(
        bundle,
        stations=table,
        release=bundle.release.model_copy(
            update={
                "center_map": {"field": "C01"},
                "valid_until": req.base_time + timedelta(hours=4),
            }
        ),
    )
    inputs = replace(inputs, station_sha256=table.digest)
    _install_models(monkeypatch, bundle, predict)
    body = json.loads(
        req.model_dump_json(by_alias=True)
        .replace(f'"{key}"', '"svc"')
        .replace('"C01"', '"field"')
    )
    body["stations"][0]["normalInventory"] = 2
    center = body["centers"][0]
    if kind == "targets":
        center["currentPlan"]["planId"] = "rule-" + "a" * 32
    for group in [body, center] + (
        [center["currentPlan"]] if kind == "targets" else []
    ):
        group["stations"].insert(0, {**group["stations"][0], "stationId": "svc2"})

    return req, body, inputs


def _post(client, body, status=200):
    tenant = body["tenantId"]
    response = client.post(
        f"/api/v1/tenants/{tenant}/predict",
        json=body,
        headers={
            "X-Tenant-ID": tenant,
            "X-Internal-Service": "prediction",
            "X-Internal-Token": tenant,
            "X-Request-ID": "test",
        },
    )
    assert response.status_code == status, response.text
    return response.json()


def test_coverage_includes_unmapped_stations_and_distinguishes_empty_input(
    monkeypatch, caplog
):
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    _, body, inputs = _mixed_request(monkeypatch, "seoul", "full")
    body["stations"].append({**body["stations"][0], "stationId": "unmapped-id"})
    with TestClient(
        create_server(
            feature_provider=_calendar,
            mileage_provider=lambda *_: inputs,
            truck_provider=_averages,
        )
    ) as client:
        _post(client, body)
        _post(client, {**body, "stations": []})
    partial, empty = _summaries(caplog)
    assert partial["stationCount"] == 3 and partial["unmappedCount"] == 1
    assert partial["predictionRate"] == 2 / 3 and partial["policyRate"] == 1 / 3
    assert "unmapped-id" not in caplog.text
    assert empty["stationCount"] == 0
    assert empty["predictionRate"] is None and empty["policyRate"] is None


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("kind", ["full", "targets"])
def test_combined_response_matches_service_ids_and_horizons(monkeypatch, region, kind):
    req, body, inputs = _mixed_request(monkeypatch, region, kind)
    center = body["centers"][0]

    with TestClient(
        create_server(
            feature_provider=_calendar,
            mileage_provider=lambda *_: inputs,
            truck_provider=_averages,
        )
    ) as client:
        result = _post(client, body)
        assert result == _post(client, body)
        assert result["forecastVersion"] == "e01" and result["policyVersion"] == "r01"
        assert (
            result["policyUntil"] == (req.base_time + timedelta(minutes=10)).isoformat()
        )
        assert len(result["policyId"]) <= 40
        unsupported, supported = result["stations"]
        assert unsupported["predictionAvailable"] and not unsupported["rlAvailable"]
        assert unsupported["mileage"] is None
        assert supported["stationId"] == "svc" and supported["rlAvailable"]
        assert supported["mileage"]["returnMileage"] == 200
        assert set(supported["predictions"]) == (
            {"30", "60", "120"} if kind == "full" else {"30", "60"}
        )
        (plan,) = result["centers"]
        assert plan["centerId"] == "field"
        task = {
            "stationId": "svc",
            "truckAction": "DELIVERY",
            "truckTargetInventory": 10,
        }
        if kind == "full":
            band = {"minInventory": 5, "targetInventory": 10, "maxInventory": 15}
            assert plan["stations"] == [
                {**task, **band, "recommendedQty": 8},
                {"stationId": "svc2", **band},
            ]
            assert plan["validUntil"] == "2027-01-09T10:00:00+09:00"
        else:
            assert plan["planId"] == center["currentPlan"]["planId"]
            assert plan["stations"] == [task]
            assert "validUntil" not in plan
        body["stations"].reverse()
        center["stations"].reverse()
        reordered = _post(client, body)
        assert reordered["policyId"] == result["policyId"]
        assert reordered["centers"] == result["centers"]

        inputs = replace(inputs, remaining=0)
        center["activeTruckCount"] = 0
        zero = _post(client, body)
        assert zero["policyId"] != result["policyId"]
        assert zero["stations"][0]["rlAvailable"]
        assert zero["stations"][0]["mileage"]["returnMileage"] == 0
        none = zero["centers"][0]["stations"][0]
        assert none["truckAction"] == "NONE" and none["truckTargetInventory"] is None
        inputs = None
        missing = _post(client, body)
        assert missing["policyVersion"] is None
        assert all(
            not s["rlAvailable"] and s["predictionAvailable"]
            for s in missing["stations"]
        )
        if kind == "full":
            assert all(
                "truckAction" not in s for s in missing["centers"][0]["stations"]
            )
        else:
            assert missing["centers"] == []


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("kind", ["full", "targets"])
def test_broken_forecast_only_removes_affected_station_and_policy(
    monkeypatch, region, kind, caplog
):
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    # 예측 배치의 공개 번호 순서와 서비스 요청의 지점 순서는 서로 반대다.
    values = [1.0, float("nan")]

    def predict(batch):
        return {
            key: values if i == 1 else [1.0] * len(batch)
            for i, key in enumerate(HORIZON.targets)
        }

    _, body, inputs = _mixed_request(monkeypatch, region, kind, predict)
    with TestClient(
        create_server(
            feature_provider=_calendar,
            mileage_provider=lambda *_: inputs,
            truck_provider=_averages,
        )
    ) as client:
        partial = _post(client, body)
        failed, ready = partial["stations"]
        assert failed["stationId"] == "svc2" and not failed["predictionAvailable"]
        assert (
            failed["predictions"] is failed["mileage"] is None
            and not failed["rlAvailable"]
        )
        assert ready["stationId"] == "svc" and ready["rlAvailable"]
        assert [s["stationId"] for s in partial["centers"][0]["stations"]] == ["svc"]
        values = [float("inf"), 2.0]
        remaining = _post(client, body)
        assert remaining["stations"][0]["predictionAvailable"]
        assert not remaining["stations"][1]["predictionAvailable"]
        assert remaining["policyVersion"] is None
        assert all(not row["rlAvailable"] for row in remaining["stations"])
        values = [float("inf"), float("nan")]
        failure = _post(client, body, status=503)
        assert failure["retryable"] and failure["requestId"] == body["requestId"]
    first, second, failed = _summaries(caplog)
    assert first["region"] == region and first["nonFiniteCount"] == 1
    assert first["predictionRate"] == first["policyRate"] == 0.5
    assert first["mileageStatus"] == first["truckStatus"] == "available"
    assert second["predictionRate"] == 0.5 and second["policyRate"] == 0
    assert failed["stage"] == "forecast" and failed["nonFiniteCount"] == 2
    assert failed["httpStatus"] == 503 and "predictionRate" not in failed


@pytest.mark.parametrize("failure", ["lost", "503", "500", "invalid"])
def test_authenticated_probe_retries_without_duplicate_policy(
    monkeypatch, caplog, failure
):
    req, body, inputs = _mixed_request(monkeypatch, "seoul", "full")
    request = TypeAdapter(PredictRequest).validate_python(body)
    probe = PredictionProbe(req.tenant_id)
    calls = []
    responses = []

    def provide(request, bundle):
        if len(calls) == 1:
            if failure == "503":
                raise OSError("private input details")
            if failure == "500":
                raise RuntimeError("private input details")
        return _calendar(request, bundle)

    app = create_server(
        feature_provider=provide,
        mileage_provider=lambda *_: inputs,
        truck_provider=_averages,
    )

    async def send():
        transport = httpx.ASGITransport(app=app)

        async def forward(r):
            calls.append((r.content, r.headers["X-Request-ID"]))
            response = await transport.handle_async_request(r)
            await response.aread()
            responses.append(response.json())
            if len(calls) == 1:
                if failure == "lost":
                    raise httpx.ReadTimeout("lost")
                if failure == "invalid":
                    return httpx.Response(200, json={**responses[0], "stations": []})
            return response

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.MockTransport(forward),
                base_url="http://test",
                headers={
                    "X-Tenant-ID": "001",
                    "X-Internal-Service": "prediction",
                    "X-Internal-Token": "001",
                },
            ) as client,
        ):
            return await probe.submit(client, request, lambda: inputs.snapshot_at)

    attempts = asyncio.run(send())
    assert "private input details" not in caplog.text
    assert not probe.published
    if failure == "invalid":
        assert [a.status for a in attempts] == ["invalid_response"]
        assert not probe.publish_due(req.base_time)
        return
    assert [a.status for a in attempts] == [
        "ReadTimeout" if failure == "lost" else failure,
        "200",
    ]
    assert len(calls) == 2 and calls[0] == calls[1]
    if failure == "lost":
        assert responses[0] == responses[1]
    else:
        assert (
            responses[0]["retryable"]
            and responses[0]["requestId"] == request.request_id
        )
    assert probe.publish_due(req.base_time)
    assert probe.latest.response.policy_version == "r01"
    assert not probe.publish_due(req.base_time)
    assert probe.published == {request.request_id}


def _current_plan(plan):
    fields = ("stationId", "minInventory", "targetInventory", "maxInventory")
    return {
        **{k: plan[k] for k in ("planId", "validFrom", "validUntil")},
        "stations": [{k: s[k] for k in fields} for s in plan["stations"]],
    }


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("has_average", [False, True])
def test_only_rule_plan_can_enable_targets_after_full_plan(
    monkeypatch, region, has_average, caplog
):
    req, body, inputs = _mixed_request(monkeypatch, region, "full")
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")

    def server(provider):
        return create_server(
            feature_provider=_calendar,
            mileage_provider=lambda *_: inputs,
            truck_provider=provider,
        )

    with TestClient(server(_averages if has_average else None)) as client:
        full = _post(client, body)
    assert full["stations"][1]["rlAvailable"] is has_average
    plan = full["centers"][0]
    assert len(plan["planId"]) <= 40
    center = body["centers"][0]
    center["currentPlan"] = _current_plan(plan)
    at = req.base_time + timedelta(minutes=10)
    cutoff = at - timedelta(minutes=2)
    inputs = replace(inputs, base_time=at, snapshot_at=cutoff, received_at=cutoff)
    body.update(
        planType="TRUCK_TARGETS",
        requestId="0810",
        baseTime=at.isoformat(),
        policySeq=body["policySeq"] + 1,
    )
    for row in [center, *body["stations"]]:
        row["snapshotAt"] = cutoff.isoformat()

    # 다른 Pod에서 갱신해도 최초 기준의 출처를 유지하며 당일 평균을 다시 읽지 않는다.
    for provider in (None, _averages):
        with TestClient(server(provider)) as client:
            updated = _post(client, body)
        assert _summaries(caplog)[-1]["mileageStatus"] == "available"
        station = updated["stations"][1]
        assert station["predictionAvailable"] and station["rlAvailable"] is has_average
        if has_average:
            assert updated["centers"][0]["planId"] == plan["planId"]
            assert updated["centers"][0]["stations"][0]["truckAction"] == "DELIVERY"
            assert station["mileage"]["returnMileage"] == 200
        else:
            assert updated["centers"] == [] and station["mileage"] is None


def test_recovery_and_last_round_keep_the_same_plan_until_expiry(monkeypatch):
    req, body, inputs = _mixed_request(monkeypatch, "daejeon", "full")
    center = body["centers"][0]

    def set_round(at):
        nonlocal inputs
        cutoff = at - timedelta(minutes=2)
        inputs = replace(inputs, base_time=at, snapshot_at=cutoff, received_at=cutoff)
        body.update(
            baseTime=at.isoformat(),
            requestId=at.strftime("%H%M"),
            policySeq=at.hour * 6 + at.minute // 10,
        )
        for row in [center, *body["stations"]]:
            row["snapshotAt"] = cutoff.isoformat()

    with TestClient(
        create_server(
            feature_provider=_calendar,
            mileage_provider=lambda *_: inputs,
            truck_provider=_averages,
        )
    ) as client:
        set_round(req.base_time.replace(minute=30))
        recovery = _post(client, body)
        plan = recovery["centers"][0]
        assert plan["validUntil"] == "2027-01-09T10:00:00+09:00"
        body["planType"] = "TRUCK_TARGETS"
        center["currentPlan"] = _current_plan(plan)
        set_round(req.base_time.replace(hour=9, minute=50))
        last = _post(client, body)
        assert last["policyId"] != recovery["policyId"]
        assert last["centers"][0]["planId"] == plan["planId"]
        assert last["policyUntil"] == plan["validUntil"]
        set_round(req.base_time.replace(hour=10))
        _post(client, body, status=422)
        body["planType"] = "FULL_PLAN"
        del center["currentPlan"]
        new = _post(client, body)["centers"][0]
        assert new["planId"] != plan["planId"]
        assert new["validUntil"] == "2027-01-09T12:00:00+09:00"


def test_no_policy_without_forecast_or_current_goal():
    req, bundle, inputs = sample(kind="targets")
    bundle.mileage.models.update(actor())
    offer = (
        predict_mileage(req, bundle, lambda *_: inputs, sources=_calendar(req, bundle))
        .offers["101"]
        .display
    )
    at = req.base_time
    goal = TruckGoal(at, at.replace(minute=0), Direction.DELIVERY, 10)
    demand = Demand(1, 1)

    def response(task, forecasts):
        models = TenantModels("seoul", FixedDemandPredictor(by_station=forecasts), "c1")
        policy = RoundPolicy("r1", {"101": (offer, task)})
        return checked_response(req, truck_targets(req, models, policy=policy))

    results = {"101": StationForecast(demand, demand, None)}
    assert response(goal, results).stations[0].rl_available
    for invalid in (
        replace(goal, at=at - timedelta(minutes=10)),
        replace(goal, at=at + timedelta(minutes=10)),
        replace(goal, period=at.replace(hour=6, minute=0)),
    ):
        withheld = response(invalid, results)
        assert withheld.policy_version is None and not withheld.centers
        assert (
            withheld.stations[0].prediction_available
            and not withheld.stations[0].rl_available
        )
    missing = response(goal, {})
    assert missing.forecast_version is missing.policy_version is None
    assert not missing.centers and missing.stations[0].mileage is None


def test_missing_or_invalid_context_never_fabricates_zero():
    req, bundle, inputs = sample()
    assert predict_mileage(req, bundle, None).status == "missing_inputs"
    for changes in (
        {"tenant_id": "002"},
        {"base_time": inputs.snapshot_at},
        {"station_sha256": "other"},
    ):
        assert (
            predict_mileage(
                req, bundle, lambda *_, changes=changes: replace(inputs, **changes)
            ).status
            == "input_mismatch"
        )
    for changes in (
        {"limit": 0},
        {"remaining": 501},
        {"remaining": -1},
        {"month": "2026-12"},
        {"snapshot_at": inputs.snapshot_at - timedelta(minutes=10)},
        {"received_at": req.base_time},
        {"version": ""},
    ):
        result = predict_mileage(
            req, bundle, lambda *_, changes=changes: replace(inputs, **changes)
        )
        assert result.status == "invalid_budget" and not result.offers
    inactive = req.model_copy(update={"stations": []})
    assert (
        predict_mileage(
            inactive, bundle, lambda *_: inputs, sources=_calendar(req, bundle)
        ).status
        == "no_active_stations"
    )
