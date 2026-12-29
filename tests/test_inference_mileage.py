"""운영 E0-A의 관측, 행동표와 정책 단독 장애를 합성 회차로 확인한다."""

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from ai_backend.api.prediction_input import PredictRequest
from ai_backend.inference import releases
from ai_backend.inference.artifacts import HORIZON, Component, Reference
from ai_backend.inference.mileage import MileageInputs, _observations, predict_mileage
from ai_backend.inference.package_e0a import policy_schema
from ai_backend.inference.releases import Bundle, Release
from ai_backend.inference.server import create_server
from ai_backend.inference.stations import parse_table
from ai_backend.rebalancing.engine.citizens import OfferNetwork, ReturnOption
from ai_backend.rebalancing.engine.network import ReturnLimit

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
        "holidays": [str(at.date())],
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
                req, bundle, lambda *_: replace(inputs, remaining=remaining)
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
    keys, rows, centers = _observations(req, inputs, spec)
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
    assert _observations(req, inputs, spec)[1][0, 22:24].tolist() == [-1, -1]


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
            req.model_copy(update={"stations": items}), bundle, lambda *_: inputs
        )

    result = run(stations)
    assert result == run(stations[::-1])
    assert {k: v.original.rental_mileage for k, v in result.offers.items()} == {
        "101": 100,
        "102": 100,
        "103": 0,
    }


def test_server_runs_policy_but_waits_for_truck_target(monkeypatch, caplog):
    req, bundle, inputs = sample()
    bundle.mileage.models.update(actor())
    bundle.mileage.models["actor.2.bias"][4] = 1
    scorer = Mock()
    scorer.predict.return_value = {k: [1.0] for k in HORIZON.targets}
    forecast = replace(
        bundle.forecast,
        scorer=scorer,
        manifest={
            "region": "seoul",
            "feature_columns": ["slot_10min"],
            "algorithm": "lightgbm",
            "category_values": {},
            "categorical": [],
        },
    )

    @asynccontextmanager
    async def open_models(bucket):
        yield {
            "seoul": SimpleNamespace(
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
    caplog.set_level("INFO", logger="ai_backend.inference.server")
    body = json.loads(req.model_dump_json(by_alias=True).replace('"101"', '"svc"'))
    with TestClient(create_server(mileage_provider=lambda *_: inputs)) as client:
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
    assert "E0-A region=seoul version=e01 status=available stations=1" in caplog.text
    (station,) = response.json()["stations"]
    assert station["stationId"] == "svc" and station["predictionAvailable"]
    assert not station["rlAvailable"] and station["mileage"] is None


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
        predict_mileage(inactive, bundle, lambda *_: inputs).status
        == "no_active_stations"
    )
