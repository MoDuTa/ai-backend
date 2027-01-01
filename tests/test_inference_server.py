"""운영 진입점은 v1 계약을 공유하고 지역별 실행 자원만 따로 관리한다."""

import json
import subprocess
import sys
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_backend.api.main import create_app
from ai_backend.inference.server import create_server

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
URL = "/api/v1/tenants/{}/predict"
TOKENS = {"001": "test-only-seoul", "002": "test-only-daejeon"}


def headers(tenant="001"):
    return {
        "X-Internal-Service": "prediction",
        "X-Internal-Token": TOKENS[tenant],
        "X-Tenant-ID": tenant,
        "X-Request-ID": "trace-1",
    }


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.delenv("MODUTA_MODEL_BUCKET", raising=False)
    for tenant, token in TOKENS.items():
        monkeypatch.setenv(
            f"MODUTA_AI_TOKEN_SHA256_{tenant}", sha256(token.encode()).hexdigest()
        )


def test_unconfigured_server_never_reports_a_successful_prediction():
    body = SAMPLES["full"]["request"]
    with TestClient(create_app()) as contract, TestClient(create_server()) as server:
        assert contract.post(URL.format("001"), json=body).status_code == 200
        path = URL.format("{tenantId}")
        local = contract.get("/openapi.json").json()["paths"][path]["post"]
        deployed = server.get("/openapi.json").json()["paths"][path]["post"]
        assert deployed["requestBody"] == local["requestBody"]
        assert deployed["responses"]["200"] == local["responses"]["200"]
        assert set(deployed["responses"]) - set(local["responses"]) == {"401", "403"}
        assert {
            h["name"]
            for h in deployed["parameters"]
            if h["in"] == "header" and h["required"]
        } == set(headers())
        result = server.post(URL.format("001"), json=body, headers=headers())
        assert result.status_code == 503
        assert result.json()["requestId"] == body["requestId"]
        assert result.json()["retryable"] is True


@pytest.mark.parametrize(
    ("tenant", "region", "number"),
    [("001", "seoul", "101"), ("002", "daejeon", "ST0003")],
)
@pytest.mark.parametrize("kind", ["full", "targets"])
def test_default_forecast(monkeypatch, tenant, region, number, kind):
    from datetime import date, timedelta
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ai_backend.inference import releases
    from ai_backend.inference.artifacts import HORIZON, Component, Reference
    from ai_backend.inference.features import FeatureInputs
    from ai_backend.inference.stations import parse_table
    from ai_backend.inference.truck import TruckInputs
    from ai_backend.rebalancing.contracts import Demand
    from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

    table = parse_table(
        tenant,
        date(2027, 1, 9),
        (
            "stationId,stationNo,centerId,changedAt\n"
            f"svc,{number},C01,2027-01-09T01:00:00+09:00\n"
        ).encode(),
    )
    ref = Reference(version="v01", sha256="a" * 64)
    columns = ["slot_10min", "rental_last_30m", "nx"]
    manifest = {
        "region": region,
        "feature_columns": columns,
        "algorithm": "lightgbm",
        "category_values": {},
        "categorical": [],
    }
    values = [[5.5], [1.25], [-1.0], [3.0], [2.0], [1.0]]
    outputs = dict(reversed(list(zip(HORIZON.targets, values, strict=True))))
    scorer = Mock()
    scorer.predict.return_value = outputs
    bundle = releases.Bundle(
        region,
        SimpleNamespace(center_map=None, version="release1"),
        Component(ref, manifest, {}, scorer),
        Component(ref, {"spec": {"policy": {"center_ids": ["C01"]}}}, {}),
    )

    @asynccontextmanager
    async def open_models(bucket):
        yield {
            region: SimpleNamespace(
                select=lambda at: bundle,
                stations=SimpleNamespace(select=lambda at: table),
            )
        }

    def provide(request, selected):
        assert request.stations[0].station_id == number
        at = request.base_time
        return FeatureInputs(
            region,
            at,
            at - timedelta(minutes=2),
            selected.stations.digest,
            "ctx",
            stations={number: {"nx": 60, "ny": 125}},
        )

    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test")
    monkeypatch.setattr(releases, "open_models", open_models)
    body = json.loads(json.dumps(SAMPLES[kind]["request"]).replace('"101"', '"svc"'))
    body["tenantId"] = tenant
    body["stations"][0]["normalInventory"] = 2
    path = URL.format(tenant)
    with TestClient(create_server()) as server:
        assert server.post(path, json=body, headers=headers(tenant)).status_code == 503
        scorer.predict.assert_not_called()
    budget = Mock(side_effect=OSError("unavailable"))
    with TestClient(
        create_server(feature_provider=provide, mileage_provider=budget)
    ) as server:
        response = server.post(path, json=body, headers=headers(tenant))
        assert response.status_code == 200, response.text
        budget.assert_called_once()
        mapped, selected = budget.call_args.args
        assert mapped.stations[0].station_id == number
        assert selected.stations.digest == table.digest
        scorer.predict.assert_called_once()
        batch = scorer.predict.call_args.args[0]
        assert batch.schema.names == columns
        assert batch.column(1).to_pylist() == [body["stations"][0]["rentals"][1]]
        result = response.json()
        assert result["forecastVersion"] == "v01" and result["policyVersion"] is None
        assert len(result["policyId"]) <= 40
        (station,) = result["stations"]
        assert station["stationId"] == "svc" and station["predictionAvailable"]
        assert not station["rlAvailable"] and station["mileage"] is None
        expected = {
            "30": {"rental": 5.5, "return": 1.25, "inventory": -2.25},
            "60": {"rental": 5.5, "return": 4.25, "inventory": 0.75},
        }
        if kind == "full":
            expected["120"] = {"rental": 7.5, "return": 5.25, "inventory": -0.25}
            assert len(result["centers"][0]["planId"]) <= 40
        else:
            assert result["centers"] == []
        assert station["predictions"] == expected
        assert server.post(path, json=body, headers=headers(tenant)).json() == result
        for invalid in ({}, [float("nan")], [1, 2]):
            scorer.predict.return_value = (
                {**outputs, HORIZON.targets[0]: invalid} if invalid else {}
            )
            assert (
                server.post(path, json=body, headers=headers(tenant)).status_code == 503
            )

    if kind != "full":
        return
    scorer.predict.return_value = outputs
    at = mapped.base_time
    averages = HistoricalAveragePredictor(
        at.date(),
        [
            (
                number,
                at.isoweekday(),
                48 + i,
                Demand(3 if i == 0 else 0, 6 if i == 3 else 0),
            )
            for i in range(12)
        ],
    )
    inputs = TruckInputs(
        tenant,
        at,
        table.digest,
        "avg1",
        date(2026, 12, 31),
        at - timedelta(minutes=2),
        averages,
    )
    supply = Mock(side_effect=[inputs, None])
    with TestClient(
        create_server(feature_provider=provide, truck_provider=supply)
    ) as server:
        planned = server.post(path, json=body, headers=headers(tenant)).json()
        assert planned["stations"] == result["stations"]
        assert planned["centers"][0]["stations"] == [
            {
                "stationId": "svc",
                "minInventory": 5,
                "targetInventory": 10,
                "maxInventory": 15,
            }
        ]
        missing = server.post(path, json=body, headers=headers(tenant)).json()
        assert missing["stations"] == result["stations"]
        assert missing["centers"] == []


def test_s3_lifespan_serves_healthy_region_only(monkeypatch):
    import io
    from datetime import datetime
    from threading import Event
    from time import monotonic, sleep
    from unittest.mock import Mock

    from ai_backend.inference import releases
    from ai_backend.inference.artifacts import Component
    from ai_backend.inference.stations import StationStore

    sample = SAMPLES["full"]
    raw = json.dumps(
        {
            "format": "inference-v1",
            "tenantId": "001",
            "region": "seoul",
            "releases": [
                {
                    "version": "v1",
                    "approved": True,
                    "validFrom": "2027-01-09T08:00:00+09:00",
                    "validUntil": "2027-01-09T09:00:00+09:00",
                    "forecast": {"version": "c1", "sha256": "a" * 64},
                    "mileage": {"version": "p1", "sha256": "b" * 64},
                }
            ],
        }
    ).encode()
    broken = Event()

    csv = (
        b"stationId,stationNo,centerId,changedAt\n101,101,C01,2027-01-09T02:00:00+09:00"
    )
    now = datetime.fromisoformat(sample["request"]["baseTime"])
    monkeypatch.setattr("ai_backend.inference.health.current_round", lambda: now)
    refresh = StationStore.refresh
    monkeypatch.setattr(
        StationStore,
        "refresh",
        lambda self, client, bucket: refresh(self, client, bucket, now=now),
    )

    def get(*, Bucket, Key, IfMatch=None):
        assert Bucket == "test-bucket"
        if Key == "stations/001/2027-01-09.csv":
            assert IfMatch == '"file"'
            return {"Body": io.BytesIO(csv), "ContentLength": len(csv)}
        if Key == "models/daejeon/active.json":
            broken.set()
            raise OSError
        assert Key == "models/seoul/active.json"
        return {"Body": io.BytesIO(raw), "ContentLength": len(raw)}

    client = Mock()
    client.get_object.side_effect = get
    client.get_paginator.return_value.paginate.return_value = [
        {
            "Contents": [
                {
                    "Key": "stations/001/2027-01-09.csv",
                    "ETag": '"file"',
                    "LastModified": now.replace(hour=3),
                }
            ]
        }
    ]
    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test-bucket")
    monkeypatch.setattr(releases, "_client", lambda: client)
    monkeypatch.setattr(
        releases,
        "load_component",
        lambda read, region, kind, ref: Component(
            ref,
            {
                "spec": {"policy": {"center_ids": ["C01"]}},
                "feature_columns": ["slot_10min"],
            },
            {},
        ),
    )

    def infer(request, bundle):
        assert request.tenant_id == "001" and bundle.region == "seoul"
        assert bundle.stations.day == now.date()
        return {**sample["response"], "forecastVersion": bundle.forecast.ref.version}

    with TestClient(create_server(infer=infer)) as server:
        assert broken.wait(5)
        deadline = monotonic() + 5
        while True:
            result = server.post(
                URL.format("001"), json=sample["request"], headers=headers()
            )
            if result.status_code != 503 or monotonic() > deadline:
                break
            sleep(0.01)
        assert result.status_code == 200
        assert result.json()["forecastVersion"] == "c1"
        readiness = server.get("/ready")
        assert readiness.status_code == 200
        assert readiness.json() == {
            "status": "partial",
            "baseTime": now.isoformat(),
            "regions": {"seoul": "ready", "daejeon": "model_unavailable"},
        }
        assert "test-bucket" not in readiness.text
        assert (
            server.post(
                URL.format("002"),
                json={**sample["request"], "tenantId": "002"},
                headers=headers("002"),
            ).status_code
            == 503
        )
    assert client.get_object.call_count == 3
    assert client.close.call_count == 2


def test_checks_are_independent_of_prediction_and_authentication():
    from datetime import datetime

    from ai_backend.inference.health import current_round

    assert (
        current_round(datetime.fromisoformat("2027-01-08T14:58:00Z")).isoformat()
        == "2027-01-09T00:00:00+09:00"
    )
    assert (
        current_round(datetime.fromisoformat("2027-01-09T03:57:59+09:00")).minute == 50
    )
    with TestClient(create_server()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        unavailable = client.get("/ready")
        assert unavailable.status_code == 503
        assert unavailable.json()["status"] == "unavailable"
        assert set(unavailable.json()["regions"].values()) == {"not_configured"}
    with TestClient(create_app()) as contract:
        assert contract.get("/ready").status_code == 404


def test_one_lifespan_routes_both_plan_types_by_tenant():
    events = []

    def provider(region):
        def predict(request):
            events.append((region, request.tenant_id))
            key = "full" if request.plan_type == "FULL_PLAN" else "targets"
            return {
                **SAMPLES[key]["response"],
                "tenantId": request.tenant_id,
                "forecastVersion": region,
            }

        return predict

    @asynccontextmanager
    async def load():
        events.append("start")
        try:
            yield {name: provider(name) for name in ("seoul", "daejeon")}
        finally:
            events.append("stop")

    app = create_server(open_predictors=load)
    assert events == []
    with TestClient(app) as client:
        assert client.get("/ready").json()["status"] == "ready"
        assert events == ["start"]
        for key, tenant, region in (
            ("full", "001", "seoul"),
            ("full", "002", "daejeon"),
            ("targets", "001", "seoul"),
        ):
            body = {**SAMPLES[key]["request"], "tenantId": tenant}
            result = client.post(URL.format(tenant), json=body, headers=headers(tenant))
            assert result.status_code == 200, result.text
            assert result.json()["forecastVersion"] == region
    assert events == [
        "start",
        ("seoul", "001"),
        ("daejeon", "002"),
        ("seoul", "001"),
        "stop",
    ]


def summaries(caplog):
    return [
        json.loads(row.getMessage())
        for row in caplog.records
        if row.name == "ai_backend.inference.telemetry"
    ]


def test_concurrent_requests_log_only_validated_provision_rates(caplog):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    barrier = Barrier(2)

    def predict(request):
        barrier.wait(timeout=5)
        return {
            **SAMPLES["full"]["response"],
            "tenantId": request.tenant_id,
            "requestId": request.request_id,
        }

    def invoke(tenant):
        body = {
            **SAMPLES["full"]["request"],
            "tenantId": tenant,
            "requestId": f"req-{tenant}",
        }
        return client.post(
            URL.format(tenant),
            json=body,
            headers={**headers(tenant), "X-Request-ID": f"trace-{tenant}"},
        )

    app = create_server(
        open_predictors=lambda: nullcontext(
            dict.fromkeys(["seoul", "daejeon"], predict)
        )
    )
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        assert [r.status_code for r in pool.map(invoke, TOKENS)] == [200, 200]
    records = summaries(caplog)
    assert len(records) == 2
    for row in records:
        tenant = {"seoul": "001", "daejeon": "002"}[row["region"]]
        assert (
            row["requestId"] == f"req-{tenant}" and row["traceId"] == f"trace-{tenant}"
        )
        assert row["httpStatus"] == 200 and row["durationMs"] >= 0
        assert row["predictionRate"] == row["policyRate"] == 1
        assert row["stationCount"] == row["predictionCount"] == row["policyCount"] == 1
        assert row["policySeq"] == 42 and row["planType"] == "FULL_PLAN"
        assert row["forecastVersion"] == SAMPLES["full"]["response"]["forecastVersion"]
        assert "stage" not in row


def test_failed_requests_log_safe_codes_not_inputs_or_unvalidated_results(caplog):
    caplog.set_level("INFO", logger="ai_backend.inference.telemetry")
    body = SAMPLES["full"]["request"]
    path = URL.format("001")

    def invalid(_):
        return {
            **SAMPLES["full"]["response"],
            "stations": [],
            "policyVersion": "private-output",
        }

    app = create_server(open_predictors=lambda: nullcontext({"seoul": invalid}))
    with TestClient(app) as client:
        assert client.get(path).status_code == 405
        assert client.get("/ready").status_code == 200
        client.post(
            path,
            headers={
                **headers(),
                "X-Internal-Token": "wrong-secret",
                "X-Request-ID": "untrusted",
            },
        )
        client.post(URL.format("002"), headers=headers())
        client.post(
            path,
            content=b"!",
            headers={**headers(), "Content-Type": "application/json"},
        )
        client.post(path, json={**body, "extra": "private-input"}, headers=headers())
        client.post(path, json=body, headers=headers())
        client.post(
            URL.format("002"), json={**body, "tenantId": "002"}, headers=headers("002")
        )
    records = summaries(caplog)
    assert [r["httpStatus"] for r in records] == [401, 403, 400, 422, 500, 503]
    assert (
        records[-2]["stage"] == "response"
        and records[-2]["errorCode"] == "INFERENCE_ERROR"
    )
    assert (
        records[-1]["stage"] == "predictor"
        and records[-1]["errorCode"] == "SERVICE_UNAVAILABLE"
    )
    assert all("predictionRate" not in row for row in records)
    for value in (
        *TOKENS.values(),
        "wrong-secret",
        "untrusted",
        "private-input",
        "private-output",
        "normalInventory",
    ):
        assert value not in caplog.text


def test_version_storage_limit_in_both_v1_schemas():
    deployed = create_server().openapi()["components"]["schemas"]
    local = create_app().openapi()["components"]["schemas"]
    for name in ("FullResponse", "TargetsResponse"):
        for field in ("forecastVersion", "policyVersion"):
            options = deployed[name]["properties"][field]["anyOf"]
            assert {option["type"] for option in options} == {"string", "null"}
            assert next(o for o in options if o["type"] == "string")["maxLength"] == 40
            assert options == local[name]["properties"][field]["anyOf"]


def test_deployed_openapi_and_documented_examples():
    folder = Path(__file__).resolve().parents[1] / "docs" / "inference"
    spec = json.loads((folder / "openapi.json").read_bytes())
    post = spec["paths"][URL.format("{tenantId}")]["post"]
    requests = post["requestBody"]["content"]["application/json"].pop("examples")
    responses = post["responses"]["200"]["content"]["application/json"].pop("examples")
    post["responses"]["422"]["content"]["application/json"].pop("example")
    assert spec == create_server().openapi()
    assert SAMPLES == json.loads((folder / "examples.json").read_bytes())
    assert set(requests) == set(responses) == set(SAMPLES)
    for key, pair in SAMPLES.items():
        assert requests[key]["value"] == pair["request"]
        assert responses[key]["value"] == pair["response"]


def test_missing_region_and_invalid_request_do_not_reach_another_predictor():
    calls = []

    def predict(request):
        calls.append(request.tenant_id)
        return SAMPLES["full"]["response"]

    app = create_server(open_predictors=lambda: nullcontext({"seoul": predict}))
    body = SAMPLES["full"]["request"]
    with TestClient(app) as client:
        result = client.post(
            URL.format("002"), json={**body, "tenantId": "002"}, headers=headers("002")
        )
        assert result.status_code == 503
        assert (
            client.post(
                URL.format("002"), json=body, headers=headers("002")
            ).status_code
            == 422
        )
        assert (
            client.post(URL.format("001"), json=body, headers=headers()).status_code
            == 200
        )
    assert calls == ["001"]


@pytest.mark.parametrize("kind", ["full", "targets"])
@pytest.mark.parametrize(
    "field", ["policyId", "policyVersion", "forecastVersion", "planId"]
)
def test_production_storage_limits(kind, field):
    body = deepcopy(SAMPLES[kind]["request"])
    payload = deepcopy(SAMPLES[kind]["response"])
    app = create_server(
        open_predictors=lambda: nullcontext({"seoul": lambda _: payload})
    )
    with TestClient(app) as client:
        for length in (40, 41):
            value = "p" * length
            if field == "planId":
                payload["centers"][0][field] = value
                if kind == "targets":
                    body["centers"][0]["currentPlan"][field] = value
            else:
                payload[field] = value
            response = client.post(URL.format("001"), json=body, headers=headers())
            if length == 40:
                assert response.status_code == 200, response.text
                result = response.json()
                actual = (
                    result["centers"][0][field] if field == "planId" else result[field]
                )
                assert actual == value
            elif field in ("forecastVersion", "policyVersion"):
                assert response.status_code == 200, response.text
                prefix = "ml" if field == "forecastVersion" else "rl"
                assert (
                    response.json()[field]
                    == f"{prefix}-{sha256(value.encode()).hexdigest()[:32]}"
                )
                assert payload[field] == value
            elif field == "planId" and kind == "targets":
                assert response.status_code == 422
            else:
                assert response.status_code == 500


def test_response_from_wrong_tenant_is_rejected():
    app = create_server(
        open_predictors=lambda: nullcontext(
            {"daejeon": lambda _: SAMPLES["full"]["response"]}
        )
    )
    with TestClient(app) as client:
        body = {**SAMPLES["full"]["request"], "tenantId": "002"}
        result = client.post(URL.format("002"), json=body, headers=headers("002"))
        assert result.status_code == 500
        assert result.json()["code"] == "INFERENCE_ERROR"


@pytest.mark.parametrize("invalid", [{"seoul": None}, {"unknown": print}])
def test_invalid_runtime_fails_startup_and_releases_resources(invalid):
    closed = []

    @asynccontextmanager
    async def load():
        try:
            yield invalid
        finally:
            closed.append(True)

    with pytest.raises(ValueError), TestClient(create_server(open_predictors=load)):
        pytest.fail("잘못된 공급자로 기동했습니다.")
    assert closed == [True]


@pytest.mark.parametrize("value", [None, "", "a" * 63, "z" * 64, "duplicate"])
def test_invalid_or_shared_credentials_block_startup(monkeypatch, value):
    name = "MODUTA_AI_TOKEN_SHA256_002"
    if value is None:
        monkeypatch.delenv(name)
    else:
        if value == "duplicate":
            value = sha256(TOKENS["001"].encode()).hexdigest()
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as exc:
        create_server()
    if value:
        assert value not in str(exc.value)


@pytest.mark.parametrize(
    "header, value, status",
    [
        ("X-Internal-Token", None, 401),
        ("X-Internal-Token", "", 401),
        ("X-Internal-Token", "incorrect", 401),
        ("X-Internal-Token", TOKENS["002"], 401),
        ("X-Internal-Token", sha256(TOKENS["001"].encode()).hexdigest(), 401),
        ("X-Internal-Service", None, 401),
        ("X-Internal-Service", "field-ops", 401),
        ("X-Tenant-ID", None, 401),
        ("X-Tenant-ID", "999", 401),
        ("X-Tenant-ID", "002", 401),
        ("X-Request-ID", None, 422),
        ("X-Request-ID", " ", 422),
    ],
)
def test_invalid_headers_never_reach_predictor(header, value, status, caplog):
    calls = []
    app = create_server(open_predictors=lambda: nullcontext({"seoul": calls.append}))
    sent = headers()
    if value is None:
        del sent[header]
    else:
        sent[header] = value
    with TestClient(app) as client:
        result = client.post(
            URL.format("001"), json=SAMPLES["full"]["request"], headers=sent
        )
    assert result.status_code == status
    assert result.json()["retryable"] is False
    assert not calls
    assert all(token not in result.text + caplog.text for token in TOKENS.values())


@pytest.mark.parametrize("key", list(headers()))
def test_ambiguous_headers_are_rejected_before_body_parsing(key):
    sent = [
        *headers().items(),
        (key.lower(), headers()[key]),
        ("Content-Type", "application/json"),
    ]
    with TestClient(create_server()) as client:
        result = client.post(URL.format("001"), content=b"{", headers=sent)
    assert result.status_code == (422 if key == "X-Request-ID" else 401)


@pytest.mark.parametrize("tenant, other", [("001", "002"), ("002", "001")])
def test_authenticated_caller_cannot_cross_tenant_boundary(tenant, other):
    sent = {**headers(tenant), "Content-Type": "application/json"}
    with TestClient(create_server()) as client:
        unauthenticated = client.post(
            URL.format(tenant),
            headers={"Content-Type": "application/json"},
            content=b"{",
        )
        assert unauthenticated.status_code == 401
        assert unauthenticated.json()["code"] == "UNAUTHORIZED"
        for path in (other, "999"):
            result = client.post(URL.format(path), headers=sent, content=b"{")
            assert result.status_code == 403
            assert result.json()["code"] == "FORBIDDEN"
            assert result.json()["retryable"] is False
        # 같은 본문 오류도 인증과 지역 검사를 통과한 후에만 드러난다.
        assert (
            client.post(URL.format(tenant), headers=sent, content=b"{").status_code
            == 400
        )


@pytest.mark.parametrize("name", SAMPLES)
def test_authorized_examples_and_retries(name):
    pair = SAMPLES[name]
    app = create_server(
        open_predictors=lambda: nullcontext({"seoul": lambda _: pair["response"]})
    )
    with TestClient(app) as client:
        for _ in range(2):
            result = client.post(
                URL.format("001"), json=pair["request"], headers=headers()
            )
            assert result.status_code == 200
            assert result.json() == pair["response"]


def test_server_starts_without_importing_training_or_dashboard():
    # 이미 학습 라이브러리를 가져온 pytest 프로세스의 영향을 배제한다.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from fastapi.testclient import TestClient
from ai_backend.inference.server import create_server
with TestClient(create_server()):
    forbidden = {
        'ai_backend.ui', 'ai_backend.training', 'ai_backend.flows',
        'ai_backend.api.seoul', 'prefect', 'mlflow', 'nicegui', 'torch',
    }
    assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
""",
        ],
        check=True,
        timeout=30,
    )
