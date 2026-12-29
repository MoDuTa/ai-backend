"""운영 진입점은 v1 계약을 공유하고 지역별 실행 자원만 따로 관리한다."""

import json
import subprocess
import sys
from contextlib import asynccontextmanager, nullcontext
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
            ref, {"spec": {"policy": {"center_ids": ["C01"]}}}, {}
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
