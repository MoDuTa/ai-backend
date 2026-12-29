"""운영 진입점은 v1 계약을 공유하고 지역별 실행 자원만 따로 관리한다."""

import json
import subprocess
import sys
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_backend.api.main import create_app
from ai_backend.inference.server import create_server

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
URL = "/api/v1/tenants/{}/predict"


def test_unconfigured_server_never_reports_a_successful_prediction():
    body = SAMPLES["full"]["request"]
    with TestClient(create_app()) as contract, TestClient(create_server()) as server:
        assert contract.post(URL.format("001"), json=body).status_code == 200
        assert (
            server.get("/openapi.json").json() == contract.get("/openapi.json").json()
        )
        result = server.post(URL.format("001"), json=body)
        assert result.status_code == 503
        assert result.json()["requestId"] == body["requestId"]
        assert result.json()["retryable"] is True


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
            result = client.post(URL.format(tenant), json=body)
            assert result.status_code == 200, result.text
            assert result.json()["forecastVersion"] == region
    assert events == [
        "start",
        ("seoul", "001"),
        ("daejeon", "002"),
        ("seoul", "001"),
        "stop",
    ]


def test_missing_region_and_invalid_request_do_not_reach_another_predictor():
    calls = []

    def predict(request):
        calls.append(request.tenant_id)
        return SAMPLES["full"]["response"]

    app = create_server(open_predictors=lambda: nullcontext({"seoul": predict}))
    body = SAMPLES["full"]["request"]
    with TestClient(app) as client:
        for tenant in ("002", "999"):
            result = client.post(URL.format(tenant), json={**body, "tenantId": tenant})
            assert result.status_code == 503
        assert client.post(URL.format("002"), json=body).status_code == 422
        assert client.post(URL.format("001"), json=body).status_code == 200
    assert calls == ["001"]


def test_response_from_wrong_tenant_is_rejected():
    app = create_server(
        open_predictors=lambda: nullcontext(
            {"daejeon": lambda _: SAMPLES["full"]["response"]}
        )
    )
    with TestClient(app) as client:
        body = {**SAMPLES["full"]["request"], "tenantId": "002"}
        result = client.post(URL.format("002"), json=body)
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
