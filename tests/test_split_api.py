"""분리 추론의 지자체별 계약 회귀 시험."""

from hashlib import sha256

import pytest
from fastapi.testclient import TestClient
from test_independent_api import AT, body, runtime

from ai_backend.inference.split import create_split_app


def headers(tenant="001"):
    return {
        "X-Internal-Service": "prediction",
        "X-Tenant-ID": tenant,
        "X-Internal-Token": "test-" + tenant,
        "X-Request-ID": "trace",
    }


@pytest.fixture
def client(monkeypatch):
    for tenant in ("001", "002"):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(("test-" + tenant).encode()).hexdigest(),
        )
    with TestClient(
        create_split_app(runtime, clock=lambda: AT), headers=headers()
    ) as c:
        yield c


def payload(kind="forecast", tenant="001", **kwargs):
    p = body(tenant, **kwargs)
    p.pop("budget")
    if kind != "truck":
        p.pop("centers")
        p.pop("planType")
    return p


ROOT = "/api/v2/tenants/001/"


@pytest.mark.parametrize("kind", ["forecast", "mileage", "truck"])
def test_boundary(client, kind):
    p = payload(kind)
    r = client.post(ROOT + kind, json=p)
    assert r.status_code == 200, r.text
    assert set(r.json()["stations"][0]) == {"stationId", "centerId", kind} | (
        {"truckPlan"} if kind == "truck" else set()
    )
    assert client.post(ROOT + kind, json=dict(p, budget=None)).status_code == 422
    if kind != "truck":
        assert client.post(ROOT + kind, json=dict(p, centers=[])).status_code == 422
    assert client.post(ROOT + "predict", json=p).status_code == 404
