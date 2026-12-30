"""이미지의 실제 앱 팩토리와 CPU 모델을 사용한 시험."""

from hashlib import sha256

import pytest
from fastapi.testclient import TestClient
from test_split_api import AT, headers, payload

pytest.importorskip("gymnasium")
pytest.importorskip("torch")
from ai_backend.inference.split import create_split_app
from ai_backend.inference.split_demo import demo_resolver


def demo_client(monkeypatch, *, with_truck=True):
    for tenant in ("001", "002"):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(headers(tenant)["X-Internal-Token"].encode()).hexdigest(),
        )
    resolver = demo_resolver(lambda: AT, with_truck=with_truck)
    return TestClient(create_split_app(resolver, clock=lambda: AT))


def sample(tenant, kind):
    p = payload(kind, tenant)
    p["requestId"] += kind
    p["bundleVersion"] = "demo-" + tenant
    row = p["stations"][0]
    row.update(
        stationId="svc-" + tenant,
        centerId="center-" + tenant,
        capacity=20,
        normalInventory=3,
    )
    if kind == "truck":
        center = p["centers"][0]
        center["centerId"] = row["centerId"]
        center["stations"][0].update(
            stationId=row["stationId"],
            pendingDeliveryQty=0,
            inProgress=False,
            arrivalProtected=False,
            nextEta=None,
        )
    return p


@pytest.mark.parametrize("with_truck", [False, True])
def test_split_cpu(monkeypatch, with_truck):
    with demo_client(monkeypatch, with_truck=with_truck) as c:
        for tenant in ("001", "002"):
            h = headers(tenant)
            ready = c.get("/readyz/" + tenant, headers=h)
            assert ready.status_code == 200, ready.text
            for kind, policy in (
                ("forecast", "MODEL_C"),
                ("mileage", "E0-A"),
                ("truck", "T" if with_truck else "RULE"),
            ):
                r = c.post(
                    f"/api/v2/tenants/{tenant}/{kind}",
                    headers=h,
                    json=sample(tenant, kind),
                )
                assert r.status_code == 200, r.text
                result = r.json()["stations"][0][kind]
                assert result["available"] and result["policy"] == policy, result
                assert result["version"] != r.json()["bundleVersion"]


def test_parallel_cpu_requests(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    with demo_client(monkeypatch) as c, ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {
            (tenant, kind): pool.submit(
                c.post,
                f"/api/v2/tenants/{tenant}/{kind}",
                headers=headers(tenant),
                json=sample(tenant, kind),
            )
            for tenant in ("001", "002")
            for kind in ("forecast", "truck", "mileage")
        }
        for (tenant, kind), job in jobs.items():
            r = job.result(timeout=60)
            assert r.status_code == 200, r.text
            assert r.json()["bundleVersion"] == "demo-" + tenant
            assert r.json()["stations"][0][kind]["available"]


def test_synthetic_bundle_cannot_serve_in_production():
    resolver = demo_resolver(lambda: AT)
    resolver.synthetic = False
    assert resolver("001") is None
