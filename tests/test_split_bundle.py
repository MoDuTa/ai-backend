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


@pytest.mark.parametrize("kind", ["mileage", "truck"])
def test_demo_checkpoint_dispatch_matches_training_day(kind):
    import json

    from ai_backend.inference.split_demo import demo_files
    from ai_backend.rebalancing.version import check_checkpoint

    files = demo_files("001", "seoul", AT, with_truck=True)
    key = "mileage/e" if kind == "mileage" else "truck/t"
    record = json.loads(files[f"models/seoul/policy/{key}/manifest.json"])
    assert record["schema"] == 3
    check_checkpoint(record, "seoul", "main")
    spec = record["spec"]
    assert spec["dispatch"]["ortools_version"] == "synthetic"
    day = next(iter(spec["inputs"]["days"].values()))
    day["routes"]["routing"]["service_seconds"] += 1
    with pytest.raises(ValueError, match="배차"):
        check_checkpoint(record, "seoul", "main")


def test_synthetic_bundle_cannot_serve_in_production():
    resolver = demo_resolver(lambda: AT)
    resolver.synthetic = False
    assert resolver("001") is None


@pytest.mark.parametrize(
    ("partner", "allowed"),
    [
        ({"policy": "C"}, True),
        (
            {"policy": "E0-A", "run_id": "fixed-1", "steps": 144, "checksum": "7" * 64},
            True,
        ),
        ({"policy": "E0-A", "run_id": " ", "steps": 144, "checksum": "7" * 64}, False),
        (
            {"policy": "E0-A", "run_id": "fixed-1", "steps": 0, "checksum": "7" * 64},
            False,
        ),
        (
            {"policy": "E0-A", "run_id": "fixed-1", "steps": 144, "checksum": "bad"},
            False,
        ),
        ({"policy": "C", "run_id": "other"}, False),
        ({"policy": "F"}, False),
        (None, False),
    ],
)
def test_truck_release_checks_training_partner(partner, allowed):
    import json

    from ai_backend.api.independent_artifacts import Release, _truck_policy
    from ai_backend.inference.split_demo import demo_files

    files = demo_files("001", "seoul", AT, with_truck=True)
    release = json.loads(files["models/seoul/active.json"])
    path = "models/seoul/policy/truck/t/manifest.json"
    record = json.loads(files[path])
    record["spec"]["mileage_partner"] = partner
    files[path] = json.dumps(record).encode()
    release["truck"]["sha256"] = sha256(files[path]).hexdigest()
    approved = Release.model_validate_json(json.dumps(release))

    def load():
        return _truck_policy(lambda key, limit: files[key], approved)

    if allowed:
        assert callable(load())
    else:
        with pytest.raises(ValueError):
            load()
