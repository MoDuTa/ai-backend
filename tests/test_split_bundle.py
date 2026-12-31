"""이미지의 실제 앱 팩토리와 CPU 모델을 사용한 시험."""

import json
from datetime import timedelta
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


def test_missing_live_neighbors_keeps_serving_previous_bundle(monkeypatch):
    import lightgbm as lgb
    import numpy as np

    from ai_backend.api.independent_artifacts import TARGETS
    from ai_backend.api.independent_bundle import BundleResolver
    from ai_backend.inference.split_demo import demo_files

    for tenant in ("001", "002"):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(headers(tenant)["X-Internal-Token"].encode()).hexdigest(),
        )
    now = AT - timedelta(minutes=10)
    files = demo_files("001", "seoul", AT)
    resolver = BundleResolver(
        lambda key, limit: files[key], clock=lambda: now, split=True
    )
    resolver.synthetic = True
    previous = resolver("001")
    assert previous.version == "demo-001"

    # 실제 여섯 모델의 열과 체크섬은 정상이고 sd/both 연결만 없는 후보.
    root = "models/seoul/forecast/c/"
    pointer = "models/seoul/active.json"
    candidate = json.loads(files[pointer])
    candidate["version"] = "next"
    manifest = json.loads(files[root + "manifest.json"])
    columns = ["sd_rental_sum_30m"]
    manifest.update(format="lightgbm-live-120m-v2", feature_columns=columns)
    train = lgb.Dataset(
        np.arange(10, dtype=float)[:, None], label=np.ones(10), feature_name=columns
    )
    model = lgb.train(
        {"objective": "regression", "num_threads": 1, "verbose": -1},
        train,
        num_boost_round=1,
    )
    raw = model.model_to_string().encode()
    for target in TARGETS:
        name = target + ".txt"
        files[root + name] = raw
        manifest["sha256"][name] = sha256(raw).hexdigest()

    def publish():
        body = json.dumps(manifest).encode()
        files[root + "manifest.json"] = body
        candidate["forecast"]["sha256"] = sha256(body).hexdigest()
        files[pointer] = json.dumps(candidate).encode()

    publish()
    now = AT
    with TestClient(
        create_split_app(resolver, clock=lambda: now), headers=headers()
    ) as client:
        ready = client.get("/readyz/001")
        assert ready.status_code == 200 and ready.json()["ready"]
        assert ready.json()["bundleVersion"] == previous.version
        assert resolver("001") is previous
        response = client.post(
            "/api/v2/tenants/001/forecast", json=sample("001", "forecast")
        )
        assert response.status_code == 200
        assert response.json()["bundleVersion"] == previous.version
        assert response.json()["stations"][0]["forecast"]["available"]

    # 이웃이 없는 대여소의 명시적 빈 목록은 정상이다.
    manifest["neighbors"] = {"sd": {"both": {"101": []}}}
    publish()
    now += timedelta(minutes=10)
    assert resolver("001").version == "next"


@pytest.mark.parametrize(
    "neighbors",
    [
        {"sd": {"both": {"101": ["101"]}}},
        {"sd": {"both": {"101": ["102", "102"]}}},
        {"sd": {"both": {"101": "102"}}},
        {"sd": {"both": {"101": [102]}}},
        {"sd": {"rental": {"101": ["102"]}}},
    ],
)
def test_invalid_neighbor_map_rejected_before_serving(neighbors):
    from ai_backend.inference.split_features import LiveColumns

    with pytest.raises(ValueError):
        LiveColumns("seoul", ["sd_rental_sum_30m"], neighbors, None)


@pytest.mark.parametrize(
    "cadence,minutes", [("R1", 10), ("R2", 30), ("R3", 60), ("R4", 120), ("R5", 120)]
)
def test_seoul_t_saved_cadence(cadence, minutes):
    from dataclasses import replace

    from test_split_api import runtime

    from ai_backend.inference.split import TruckRequest
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.inference.split_truck import scheduled_truck
    from ai_backend.rebalancing.contracts import PolicyInput

    files = demo_files("001", "seoul", AT, with_truck=True)
    spec = json.loads(files["models/seoul/policy/truck/t/manifest.json"])["spec"]
    spec["dispatch"]["cadence"] = cadence
    for day in spec["inputs"]["days"].values():
        day["routes"]["cadence"] = cadence
    request = TruckRequest.model_validate(payload("truck"))
    snapshot = request.bind_runtime(runtime()).snapshot
    due = scheduled_truck(lambda state: state.dispatch_due, spec)
    for offset in (420, 480, 490, 510, 540, 600):
        at = AT.replace(hour=offset // 60, minute=offset % 60)
        state = PolicyInput(replace(snapshot, at=at), {})
        assert due(state) == (offset == 420 or offset % minutes == 0)
    spec["dispatch"]["cadence"] = "R9"
    with pytest.raises(ValueError, match="배차"):
        scheduled_truck(None, spec)
