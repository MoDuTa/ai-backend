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


def deployed(tenant):
    rt = runtime(tenant)
    rt.mileage.width = 24
    return rt


@pytest.fixture
def configured(monkeypatch):
    for tenant in ("001", "002"):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(("test-" + tenant).encode()).hexdigest(),
        )


@pytest.fixture
def client(configured):
    with TestClient(
        create_split_app(deployed, clock=lambda: AT), headers=headers()
    ) as c:
        yield c


def payload(kind="forecast", tenant="001", **kwargs):
    p = body(tenant, **kwargs)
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


def test_auth_before_parse_and_readiness(client):
    assert client.get("/readyz/001").json()["bundleVersion"] == "bundle-1"
    assert client.get("/readyz/002").json() == {"detail": "FORBIDDEN"}
    assert client.get("/readyz/002", headers=headers("002")).status_code == 200
    for endpoint in ("/readyz/001", ROOT + "forecast"):
        r = client.request(
            "GET" if endpoint.startswith("/readyz") else "POST",
            endpoint,
            headers={"X-Internal-Token": "bad"},
            content="{",
        )
        assert r.status_code == 401 and r.json() == {"detail": "UNAUTHORIZED"}
    assert (
        client.post(
            ROOT + "truck", content="{", headers={"Content-Type": "application/json"}
        ).status_code
        == 400
    )


def test_sequence_scoped_per_api(client):
    for kind in ("truck", "mileage", "forecast"):
        p = payload(kind, seq=5)
        r = client.post(ROOT + kind, json=p)
        assert r.status_code == 200
        assert client.post(ROOT + kind, json=p).json() == r.json()
        assert (
            client.post(ROOT + kind, json=payload(kind)).json()["detail"]
            == "OUT_OF_ORDER"
        )
        assert (
            client.post(ROOT + kind, json={**p, "requestId": "other"}).json()["detail"]
            == "REQUEST_CONFLICT"
        )
    assert (
        client.post(
            ROOT + "truck", json=payload("truck", targets=True, seq=5)
        ).status_code
        == 409
    )


@pytest.mark.parametrize("kind", ["forecast", "mileage", "truck"])
def test_partial(client, kind):
    p = payload(kind)
    row = p["stations"][0]
    row.update(
        centerId="new",
        snapshotAt="2024-02-29T07:58:00+09:00",
        receivedAt=AT.isoformat(),
    )
    p["stations"].append({**row, "stationId": "unknown"})
    if kind == "truck":
        p["centers"][0]["centerId"] = "new"
    rows = client.post(ROOT + kind, json=p).json()["stations"]
    assert (
        rows[0]["centerId"] == "new"
        and rows[0][kind]["reason"] != "INVENTORY_UNAVAILABLE"
    )
    assert rows[1][kind]["reason"] == "STATION_NOT_FOUND"
    row["capacity"] = 42
    p.update(policySeq=2, requestId="second")
    assert (
        client.post(ROOT + kind, json=p).json()["stations"][0][kind]["reason"]
        == "CAPACITY_MISMATCH"
    )


@pytest.mark.parametrize("ts", ["07:48:00", "07:58:01"])
def test_inventory_boundaries(client, ts):
    p = payload()
    p["stations"][0]["snapshotAt"] = "2024-02-29T" + ts + "+09:00"
    assert (
        client.post(ROOT + "forecast", json=p).json()["stations"][0]["forecast"][
            "reason"
        ]
        == "INVENTORY_UNAVAILABLE"
    )


@pytest.mark.parametrize("tenant", ["001", "002"])
def test_projection(client, tenant):
    p = payload(tenant=tenant)
    row = client.post(
        ROOT.replace("001", tenant) + "forecast", json=p, headers=headers(tenant)
    ).json()["stations"][0]["forecast"]
    assert row["available"] and row["policy"] == "MODEL_C"
    assert [row["value"][k]["rental"] for k in ("30", "60", "120")] == [2, 3, 6]
    assert row["value"]["120"] == {"rental": 6, "return": 7, "inventory": 1}


def test_live_columns():
    import numpy as np

    from ai_backend.inference.split import Stations
    from ai_backend.inference.split_features import LiveColumns

    snapshot = Stations.model_validate(payload()).bind(runtime().stations).snapshot
    data = np.zeros((1, 3))
    live = LiveColumns(
        "seoul", ["slot", "rental_last_30m", "return_last_60m"], {}, None
    )
    live.fill(snapshot, ["101"], {"101": 0}, data)
    assert data.tolist() == [[0, 1, 2]]


def test_mileage_without_budget(client):
    row = client.post(ROOT + "mileage", json=payload("mileage")).json()["stations"][0][
        "mileage"
    ]
    assert row["policy"] == "E0-A"
    assert row["value"] == {"rentalMileage": 0, "returnMileage": 100}


def test_split_policy_cpu():
    torch = pytest.importorskip("torch")
    from ai_backend.inference.split import Stations, mileage_results
    from ai_backend.rebalancing.mileage_model import MileageModel
    from ai_backend.rebalancing.observations import SlotLayout

    rt = runtime()
    inputs = Stations.model_validate(payload()).bind(rt.stations)
    from dataclasses import replace

    layout = SlotLayout(("101",), ("center",))
    model = MileageModel(layout, state_width=24)
    with torch.no_grad():
        result = mileage_results(replace(rt, mileage=model), inputs)["service-1"]
    assert result[0] == "E0-A"
    with pytest.raises(ValueError):
        MileageModel(layout, state_width=26)
    rt.mileage.width = 26
    assert mileage_results(rt, inputs)["service-1"][0] == "C"
    rt.mileage.offers.assert_not_called()
    rt.forecast.predict.assert_not_called()


def test_truck_plan_without_operations(client):
    p = payload("truck")
    p["centers"] = [{"centerId": "center", "operationsAvailable": False}]
    r = client.post(ROOT + "truck", json=p)
    assert r.status_code == 200, r.text
    row = r.json()["stations"][0]
    assert row["truckPlan"]["planUntil"].startswith("2024-02-29T10:00")
    assert row["truck"]["reason"] == "OPERATIONS_UNAVAILABLE"
    assert row["truck"]["value"] is None
    p = payload("truck", targets=True, seq=2)
    del p["centers"][0]["currentPlan"]
    row = client.post(ROOT + "truck", json=p).json()["stations"][0]
    assert "truckPlan" not in row and row["truck"]["reason"] == "PLAN_UNAVAILABLE"


def test_roster_and_truck_model():
    pytest.importorskip("torch")
    from dataclasses import replace

    from ai_backend.inference.split import TruckRequest
    from ai_backend.inference.split_truck import roster, truck_model, truck_results
    from ai_backend.rebalancing.fieldops.supply import seoul_supply
    from ai_backend.rebalancing.observations import SlotLayout

    shift = seoul_supply(AT.date())["이수"]
    for hour, count in [
        (6, 0),
        (8, shift.morning),
        (14, shift.morning + shift.afternoon),
        (21, shift.afternoon),
        (22, 0),
    ]:
        assert roster("seoul", AT.replace(hour=hour), {"이수"}) == {"이수": count}
    assert roster("daejeon", AT, {"mock-1"}) == {"mock-1": 1}
    p = payload("truck")
    p["stations"][0]["normalInventory"] = 3
    work = p["centers"][0]["stations"][0]
    work.update(
        inProgress=False, arrivalProtected=False, pendingDeliveryQty=0, nextEta=None
    )
    req = TruckRequest.model_validate(p)
    model = truck_model(SlotLayout(("101",), ("이수",)), [])
    bundle = replace(
        runtime(), truck=model.interventions, center_map={"center": "이수"}
    )
    values = truck_results(req, bundle, req.bind_runtime(bundle))["service-1"]
    assert values[0] == "T", values
    assert values[2].plan_id == values[3]["planId"]
    assert values[2].intervention_percent in (0, 50, 100)


@pytest.mark.parametrize("tenant,center", [("001", "이수"), ("002", "mock-1")])
def test_new_center_only_delegates_its_own_stations(tenant, center):
    pytest.importorskip("torch")
    from dataclasses import replace

    from ai_backend.api.independent_input import StationRef
    from ai_backend.inference.split import TruckRequest
    from ai_backend.inference.split_truck import truck_model, truck_results
    from ai_backend.rebalancing.observations import SlotLayout

    bundle = runtime(tenant)
    source = bundle.stations["service-1"].source_id
    other = "102" if tenant == "001" else "ST0004"
    model = truck_model(SlotLayout((source, other), (center,)), [])
    bundle = replace(
        bundle,
        truck=model.interventions,
        center_map={"center": center},
        stations={**bundle.stations, "service-2": StationRef(other, center, 10)},
    )
    p = payload("truck", tenant)
    station = p["stations"][0]
    station["normalInventory"] = 3
    operations = p["centers"][0]
    work = operations["stations"][0]
    work.update(
        inProgress=False, arrivalProtected=False, pendingDeliveryQty=0, nextEta=None
    )

    def run():
        req = TruckRequest.model_validate(p)
        return truck_results(req, bundle, req.bind_runtime(bundle))

    original = run()["service-1"]
    assert original[0] == "T"
    # 학습에 있던 지점의 소속만 신규 센터로 바뀌어도 기존 센터는 T를 유지한다.
    p["stations"].append(dict(station, stationId="service-2", centerId="new"))
    p["centers"].append(
        dict(operations, centerId="new", stations=[dict(work, stationId="service-2")])
    )
    forecasts = bundle.average.predict.return_value
    forecasts[other] = forecasts[source]
    mixed = run()
    assert mixed["service-1"] == original
    policy, reason, result, plan = mixed["service-2"]
    assert (policy, reason) == ("RULE", "TRUCK_FALLBACK")
    assert result.intervention_percent is None
    assert result.plan_id == plan["planId"]


def test_version_grace_and_rollback(monkeypatch):
    pytest.importorskip("torch")
    import json
    from dataclasses import replace
    from datetime import timedelta

    from ai_backend.api import independent_bundle as bundles

    now = AT
    version = "a"

    def read(key, limit):
        ref = {"sha256": "1" * 64, "version": "v"}
        return json.dumps(
            {
                "format": "split-v2",
                "approved": True,
                "version": version,
                "region": "seoul",
                "tenantId": "001",
                "stations": {"sha256": "2" * 64, "day": "2024-02-28"},
                "average": ref,
                "mileage": ref,
                "probe": {"at": AT.isoformat(), "stationId": "s", "expected": "none"},
            }
        ).encode()

    monkeypatch.setattr(
        bundles, "load_release", lambda *a, **kw: replace(runtime(), version=version)
    )
    monkeypatch.setattr(bundles, "_preserves_coverage", lambda *args: True)
    resolver = bundles.BundleResolver(read, clock=lambda: now, split=True)
    assert resolver("001").version == "a"
    version = "b"
    now += timedelta(minutes=10)
    assert resolver("001").version == "b"
    now += timedelta(minutes=9, seconds=59)
    assert resolver.select("001", "a").version == "a"
    now += timedelta(seconds=1)
    assert resolver.select("001", "a").version == "b"
    version = "a"
    now += timedelta(minutes=10)
    assert resolver.select("001", "b").version == "a"


def test_parallel_failure_isolation(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ai_backend.inference import split

    started = Event()
    release = Event()

    def unavailable(*_):
        started.set()
        release.wait(timeout=15)
        raise RuntimeError("do not expose")

    monkeypatch.setattr(split, "forecast_results", unavailable)
    with ThreadPoolExecutor(max_workers=6) as pool:
        blocked = pool.submit(client.post, ROOT + "forecast", json=payload())
        try:
            assert started.wait(timeout=10)
            jobs = [
                pool.submit(
                    client.post,
                    ROOT.replace("001", tenant) + kind,
                    headers=headers(tenant),
                    json=payload(kind, tenant),
                )
                for tenant in ("001", "002")
                for kind in ("mileage", "truck")
            ]
            for job in jobs:
                assert job.result(timeout=10).status_code == 200
        finally:
            release.set()
        response = blocked.result()
        assert response.status_code == 500
        assert response.json() == {"detail": "INFERENCE_ERROR"}
    monkeypatch.undo()
    assert client.post(ROOT + "forecast", json=payload()).status_code == 200


def test_targets_reuse_plan(client):
    p = payload("truck")
    plan = client.post(ROOT + "truck", json=p).json()["stations"][0]["truckPlan"]
    assert plan["planId"]
    from datetime import timedelta

    at = AT + timedelta(minutes=10)
    p = payload("truck", seq=2, at=at, targets=True)
    p["centers"][0]["currentPlan"] = {
        "planId": plan["planId"],
        "validFrom": plan["planFrom"],
        "validUntil": plan["planUntil"],
        "stations": [
            {
                "stationId": "service-1",
                **{k: v for k, v in plan.items() if k.endswith("Inventory")},
            }
        ],
    }
    with TestClient(
        create_split_app(deployed, clock=lambda: at), headers=headers()
    ) as updated:
        row = updated.post(ROOT + "truck", json=p).json()["stations"][0]
        assert "truckPlan" not in row
        assert row["truck"]["value"]["planId"] == plan["planId"]


def test_openapi_and_examples(client):
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "docs" / "inference"
    assert client.app.openapi() == json.loads(
        (folder / "openapi-split.json").read_text(encoding="utf8")
    )
    for example in json.loads(
        (folder / "examples-split.json").read_text(encoding="utf8")
    ):
        response = client.post(
            example["path"],
            json=example["request"],
            headers=headers(example["request"]["tenantId"]),
        )
        assert response.status_code == 200, response.text
        assert response.json() == example["response"]


@pytest.mark.parametrize("kind", ["forecast", "mileage", "truck"])
@pytest.mark.parametrize("reason", ["STATION_NOT_FOUND", "CAPACITY_MISMATCH", None])
def test_center_collision_only_for_participating_stations(configured, kind, reason):
    from dataclasses import replace

    from ai_backend.api.independent_input import StationRef

    rt = deployed("001")
    refs = dict(rt.stations)
    if reason != "STATION_NOT_FOUND":
        refs["other"] = StationRef("102", "center", 10)
    rt = replace(rt, stations=refs, center_map={"center": "trained"})
    p = payload(kind)
    p["stations"].append(
        {
            **p["stations"][0],
            "stationId": "other",
            "centerId": "trained",
            "capacity": 12 if reason == "CAPACITY_MISMATCH" else 10,
        }
    )
    if kind == "truck":
        p["centers"].append({"centerId": "trained", "operationsAvailable": False})
    with TestClient(
        create_split_app(lambda _: rt, clock=lambda: AT), headers=headers()
    ) as c:
        response = c.post(ROOT + kind, json=p)
    if reason is None:
        assert response.status_code == 422
        return
    assert response.status_code == 200, response.text
    good, held = response.json()["stations"]
    assert good["centerId"] == "center" and good[kind]["available"]
    assert held[kind]["reason"] == reason and not held[kind]["available"]


@pytest.mark.parametrize(
    "case",
    [
        "expired",
        "matched",
        "unknown",
        "rental10",
        "rental30",
        "rental60",
        "return10",
        "return30",
        "return60",
        "mismatch30and60",
        "observed_zero",
    ],
)
def test_t4_isolates_bad_history_from_forecasts_and_neighbors(configured, case):
    from dataclasses import replace
    from unittest.mock import Mock

    import numpy as np
    import pyarrow as pa

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.api.independent_artifacts import _Forecast
    from ai_backend.api.independent_input import StationRef
    from ai_backend.inference.split_features import LiveColumns

    p = payload()
    p["stations"][0].update(rentals=[0, 0, 0], returns=[0, 0, 0])
    other = dict(
        p["stations"][0], stationId="other", rentals=[1, 2, 3], returns=[1, 2, 3]
    )
    history = [[1, 1], [0, 0], [0, 0], [1, 1], [0, 0], [1, 1]]
    # 대여·반납 한 방향의 누적값 한 개만 다르도록 한다.
    if case.startswith(("rental", "return")):
        counts = other["rentals" if case.startswith("rental") else "returns"]
        counts[{"10": 0, "30": 1, "60": 2}[case[-2:]]] += 1
    elif case == "observed_zero":
        other["rentals"][0] = 0
    elif case == "unknown":
        other["rentals"] = [None, 2, None]
    elif case == "mismatch30and60":
        other["rentals"] = [1, 1, 1]
        history[0][0], history[3][0] = 0, 8
    if case == "expired":
        other["snapshotAt"] = "2024-02-29T07:48:00+09:00"
    p["stations"].append(other)
    model = _Forecast.__new__(_Forecast)
    model.rows = {AT: {"101": 0, "102": 1}}
    model.dynamic = LiveColumns(
        "seoul",
        [
            "recorded_slots_10m",
            "nd_sd_rental_sum_10m",
            "nd_sd_rental_sum_60m",
            "nd_sd_return_sum_30m",
            "sd_return_sum_60m",
            "nd_sd_active_neighbors_60m",
            "nd_sd_mapped_neighbors",
        ],
        {"sd": {"both": {"101": ["102"]}}},
        pa.table({"usageHistory": [[[0, 0]] * 6, history]}),
    )
    model.data = np.zeros((2, 7))
    model.models = [Mock() for _ in range(6)]
    for booster in model.models:
        booster.predict.side_effect = lambda data, **_: np.ones(len(data))
    rt = deployed("001")
    rt = replace(
        rt,
        forecast=model,
        stations={**rt.stations, "other": StationRef("102", "center", 10)},
    )
    with TestClient(
        create_split_app(lambda _: rt, clock=lambda: AT), headers=headers()
    ) as c:
        response = c.post(ROOT + "forecast", json=p)
    assert response.status_code == 200, response.text
    good, second = response.json()["stations"]
    assert good["forecast"]["available"]
    data = model.models[0].predict.call_args.args[0]
    assert data[0, 6] == 1
    if case in ("matched", "unknown"):
        assert second["forecast"]["available"]
        assert data.shape == (2, 7)
        assert data[0].tolist() == [0, 1, 3, 2, 3, 1, 1]
    else:
        assert data.shape == (1, 7)
        assert np.isnan(data[0, 1:5]).all() and data[0, 5] == 0
        assert second["forecast"]["reason"] == (
            "INVENTORY_UNAVAILABLE" if case == "expired" else "FORECAST_UNAVAILABLE"
        )
