"""이미지의 실제 앱 팩토리와 CPU 모델을 사용한 시험."""

import io
import json
from datetime import timedelta
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from test_split_api import AT, headers, payload

pytest.importorskip("gymnasium")
pytest.importorskip("torch")
from ai_backend.inference.split import create_split_app
from ai_backend.inference.split_demo import demo_resolver


def _tokens(monkeypatch):
    for code in ("001", "002"):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + code,
            sha256(headers(code)["X-Internal-Token"].encode()).hexdigest(),
        )


@pytest.mark.parametrize(("tenant", "region"), [("001", "seoul"), ("002", "daejeon")])
def test_partial_station_csv_holds_only_unmapped_rows(tenant, region, monkeypatch):
    from ai_backend.api.independent_bundle import BundleResolver
    from ai_backend.inference.split_demo import demo_files

    _tokens(monkeypatch)
    files = demo_files(tenant, region, AT)
    key = f"models/{region}/active.json"
    pointer = json.loads(files[key])
    day = pointer["stations"]["day"]
    path = f"stations/{tenant}/{day}.csv"
    number = "103" if region == "seoul" else "ST0004"
    files[path] += (
        f"{tenant},unknown,,c,20,36,127,{day}T00:00:00+09:00\n"
        f"{tenant},missing-center,{number},,20,36,127,{day}T00:00:00+09:00\n"
    ).encode()
    pointer["stations"]["sha256"] = sha256(files[path]).hexdigest()
    files[key] = json.dumps(pointer).encode()
    resolver = BundleResolver(lambda k, limit: files[k], clock=lambda: AT, split=True)
    resolver.synthetic = True
    with TestClient(
        create_split_app(resolver, clock=lambda: AT), headers=headers(tenant)
    ) as client:
        for kind in ("forecast", "mileage", "truck"):
            data = sample(tenant, kind)
            for name in ("unknown", "missing-center"):
                data["stations"].append(dict(data["stations"][0], stationId=name))
            response = client.post(f"/api/v2/tenants/{tenant}/{kind}", json=data)
            assert response.status_code == 200, response.text
            good, *held = response.json()["stations"]
            assert good[kind]["available"]
            assert [r[kind]["reason"] for r in held] == ["STATION_NOT_FOUND"] * 2


def _support_second_station(files, root, number):
    """기존 묶음만 두 지점의 정책·평균·예측을 갖추고 검산은 첫 지점으로 유지한다."""

    def put(path, content):
        files[path] = content
        return sha256(content).hexdigest()

    def extend(path):
        first = pq.read_table(io.BytesIO(files[path]))
        second = first.set_column(
            first.schema.get_field_index("sourceStationId"),
            "sourceStationId",
            pa.array([number] * first.num_rows),
        )
        buf = io.BytesIO()
        pq.write_table(pa.concat_tables([first, second]), buf)
        return put(path, buf.getvalue())

    key = root + "/active.json"
    pointer = json.loads(files[key])
    pointer["average"]["sha256"] = extend(root + "/forecast/a/average.parquet")
    for kind, folder in (
        ("forecast", "/forecast/c/"),
        ("mileage", "/policy/mileage/e/"),
    ):
        path = root + folder + "manifest.json"
        manifest = json.loads(files[path])
        if kind == "forecast":
            manifest["sha256"]["features.parquet"] = extend(
                root + folder + "features.parquet"
            )
        else:
            manifest["spec"]["policy"]["station_ids"].append(number)
        pointer[kind]["sha256"] = put(path, json.dumps(manifest).encode())
    files[key] = json.dumps(pointer).encode()


@pytest.mark.parametrize(
    ("tenant", "region", "number", "daily"),
    [("001", "seoul", "102", False), ("002", "daejeon", "ST0004", True)],
)
def test_rotation_preserves_supported_stations(
    tenant, region, number, daily, monkeypatch
):
    from ai_backend.api.independent_bundle import BundleResolver
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.inference.stations import parse_table

    _tokens(monkeypatch)
    files = demo_files(tenant, region, AT)
    root = f"models/{region}"
    key = root + "/active.json"
    pointer = json.loads(files[key])
    day = pointer["stations"]["day"]
    path = f"stations/{tenant}/{day}.csv"
    original_csv = files[path]
    files[path] += (
        f"{tenant},svc-b,{number},center-{tenant},20,36.101,127.1,{day}T00:00:00+09:00\n".encode()
    )
    pointer["stations"]["sha256"] = sha256(files[path]).hexdigest()
    files[key] = json.dumps(pointer).encode()
    candidate = files.copy()
    candidate[key] = json.dumps(dict(pointer, version="reduced")).encode()
    _support_second_station(files, root, number)

    def update(tenant, day, approved):
        return parse_table(tenant, day, files[path].replace(b"svc-b", b"svc-daily"))

    def resolver_for(data):
        resolver = BundleResolver(
            lambda k, limit: data[k],
            clock=lambda: now,
            split=True,
            station_updates=update if daily else None,
        )
        resolver.synthetic = True
        return resolver

    second = "svc-daily" if daily else "svc-b"
    now = AT - timedelta(minutes=10)
    resolver = resolver_for(files)
    old = resolver(tenant)
    assert set(old.stations) == {"svc-" + tenant, second}
    files.update(candidate)
    now = AT
    # 최초 기동은 허용되지만 정상 서비스 중인 두 번째 지점은 잃으면 안 된다.
    cold = resolver_for(files)(tenant)
    assert set(cold.stations) == {"svc-" + tenant}
    assert not cold.missing_at(AT)
    assert resolver(tenant) is old
    with TestClient(
        create_split_app(resolver, clock=lambda: now), headers=headers(tenant)
    ) as client:
        for kind in ("forecast", "mileage", "truck"):
            data = sample(tenant, kind)
            data["stations"][0]["stationId"] = second
            if kind == "truck":
                data["centers"][0]["stations"][0]["stationId"] = second
            response = client.post(f"/api/v2/tenants/{tenant}/{kind}", json=data)
            assert response.status_code == 200, response.text
            assert response.json()["bundleVersion"] == old.version
            assert response.json()["stations"][0][kind]["available"]

    # 기준판에서 실제로 삭제된 지점은 모델의 지원 축소로 보지 않는다.
    if not daily:
        files[path] = original_csv
        pointer = json.loads(files[key])
        pointer["stations"]["sha256"] = sha256(files[path]).hexdigest()
        files[key] = json.dumps(dict(pointer, version="removed")).encode()
        now += timedelta(minutes=10)
        assert resolver(tenant).version == "removed"


def test_split_table_rejects_ambiguous_numbers_but_keeps_unique_station():
    from ai_backend.api.independent_artifacts import split_stations
    from ai_backend.inference.stations import parse_table

    def load(rows):
        data = "stationId,stationNo,centerId,capacity,latitude,longitude,changedAt\n"
        for values in rows:
            data += values + ",20,36,127,2024-02-28T00:00:00+09:00\n"
        table = parse_table("001", AT.date(), data.encode())
        return split_stations(table, AT, {}, {"103"})

    rows = ["a,101,x", "b,0101,y", "c,102,", "d,103,x", "e,,x"]
    stations, _, _, unsupported = load(rows + ["f,104,x"])
    assert list(stations) == ["d"]
    assert unsupported == {"f"}
    with pytest.raises(ValueError, match="서비스 ID"):
        load(rows + ["d,104,y"])
    with pytest.raises(ValueError, match="연결할 수"):
        load(rows[:3])


def demo_client(monkeypatch, *, with_truck=True):
    _tokens(monkeypatch)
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

    files = demo_files("001", "seoul", AT, with_truck=True, with_forecast=False)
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

    files = demo_files("001", "seoul", AT, with_truck=True, with_forecast=False)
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

    files = demo_files("001", "seoul", AT, with_truck=True, with_forecast=False)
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


def test_seoul_split_bundle_loads_history_and_gates_intermediate_round():
    import io

    import torch

    from ai_backend.api.independent_artifacts import Release, load_release
    from ai_backend.inference.split import Stations, TruckRequest, mileage_results
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.inference.split_truck import truck_results
    from ai_backend.rebalancing.gym_env import policy_spec
    from ai_backend.rebalancing.joint_policy import ActionSpace
    from ai_backend.rebalancing.mileage_model import MileageModel
    from ai_backend.rebalancing.observations import SlotLayout
    from ai_backend.rebalancing.policy_checkpoints import _stats
    from ai_backend.rebalancing.version import execution_version

    files = demo_files("001", "seoul", AT, with_truck=True, with_forecast=False)
    active = json.loads(files["models/seoul/active.json"])
    for folder, kind in (("truck/t", "truck"), ("mileage/e", "mileage")):
        root = f"models/seoul/policy/{folder}/"
        record = json.loads(files[root + "manifest.json"])
        spec = record["spec"]
        if kind == "truck":
            spec["dispatch"]["cadence"] = "R4"
            for day in spec["inputs"]["days"].values():
                day["routes"]["cadence"] = "R4"
        else:
            layout = SlotLayout(
                tuple(spec["policy"]["station_ids"]),
                tuple(spec["policy"]["center_ids"]),
            )
            model = MileageModel(layout, state_width=28)
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.actor[-1].bias[3] = 1
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            files[root + "policy.pt"] = buf.getvalue()
            record["sha256"]["policy.pt"] = sha256(buf.getvalue()).hexdigest()
            record["normalization"] = _stats(model)
            spec["policy"] = policy_spec(layout, ActionSpace.MILEAGE, 28)
            spec["execution"] = execution_version(
                "seoul", "main", "historical", "E0-A", history=True
            )
        raw = json.dumps(record).encode()
        files[root + "manifest.json"] = raw
        active[kind]["sha256"] = sha256(raw).hexdigest()
    release = Release.model_validate_json(json.dumps(active))
    bundle = load_release(lambda key, limit: files[key], "001", release, slot=AT)
    req = Stations.model_validate(sample("001", "mileage"))
    assert mileage_results(bundle, req.bind_runtime(bundle))["svc-001"][0] == "E0-A"
    p = sample("001", "truck")
    req = TruckRequest.model_validate(p)
    inputs = req.bind_runtime(bundle)
    assert truck_results(req, bundle, inputs)["svc-001"][0] == "T"
    from dataclasses import replace

    at = AT + timedelta(minutes=10)
    later = replace(inputs, snapshot=replace(inputs.snapshot, at=at))
    result = truck_results(req.model_copy(update={"base_time": at}), bundle, later)[
        "svc-001"
    ]
    assert result[0] == "RULE" and result[2].intervention_percent is None


@pytest.mark.parametrize(("tenant", "region"), [("001", "seoul"), ("002", "daejeon")])
def test_average_only_truck_server_blocks_retrospective_model(tenant, region):
    from ai_backend.api.independent_artifacts import Release, _truck_policy
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.rebalancing.version import check_checkpoint, execution_version

    files = demo_files(tenant, region, AT, with_truck=True, with_forecast=False)
    release = json.loads(files[f"models/{region}/active.json"])
    path = f"models/{region}/policy/truck/t/manifest.json"

    def reader(key, limit):
        return files[key]

    assert callable(
        _truck_policy(reader, Release.model_validate_json(json.dumps(release)))
    )
    record = json.loads(files[path])
    spec = record["spec"]
    model = "model-" + "a" * 64
    spec["predictor_version"] = "model-c:" + model
    spec["model_period_sha256"] = "2" * 64
    spec["execution"] = execution_version(
        region, "main", spec["predictor_version"], "T"
    )
    for day in spec["inputs"]["days"].values():
        day.update(
            forecast_model=model,
            forecast_inference="dynamic-v1",
            profiles_sha256="1" * 64,
        )
    check_checkpoint(record, region, "main")
    files[path] = json.dumps(record).encode()
    release["truck"]["sha256"] = sha256(files[path]).hexdigest()
    with pytest.raises(ValueError, match="트럭 정책 판본"):
        _truck_policy(
            lambda key, limit: files[key],
            Release.model_validate_json(json.dumps(release)),
        )
