"""A13 · 운영 S3 대신 메모리 GET과 임시 폴더로 실행하는 두 지역 CPU 계약."""

import io
import json
import secrets
from datetime import datetime, timedelta
from hashlib import sha256
from unittest.mock import Mock

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from ai_backend.api.independent import create_independent_app
from ai_backend.api.independent_artifacts import TARGETS, Release, load_release
from ai_backend.api.independent_bundle import (
    BundleResolver,
    create_app,
    local_reader,
    s3_reader,
)
from ai_backend.api.independent_input import IndependentRequest
from ai_backend.rebalancing.contracts import PolicyInput
from ai_backend.rebalancing.contracts.independent import MileageView
from ai_backend.rebalancing.fieldops.dispatch_checkpoint import dispatch_record
from ai_backend.rebalancing.fieldops.routing_settings import DEFAULT_DISPATCH
from ai_backend.rebalancing.gym_env import policy_spec
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.mileage_model import MileageModel
from ai_backend.rebalancing.observations import E0A_COLUMNS, SlotLayout
from ai_backend.rebalancing.policy_checkpoints import _stats
from ai_backend.rebalancing.version import CHECKPOINT_SCHEMA, execution_version

AT = datetime.fromisoformat("2025-04-07T08:00:00+09:00")
POINTER = "models/seoul/active.json"
STEP = timedelta(minutes=10)


def _dump(data):
    return json.dumps(data, sort_keys=True).encode()


def _parquet(data, **metadata):
    buf = io.BytesIO()
    pq.write_table(pa.table(data).replace_schema_metadata(metadata), buf)
    return buf.getvalue()


def _calendar_file(day, total=1):
    return _dump(
        {
            "response": {
                "header": {"resultCode": "00"},
                "body": {
                    "pageNo": 1,
                    "totalCount": total,
                    "numOfRows": 100,
                    "items": {"item": [{"locdate": day, "isHoliday": "Y"}]},
                },
            }
        }
    )


def _files(tenant, region):
    items = {}

    def put(key, body):
        items[key] = body
        return sha256(body).hexdigest()

    root = f"models/{region}"
    services = put(
        f"stations/{tenant}/2025-04-01.csv",
        (
            "tenantId,stationId,sourceStationId,centerId,capacity,latitude,longitude,changedAt\n"
            f"{tenant},service-1,0001,c,10,36.1,127.1,2025-04-01T00:00:00+09:00\n"
        ).encode(),
    )
    average = put(
        root + "/forecast/a/average.parquet",
        _parquet(
            {
                "sourceStationId": ["0001"] * 12,
                "isoWeekday": [1] * 12,
                "slot": list(range(48, 60)),
                "rentals": [1] * 12,
                "returns": [0] * 12,
            },
            month="2025-04",
            history_through="2025-03-31",
            region=region,
        ),
    )

    layout = SlotLayout(("0001",), ("c",))
    model = MileageModel(layout, state_width=24)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.actor[-1].bias[3] = 1
    raw = io.BytesIO()
    torch.save(model.state_dict(), raw)
    weights = put(root + "/policy/mileage/e/policy.pt", raw.getvalue())
    days = {
        "2025-01-02": {
            "routes": {
                "routing": DEFAULT_DISPATCH.routing.input_signature(),
                "cadence": DEFAULT_DISPATCH.cadence.value,
            }
        }
    }
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "local_only": False,
        "steps": 144,
        "spec": {
            "region": region,
            "purpose": "main",
            "policy": policy_spec(layout, ActionSpace.MILEAGE, 24),
            "holidays": [],
            "independent": {
                "budget_mode": "uncapped-training",
                "preflight_sha256": "7" * 64,
                "input_sha256": "8" * 64,
                "region": region,
            },
            "predictor_version": "historical",
            "experiment": {"lead_minutes": 2},
            "execution": execution_version(region, "main", "historical", "E0-A"),
            "inputs": {"days": days},
            "dispatch": dispatch_record(days, DEFAULT_DISPATCH),
        },
        "normalization": _stats(model),
        "sha256": {"policy.pt": weights},
    }
    mileage = put(root + "/policy/mileage/e/manifest.json", _dump(manifest))

    folder = root + "/forecast/c/"
    hashes = {}
    for i, target in enumerate(TARGETS):
        training = lgb.Dataset(
            np.arange(10, dtype="float64")[:, None],
            label=np.full(10, i + 1),
            feature_name=["slot"],
        )
        booster = lgb.train(
            {"objective": "regression", "num_threads": 1, "verbose": -1},
            training,
            num_boost_round=1,
        )
        hashes[target + ".txt"] = put(
            folder + target + ".txt", booster.model_to_string().encode()
        )
    hashes["features.parquet"] = put(
        folder + "features.parquet",
        _parquet(
            {
                "sourceStationId": ["0001"],
                "predictionAt": [AT],
                "availableAt": [AT - timedelta(minutes=3)],
                "slot": [48],
            },
            region=region,
            run_id="c",
        ),
    )
    forecast = put(
        folder + "manifest.json",
        _dump(
            {
                "region": region,
                "format": "lightgbm-encoded-120m-v1",
                "run_id": "c",
                "feature_columns": ["slot"],
                "sha256": hashes,
                "local_only": False,
            }
        ),
    )
    calendar = put(root + "/calendar/h/2025.json", _calendar_file(20250101))
    active = {
        "calendars": {"2025": {"version": "h", "sha256": calendar}},
        "format": "independent-v1",
        "approved": True,
        "tenantId": tenant,
        "region": region,
        "version": "v1",
        "stations": {"day": "2025-04-01", "sha256": services},
        "average": {"version": "a", "sha256": average},
        "mileage": {"version": "e", "sha256": mileage},
        "forecast": {"version": "c", "sha256": forecast},
        "probe": {
            "at": AT.isoformat(),
            "stationId": "service-1",
            "expected": "return_100",
        },
    }
    put(root + "/active.json", _dump(active))
    return items


@pytest.fixture(scope="module")
def files():
    return _files("001", "seoul") | _files("002", "daejeon")


def _body(tenant):
    times = {
        "snapshotAt": (AT - timedelta(minutes=4)).isoformat(),
        "receivedAt": (AT - timedelta(minutes=3)).isoformat(),
    }
    return {
        "tenantId": tenant,
        "requestId": "req",
        "policySeq": 1,
        "baseTime": AT.isoformat(),
        "bundleVersion": "v1",
        "planType": "FULL_PLAN",
        "stations": [
            {
                "stationId": "service-1",
                "centerId": "c",
                "capacity": 10,
                "operating": True,
                "normalInventory": 1,
                "rentals": [0, 0, 0],
                "returns": [0, 0, 0],
                **times,
            }
        ],
    }


@pytest.mark.parametrize("tenant,region", [("001", "seoul"), ("002", "daejeon")])
@pytest.mark.parametrize("day,expected", [(1, 1), (2, 0)])
def test_operating_holiday_feature_after_training_year(
    files, tenant, region, day, expected, monkeypatch
):
    fs = files.copy()
    pointer = f"models/{region}/active.json"
    active = json.loads(fs[pointer])
    raw = _calendar_file(20260101)
    fs[f"models/{region}/calendar/h/2026.json"] = raw
    active["calendars"]["2026"] = {"version": "h", "sha256": sha256(raw).hexdigest()}
    fs[pointer] = _dump(active)
    when = AT.replace(year=2026, month=1, day=day)
    resolver = BundleResolver(lambda key, limit: fs[key], clock=lambda: when)
    model = resolver(tenant).mileage
    predict = Mock(wraps=model.predict)
    monkeypatch.setattr(model, "predict", predict)
    body = _body(tenant)
    body["baseTime"] = when.isoformat()
    for row in body["stations"]:
        row["snapshotAt"] = (when - timedelta(minutes=4)).isoformat()
        row["receivedAt"] = (when - timedelta(minutes=3)).isoformat()
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=lambda: when)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as api:
        result = api.post(f"/api/v2/tenants/{tenant}/predict", json=body)
    assert result.status_code == 200, result.text
    assert result.json()["stations"][0]["mileage"]["policy"] == "E0-A"
    city = predict.call_args.args[0]
    assert city.stations[0, E0A_COLUMNS.index("is_holiday")] == expected


@pytest.mark.parametrize(
    "raw", [None, _calendar_file(20250101, 2), _calendar_file(20260101)]
)
def test_missing_or_incomplete_calendar_cannot_replace_ready_bundle(files, raw):
    fs = files.copy()
    now = AT
    resolver = BundleResolver(lambda key, limit: fs[key], clock=lambda: now)
    original = resolver("001")
    active = json.loads(fs[POINTER]) | {"version": "v2"}
    if raw is None:
        del active["calendars"]
    else:
        fs["models/seoul/calendar/h/2025.json"] = raw
        active["calendars"]["2025"]["sha256"] = sha256(raw).hexdigest()
    fs[POINTER] = _dump(active)
    now += STEP
    assert resolver("001") is original


def test_cpu_s3_and_tenants(files):
    client = Mock()

    def get(*, Bucket, Key):
        assert Bucket == "test"
        return {"Body": io.BytesIO(files[Key]), "ContentLength": len(files[Key])}

    client.get_object.side_effect = get
    resolver = BundleResolver(s3_reader("test", client=client), clock=lambda: AT)
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=lambda: AT)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as api:
        assert api.get("/readyz").status_code == 200
        for tenant in ("001", "002"):
            runtime = resolver(tenant)
            assert runtime.mileage.mean.device.type == "cpu"
            assert runtime.stations["service-1"].source_id == "0001"
            url = f"/api/v2/tenants/{tenant}/predict"
            body = _body(tenant)
            inputs = IndependentRequest.model_validate(body).bind(runtime.stations)
            state = PolicyInput(
                inputs.snapshot,
                {},
                region=runtime.region,
                offer_network=runtime.offer_network,
            )
            offline = runtime.mileage.offers(MileageView.from_input(state))["0001"]
            result = api.post(url, json=body)
            assert result.status_code == 200, result.text
            assert api.post(url, json=body).content == result.content
            row = result.json()["stations"][0]
            assert row["mileage"]["policy"] == "E0-A"
            assert (
                row["mileage"]["value"]["returnMileage"] == offline.return_points == 100
            )
            assert (
                row["mileage"]["value"]["rentalMileage"] == offline.rental_points == 0
            )
            assert row["forecast"]["policy"] == "MODEL_C"
            assert row["forecast"]["available"]
            assert row["forecast"]["value"]["120"] == {
                "rental": 9.0,
                "return": 12.0,
                "inventory": 4.0,
            }


@pytest.mark.parametrize(
    "change,status", [("07:57:59", 200), ("07:58:00", 409), ("08:05:00", 409)]
)
def test_late_request_checks_station_changes_against_its_own_cutoff(
    files, change, status
):
    fs = files.copy()
    active = json.loads(fs[POINTER])
    path = "stations/001/2025-04-07.csv"
    fs[path] = fs["stations/001/2025-04-01.csv"].replace(
        b"2025-04-01T00:00:00", f"2025-04-07T{change}".encode()
    )
    active["stations"] = {"day": "2025-04-07", "sha256": sha256(fs[path]).hexdigest()}
    fs[POINTER] = _dump(active)

    def clock():
        return AT + timedelta(minutes=9)

    resolver = BundleResolver(lambda key, limit: fs[key], clock=clock)
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=clock)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as api:
        # 다음 회차 기준으로 이미 읽어 둔 묶음도 요청 기준으로 재검사한다.
        assert resolver("001") is not None
        response = api.post("/api/v2/tenants/001/predict", json=_body("001"))
        assert response.status_code == status
        if status == 409:
            assert response.json()["detail"] == "BUNDLE_MISMATCH"


def test_rollout_boundary_failure_and_restore(files):
    now = AT
    fs = files.copy()
    resolver = BundleResolver(lambda key, limit: fs[key], clock=lambda: now)
    old = resolver("001")
    assert old is not None
    v2 = json.loads(fs[POINTER]) | {"version": "v2"}
    fs[POINTER] = _dump(v2)
    now += timedelta(minutes=7, seconds=59)
    assert resolver("001") is old
    now += timedelta(seconds=1)
    assert resolver("001").version == "v2"
    assert old.version == "v1"
    fs[POINTER] = _dump(v2 | {"version": "v3", "truck": "T"})
    now += STEP
    assert resolver("001").version == "v2"
    assert resolver("002").version == "v1"
    fs[POINTER] = files[POINTER]
    now += STEP
    assert resolver("001").version == "v1"
    fs[POINTER] = _dump(v2 | {"forecast": None})
    now += STEP
    assert resolver("001").version == "v1"


@pytest.mark.parametrize(
    "name",
    [
        "stations/001/2025-04-01.csv",
        "models/seoul/calendar/h/2025.json",
        "models/seoul/forecast/c/features.parquet",
        "models/seoul/forecast/c/return_60_120.txt",
        "models/seoul/forecast/a/average.parquet",
        "models/seoul/policy/mileage/e/manifest.json",
        "models/seoul/policy/mileage/e/policy.pt",
    ],
)
def test_corrupt_candidate_does_not_replace(files, name):
    fs = files.copy()
    now = AT
    resolver = BundleResolver(lambda key, limit: fs[key], clock=lambda: now)
    assert resolver("001").version == "v1"
    fs[name] += b"bad"
    fs[POINTER] = _dump(json.loads(fs[POINTER]) | {"version": "v2"})
    now += STEP
    assert resolver("001").version == "v1"


@pytest.mark.parametrize(
    "field",
    [
        "local_only",
        "region",
        "purpose",
        "columns",
        "normalization",
        "probe",
        "future",
        "missing_dispatch",
        "wrong_cadence",
    ],
)
def test_reject_incompatible_artifacts(files, field):
    fs = files.copy()
    body = json.loads(fs[POINTER])
    path = "models/seoul/policy/mileage/e/manifest.json"
    data = json.loads(fs[path])
    if field == "local_only":
        data["local_only"] = True
    elif field in ("region", "purpose"):
        data["spec"][field] = "invalid"
    elif field == "columns":
        data["spec"]["policy"]["columns"].reverse()
    elif field == "missing_dispatch":
        del data["spec"]["dispatch"]
    elif field == "wrong_cadence":
        data["spec"]["dispatch"]["cadence"] = "R5"
    elif field == "normalization":
        data["normalization"]["scale"][0] = 0
    elif field == "probe":
        body["probe"]["expected"] = "none"
    else:
        directory = "models/seoul/forecast/c/"
        table = _parquet(
            {
                "sourceStationId": ["0001"],
                "predictionAt": [AT],
                "availableAt": [AT - timedelta(minutes=2)],
                "slot": [48],
            },
            region="seoul",
            run_id="c",
        )
        fs[directory + "features.parquet"] = table
        manifest = json.loads(fs[directory + "manifest.json"])
        manifest["sha256"]["features.parquet"] = sha256(table).hexdigest()
        raw = _dump(manifest)
        fs[directory + "manifest.json"] = raw
        body["forecast"]["sha256"] = sha256(raw).hexdigest()
    fs[path] = _dump(data)
    body["mileage"]["sha256"] = sha256(fs[path]).hexdigest()
    with pytest.raises(ValueError):
        load_release(
            lambda key, limit: fs[key],
            "001",
            Release.model_validate_json(_dump(body)),
            slot=AT,
        )


def test_local_smoke_and_missing_service_model(tmp_path, monkeypatch, files):
    for key, value in files.items():
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(value)
    (tmp_path / POINTER).write_bytes(
        _dump(json.loads(files[POINTER]) | {"forecast": None})
    )
    token = secrets.token_hex()
    monkeypatch.delenv("MODUTA_MODEL_BUCKET", raising=False)
    monkeypatch.setenv("MODUTA_BUNDLE_ROOT", str(tmp_path))
    monkeypatch.setenv("MODUTA_INFERENCE_TOKEN", token)
    now = AT
    with TestClient(create_app(clock=lambda: now)) as api:
        assert api.get("/healthz").status_code == 200
        assert api.get("/readyz").status_code == 401
        result = api.get("/readyz", headers={"Authorization": "Bearer " + token})
        assert result.status_code == 503
        assert result.json()["tenants"]["001"]["missing"] == ["forecast"]
        assert result.json()["tenants"]["002"]["ready"]
        now += STEP
        result = api.get("/readyz/002", headers={"Authorization": "Bearer " + token})
        assert result.status_code == 503
        assert "forecast" in result.json()["missing"]
    with pytest.raises(ValueError):
        local_reader(tmp_path)(POINTER, 1)


def test_short_s3_response_is_closed():
    client = Mock()
    stream = io.BytesIO(b"partial")
    client.get_object.return_value = {"Body": stream, "ContentLength": 10}
    with pytest.raises(ValueError):
        s3_reader("test", client=client)("key", 32)
    assert stream.closed


def test_station_version_is_pinned_for_rollback(files):
    active = json.loads(files[POINTER])
    active["stations"]["versionId"] = "before-midday"
    client = Mock()

    def get(*, Bucket, Key, VersionId=None):
        if Key.startswith("stations/"):
            assert VersionId == "before-midday"
        else:
            assert VersionId is None
        return {
            "Body": io.BytesIO(files[Key]),
            "ContentLength": len(files[Key]),
            "VersionId": VersionId,
        }

    client.get_object.side_effect = get
    runtime = load_release(
        s3_reader("test", client=client),
        "001",
        Release.model_validate_json(_dump(active)),
        slot=AT,
    )
    assert runtime.version == "v1"
