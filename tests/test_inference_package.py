"""운영 모델 후보 생성. 실제 운영 모델이나 S3를 사용하지 않는다."""

import json
import sys
from hashlib import sha256

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pytest

from ai_backend.inference.artifacts import Reference, load_component
from ai_backend.inference.features import ForecastBatch
from ai_backend.inference.forecast import predict_intervals
from ai_backend.inference.package import build_package, main
from ai_backend.rebalancing.contracts import Demand, StationForecast
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.prediction_horizons import PredictionHorizon


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_record(folder, record):
    (folder / "manifest.json").write_text(json.dumps(record), encoding="utf-8")


def check_files(folder):
    manifest = folder / "manifest.json"
    assert digest(manifest) == (folder / "COMPLETE").read_text()
    record = json.loads(manifest.read_bytes())
    assert {file.name for file in folder.iterdir()} == {
        "manifest.json",
        "COMPLETE",
        *record["sha256"],
    }
    for name, expected in record["sha256"].items():
        assert digest(folder / name) == expected
    return record


def reload_package(root, folder, kind):
    record = check_files(folder)
    ref = Reference(version=folder.name, sha256=digest(folder / "manifest.json"))

    def read(key, limit):
        data = (root / key).read_bytes()
        assert len(data) <= limit
        return data

    return load_component(read, record["region"], kind, ref)


@pytest.fixture
def forecast(tmp_path):
    return _forecast_candidate(tmp_path, "slot_10min")


def _forecast_candidate(tmp_path, column, *, training=None):
    folder = tmp_path / "후보" / "artifacts"
    folder.mkdir(parents=True)
    record = {
        "run_id": "run-01",
        "operator_name": "private",
        "local_only": False,
        "region": "seoul",
        "profile": "basic",
        "algorithm": "lightgbm",
        "feature_columns": [column, "station_no"],
        "categorical": ["station_no"],
        "category_values": {"station_no": ["003", "101"]},
        "max_minutes": 120,
        "models": {},
        "model_sha256": {},
    }
    if training is None:
        training = np.arange(20, dtype=float).reshape(10, 2), np.zeros(10)
    features, labels = training
    for i, target in enumerate(PredictionHorizon(120).targets):
        data = lgb.Dataset(
            features,
            label=labels + i + 1,
            feature_name=record["feature_columns"],
        )
        model = lgb.train(
            {"objective": "regression", "num_threads": 1, "verbose": -1},
            data,
            num_boost_round=1,
        )
        file = folder / f"original-{i}.txt"
        file.write_bytes(model.model_to_string().encode())
        record["models"][target] = file.name
        record["model_sha256"][target] = digest(file)
    write_record(folder, record)
    (folder / "metrics.json").write_text("{}")
    return folder, record


def test_export_forecast(tmp_path, forecast):
    folder, record = forecast
    out = tmp_path / "배포"
    path = build_package(folder.parent, out, "seoul", "forecast", "v01")
    assert path == out / "models/seoul/forecast/v01"
    saved = check_files(path)
    assert "operator_name" not in saved and "approved" not in saved
    assert saved["source_manifest_sha256"] == digest(folder / "manifest.json")
    assert saved["category_values"] == record["category_values"]
    assert saved["feature_columns"] == record["feature_columns"]
    assert saved["prediction_intervals"] == [[0, 30], [30, 60], [60, 120]]
    assert len(saved["sha256"]) == 6
    restored = reload_package(out, path, "forecast")
    batch = ForecastBatch(
        ("101",), pa.record_batch({"slot_10min": [48.0], "station_no": [1.0]}), {}, None
    )
    assert predict_intervals(restored, batch) == {
        "101": StationForecast(Demand(1, 2), Demand(3, 4), Demand(5, 6))
    }
    sample = np.array([[48.0, 1.0]])
    for target in saved["models"]:
        old = load_lightgbm_model(folder / record["models"][target])
        new = restored.models[target]
        np.testing.assert_array_equal(
            old.predict(sample, num_threads=1), new.predict(sample, num_threads=1)
        )
    with pytest.raises(FileExistsError):
        build_package(folder, out, "seoul", "forecast", "v01")
    assert check_files(path) == saved


@pytest.mark.parametrize(
    "problem",
    [
        "local",
        "inherited",
        "region",
        "missing",
        "damaged",
        "order",
        "categories",
        "version",
    ],
)
def test_reject_forecast(tmp_path, forecast, problem):
    folder, record = forecast
    version = "v01"
    match problem:
        case "local":
            record["local_only"] = True
        case "inherited":
            record["tuning_origin"] = {"local_only": True}
        case "region":
            record["region"] = "daejeon"
        case "missing":
            record["model_sha256"].popitem()
        case "damaged":
            (folder / "original-5.txt").write_bytes(b"damaged")
        case "order":
            record["feature_columns"].reverse()
        case "categories":
            record["category_values"] = {}
        case "version":
            version = "../v"
    write_record(folder, record)
    with pytest.raises(ValueError):
        build_package(folder, tmp_path, "seoul", "forecast", version)
    assert not list((tmp_path / "models").rglob("*.*"))


@pytest.mark.parametrize("algorithm", ["random_forest", "xgboost", "catboost"])
def test_other_forecast_formats(tmp_path, algorithm):
    import xgboost

    source, model, x = other_forecast_candidate(tmp_path, algorithm)
    path = build_package(source, tmp_path, "daejeon", "forecast", "v02")
    restored = reload_package(tmp_path, path, "forecast")
    saved = restored.manifest
    assert saved["algorithm"] == algorithm
    assert len(saved["sha256"]) == 6
    batch = ForecastBatch(
        ("ST0003", "ST0004"), pa.record_batch({"slot": [0.0, 9.0]}), {}, None
    )
    sample = x[[0, 9]]
    if algorithm == "xgboost":
        sample = xgboost.DMatrix(sample, feature_names=["slot"], nthread=1)
    result = predict_intervals(restored, batch)
    for key, expected in zip(batch.station_numbers, model.predict(sample), strict=True):
        demand = Demand(float(expected), float(expected))
        assert result[key] == StationForecast(demand, demand, demand)


def other_forecast_candidate(tmp_path, algorithm, column="slot"):
    import catboost
    import sklearn
    import xgboost
    from sklearn.ensemble import RandomForestRegressor

    from ai_backend.training.model_artifacts import write_model

    source = tmp_path / "training"
    source.mkdir()
    record = {
        "run_id": "run-02",
        "profile": "basic",
        "local_only": False,
        "region": "daejeon",
        "feature_columns": [column],
        "categorical": [],
        "max_minutes": 120,
        "algorithm": algorithm,
        "models": {},
        "model_sha256": {},
    }
    x = np.arange(10, dtype=float).reshape(10, 1)
    y = x[:, 0]
    if algorithm == "random_forest":
        suffix = "skops"
        model = RandomForestRegressor(n_estimators=1, random_state=42).fit(x, y)
        record.update(random_forest_version=sklearn.__version__, category_values={})
    elif algorithm == "xgboost":
        suffix = "ubj"
        matrix = xgboost.DMatrix(x, label=y, feature_names=[column], nthread=1)
        model = xgboost.train({"nthread": 1}, matrix, num_boost_round=1)
        record.update(
            xgboost_version=xgboost.__version__,
            category_values={},
            training_settings={},
        )
    else:
        suffix = "cbm"
        model = catboost.CatBoostRegressor(
            iterations=1, thread_count=1, verbose=False, allow_writing_files=False
        )
        model.fit(catboost.Pool(x, y, feature_names=[column]))
    for target in PredictionHorizon(120).targets:
        path = source / f"{target}.{suffix}"
        write_model(path, model, target, record)
        record["models"][target] = path.name
        record["model_sha256"][target] = digest(path)
    write_record(source, record)
    return source, model, x


@pytest.fixture
def mileage(tmp_path):
    torch = pytest.importorskip("torch")
    from ai_backend.inference.package_e0a import execution_schema, policy_schema

    folder = tmp_path / "step-000000144"
    folder.mkdir()
    state = {
        "mean": torch.zeros(26),
        "scale": torch.ones(26),
        "valid_count": torch.ones(26, dtype=torch.long),
        "reward_scale": torch.ones(()),
        "city_mean": torch.zeros(0),
        "city_scale": torch.ones(0),
        "city_count": torch.zeros(0, dtype=torch.long),
    }
    stats = {name: value.tolist() for name, value in state.items()}
    for name, layer in {
        "encoder": torch.nn.Sequential(torch.nn.Linear(26, 128)),
        "actor": torch.nn.Sequential(
            torch.nn.Linear(256, 128), torch.nn.Tanh(), torch.nn.Linear(128, 5)
        ),
        "critic": torch.nn.Sequential(
            torch.nn.Linear(27, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 1),
        ),
    }.items():
        state.update(layer.state_dict(prefix=name + "."))
    torch.save(state, folder / "policy.pt")
    (folder / "resume.pt").write_bytes(b"private")
    record = {
        "schema": 2,
        "local_only": False,
        "steps": 144,
        "spec": {
            "region": "daejeon",
            "purpose": "main",
            "policy": policy_schema(["ST0003"], ["c"]),
            "execution": execution_schema("daejeon", "historical"),
            "experiment": {"lead_minutes": 2},
            "predictor_version": "historical",
            "holidays": [],
            "independent": {
                "region": "daejeon",
                "preflight_sha256": "1" * 64,
                "input_sha256": "2" * 64,
            },
            "inputs": {"days": {"2026-01-01": {"path": "private"}}},
        },
        "normalization": stats,
        "sha256": {name: digest(folder / name) for name in ("policy.pt", "resume.pt")},
    }
    write_record(folder, record)
    return folder, record


def test_mileage_export(tmp_path, mileage, monkeypatch, capsys):
    folder, record = mileage
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package",
            "--source",
            str(folder),
            "--output-dir",
            str(tmp_path),
            "--region",
            "daejeon",
            "--kind",
            "mileage",
            "--version",
            "e01",
        ],
    )
    main()
    path = tmp_path / "models/daejeon/policy/mileage/e01"
    assert digest(path / "manifest.json") in capsys.readouterr().out
    saved = check_files(path)
    assert saved["sha256"] == {"policy.pt": record["sha256"]["policy.pt"]}
    assert saved["normalization"] == record["normalization"]
    assert len(saved["spec"]["policy"]["columns"]) == 26
    assert saved["spec"]["policy"]["actions_per_station"] == 5
    assert "private" not in json.dumps(saved)
    restored = reload_package(tmp_path, path, "mileage")
    assert restored.models["actor.2.weight"].shape == (5, 128)
    assert restored.models["scale"].tolist() == saved["normalization"]["scale"]
    (path / "policy.pt").write_bytes(b"damaged")
    ref = restored.ref
    with pytest.raises(ValueError, match="체크섬"):
        load_component(
            lambda key, limit: (tmp_path / key).read_bytes(), "daejeon", "mileage", ref
        )


def test_complete_release_recovery(tmp_path, forecast, mileage):
    from datetime import datetime

    from ai_backend.api.main import ServiceUnavailable
    from ai_backend.inference.releases import RegionalModels

    folder, record = forecast
    record["region"] = "daejeon"
    write_record(folder, record)
    release = {
        "version": "r1",
        "approved": True,
        "validFrom": "2027-01-09T08:00:00+09:00",
        "validUntil": "2027-01-09T09:00:00+09:00",
    }
    for kind, source in (("forecast", folder), ("mileage", mileage[0])):
        path = build_package(source, tmp_path, "daejeon", kind, "v1")
        release[kind] = {"version": "v1", "sha256": digest(path / "manifest.json")}
    prefix = tmp_path / "models/daejeon"
    write = prefix / "active.json"
    write.write_text(
        json.dumps(
            {
                "format": "inference-v1",
                "tenantId": "002",
                "region": "daejeon",
                "releases": [release],
            }
        )
    )
    at = datetime.fromisoformat(release["validFrom"])
    store = RegionalModels("002")
    marker = prefix / "policy/mileage/v1/COMPLETE"
    original = marker.read_bytes()
    marker.write_bytes(b"0" * 64)

    def read(key, limit):
        return (tmp_path / key).read_bytes()

    assert not store.refresh(read)
    with pytest.raises(ServiceUnavailable):
        store.select(at)
    marker.write_bytes(original)
    assert store.refresh(read)
    bundle = store.select(at)
    assert len(bundle.forecast.models) == 6
    assert bundle.mileage.models["actor.2.weight"].shape == (5, 128)
    write.write_bytes(b"partial")
    assert not store.refresh(read)
    assert store.select(at) is bundle


def test_unsupported_candidate_keeps_ready_forecast(
    tmp_path, forecast, mileage, monkeypatch
):
    from contextlib import asynccontextmanager
    from datetime import datetime

    from fastapi.testclient import TestClient
    from test_inference_server import SAMPLES, TOKENS, URL, headers

    from ai_backend.inference import releases
    from ai_backend.inference.server import create_server
    from ai_backend.inference.stations import parse_table

    store = releases.RegionalModels("002")
    body = {**SAMPLES["full"]["request"], "tenantId": "002"}
    at = datetime.fromisoformat(body["baseTime"])
    table = parse_table(
        "002",
        at.date(),
        b"stationId,stationNo,centerId,changedAt\n101,ST0003,C01,2027-01-09T00:00:00+09:00\n",
    )
    monkeypatch.setattr(store.stations, "select", lambda _: table)
    monkeypatch.setattr("ai_backend.inference.health.current_round", lambda: at)
    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test")
    for tenant, token in TOKENS.items():
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant, sha256(token.encode()).hexdigest()
        )

    @asynccontextmanager
    async def open_models(_):
        yield {"daejeon": store}

    monkeypatch.setattr(releases, "open_models", open_models)

    def publish(pair, version, kind="forecast"):
        folder, record = pair
        record["region"] = "daejeon"
        write_record(folder, record)
        path = build_package(folder, tmp_path, "daejeon", kind, version)
        return {"version": version, "sha256": digest(path / "manifest.json")}

    first = {
        "approved": True,
        "version": "r1",
        "centerMap": {"C01": "c"},
        "validFrom": at.replace(hour=7).isoformat(),
        "validUntil": at.replace(hour=9).isoformat(),
        "forecast": publish(forecast, "ok"),
        "mileage": publish(mileage, "e1", "mileage"),
    }
    second = {
        **first,
        "version": "r2",
        "validFrom": at.isoformat(),
        "forecast": publish(_forecast_candidate(tmp_path / "bad", "slot"), "bad"),
    }
    plan = {
        "format": "inference-v1",
        "tenantId": "002",
        "region": "daejeon",
        "releases": [first],
    }

    def read(key, limit):
        if key == "models/daejeon/active.json":
            return json.dumps(plan).encode()
        return (tmp_path / key).read_bytes()

    assert store.refresh(read)
    plan["releases"].append(second)
    # 교체 전 해당 회차를 고정하지 않는다. 구판 선택은 오직 후보 검증 결과여야 한다.
    assert not store.refresh(read)
    with TestClient(create_server()) as client:
        assert client.get("/ready").json()["regions"]["daejeon"] == "ready"
        response = client.post(URL.format("002"), json=body, headers=headers("002"))
        assert response.status_code == 200, response.text
        assert response.json()["forecastVersion"] == "ok"
        assert response.json()["stations"][0]["predictionAvailable"]
    plan["releases"] = [second]
    cold = releases.RegionalModels("002")
    assert not cold.refresh(read)
    with pytest.raises(releases.ServiceUnavailable):
        cold.select(at)


def test_loaded_mileage_actor_matches_original(tmp_path, mileage):
    import torch

    from ai_backend.inference.mileage import _actions

    folder, _ = mileage
    path = build_package(folder, tmp_path, "daejeon", "mileage", "v1")
    component = reload_package(tmp_path, path, "mileage")
    original = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    encoder = torch.nn.Sequential(torch.nn.Linear(26, 128), torch.nn.Tanh())
    actor = torch.nn.Sequential(
        torch.nn.Linear(256, 128), torch.nn.Tanh(), torch.nn.Linear(128, 5)
    )
    for prefix, layer in (("encoder.", encoder), ("actor.", actor)):
        layer.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in original.items()
                if k.startswith(prefix)
            }
        )
    # 정규화가 항등이고 이웃·최근 실적이 모두 유효한 단일 지점.
    rows = np.ones((1, 26), dtype=np.float32)
    features = torch.tensor(rows)
    features[:, 4:10] = features[:, 4:10].log1p()
    with torch.inference_mode():
        encoded = encoder(features)
        expected = actor(torch.cat((encoded, encoded), dim=1)).argmax(dim=1).tolist()
    assert _actions(component, rows, [0]) == expected
    assert _actions(component, rows, [0]) == expected


@pytest.mark.parametrize(
    "problem",
    [
        "local",
        "development",
        "order",
        "scale",
        "hash",
        "complete",
        "weights",
        "region",
        "schema",
    ],
)
def test_reject_mileage(tmp_path, mileage, problem):
    folder, record = mileage
    match problem:
        case "schema":
            record["schema"] = 3
        case "local":
            record["local_only"] = True
        case "development":
            record["spec"]["purpose"] = "development"
        case "region":
            record["spec"]["region"] = "seoul"
        case "weights":
            import torch

            path = folder / "policy.pt"
            state = torch.load(path, weights_only=True)
            state["actor.2.weight"][0, 0] = float("nan")
            torch.save(state, path)
            record["sha256"]["policy.pt"] = digest(path)
        case "order":
            record["spec"]["policy"]["columns"].reverse()
        case "scale":
            record["normalization"]["scale"][0] = 2
        case "hash":
            record["sha256"]["policy.pt"] = "0" * 64
        case "complete":
            (folder / "COMPLETE").write_text("wrong")
    write_record(folder, record)
    with pytest.raises(ValueError):
        build_package(folder, tmp_path, "daejeon", "mileage", "e01")
    assert not (tmp_path / "models/daejeon/policy/mileage/e01").exists()
