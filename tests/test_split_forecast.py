"""분리 API 모델 C의 학습 사본과 CPU 복원 결과를 대조한다."""

import json
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_inference_package import (
    _forecast_candidate,
    digest,
    other_forecast_candidate,
    write_record,
)
from test_split_api import AT

pytest.importorskip("gymnasium")
pytest.importorskip("torch")
from ai_backend.api.independent_artifacts import Ref, _Forecast
from ai_backend.inference.artifacts import LIVE_FORMAT
from ai_backend.inference.package import build_package
from ai_backend.inference.split_forecast import TARGETS, encode_static
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState, Usage
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.model_artifacts import write_model


def load(root, path, region="daejeon"):
    ref = Ref(version=path.name, sha256=digest(path / "manifest.json"))
    release = SimpleNamespace(
        region=region, forecast=ref, format="split-v2", probe=SimpleNamespace(at=AT)
    )
    return _Forecast(
        lambda k, limit: (root / k).read_bytes(),
        release,
        {"ST0003", "ST0004", "101", "3"},
    )


@pytest.mark.parametrize("algorithm", ["random_forest", "xgboost", "catboost"])
def test_split_restores_six_targets(tmp_path, algorithm):
    import xgboost

    source, model, x = other_forecast_candidate(tmp_path, algorithm)
    table = pa.table(
        {
            "sourceStationId": ["ST0003", "ST0004"],
            "predictionAt": [AT] * 2,
            "availableAt": [AT - timedelta(minutes=3)] * 2,
            "slot": [0, 9],
        }
    ).replace_schema_metadata(
        {"region": "daejeon", "run_id": "run-02", "local_only": "false"}
    )
    features = tmp_path / "rows.parquet"
    pq.write_table(table, features)
    path = build_package(
        source, tmp_path, "daejeon", "forecast", "v02", split_features=features
    )
    assert json.loads((path / "manifest.json").read_bytes())["format"] == LIVE_FORMAT
    forecast = load(tmp_path, path)
    sample = x[[0, 9]]
    if algorithm == "xgboost":
        sample = xgboost.DMatrix(sample, feature_names=["slot"], nthread=1)
    expected = np.repeat(model.predict(sample)[:, None], 6, axis=1)
    np.testing.assert_allclose(
        forecast.predictor.predict(forecast.data, [1, 0]), expected[::-1]
    )
    (path / "COMPLETE").write_bytes(b"a" * 64)
    with pytest.raises(ValueError, match="완료 표시"):
        load(tmp_path, path)


@pytest.mark.parametrize("algorithm", ["catboost", "xgboost", "random_forest"])
def test_original_category_values_survive_export(tmp_path, algorithm):
    import catboost
    import pandas as pd
    import sklearn
    import xgboost
    from sklearn.ensemble import RandomForestRegressor

    source = tmp_path / "source"
    source.mkdir()
    columns = ["station_no"]
    # 학습 사전과 운영 요청의 행 순서를 의도적으로 뒤집는다.
    stations = ["ST0003", "ST0004"]
    record = {
        "run_id": "original",
        "profile": "basic",
        "local_only": False,
        "region": "daejeon",
        "algorithm": algorithm,
        "max_minutes": 120,
        "feature_columns": columns,
        "categorical": columns,
        "models": {},
        "model_sha256": {},
    }
    y = np.array([2.0, 12.0] * 20)
    if algorithm == "catboost":
        suffix = "cbm"
        labels = ["v" + key.encode().hex().upper() for key in stations]
        data = pd.DataFrame({"station_no": labels * 20})
        model = catboost.CatBoostRegressor(
            iterations=5,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
            cat_features=columns,
            metadata={
                "moduta.category_encoding": "utf8_hex_v1",
                "moduta.category_missing_token": "m",
            },
        ).fit(data, y)
        record.update(category_missing_token="m", category_encoding="utf8_hex_v1")
    elif algorithm == "xgboost":
        suffix = "ubj"
        frame = pd.DataFrame(
            {"station_no": pd.Categorical(stations * 20, categories=stations)}
        )
        data = xgboost.DMatrix(frame, label=y, enable_categorical=True, nthread=1)
        model = xgboost.train({"nthread": 1}, data, num_boost_round=3)
        record.update(
            category_values={"station_no": stations},
            training_settings={},
            xgboost_version=xgboost.__version__,
        )
    else:
        suffix = "skops"
        data = np.array([[0.0], [1.0]] * 20)
        model = RandomForestRegressor(n_estimators=2, random_state=42).fit(data, y)
        record.update(
            category_values={"station_no": stations},
            random_forest_version=sklearn.__version__,
        )
    for target in TARGETS:
        file = source / f"{target}.{suffix}"
        write_model(file, model, target, record)
        record["models"][target] = file.name
        record["model_sha256"][target] = digest(file)
    (source / "manifest.json").write_text(json.dumps(record))
    table = pa.table(
        {
            "sourceStationId": stations[::-1],
            "predictionAt": [AT] * 2,
            "availableAt": [AT - timedelta(minutes=3)] * 2,
            "station_no": stations[::-1],
        }
    ).replace_schema_metadata(
        {"region": "daejeon", "run_id": "original", "local_only": "false"}
    )
    features = tmp_path / "raw.parquet"
    pq.write_table(table, features)
    package = build_package(
        source, tmp_path, "daejeon", "forecast", "city", split_features=features
    )
    restored = load(tmp_path, package)
    expected = model.predict(data)[:2]
    assert expected[0] != expected[1]
    result = restored.predictor.predict(restored.data, [0, 1])
    np.testing.assert_allclose(result, np.repeat(expected[::-1, None], 6, axis=1))

    # 행 순서 변경과 달리 번호 열만 뒤집은 자료는 게시와 서버 복원 양쪽에서 거절한다.
    swapped = table.set_column(
        table.column_names.index("station_no"), "station_no", pa.array(stations)
    )
    pq.write_table(swapped, features)
    with pytest.raises(ValueError, match="sourceStationId.*station_no"):
        build_package(
            source, tmp_path, "daejeon", "forecast", "swapped", split_features=features
        )
    assert not (package.parent / "swapped").exists()

    pq.write_table(swapped, package / "features.parquet")
    manifest = json.loads((package / "manifest.json").read_bytes())
    manifest["sha256"]["features.parquet"] = digest(package / "features.parquet")
    write_record(package, manifest)
    (package / "COMPLETE").write_bytes(digest(package / "manifest.json").encode())
    with pytest.raises(ValueError, match="sourceStationId.*station_no"):
        load(tmp_path, package)


@pytest.mark.parametrize(
    ("region", "key", "number", "valid"),
    [
        ("seoul", "101", "0101", True),
        ("seoul", "101", "102", False),
        ("seoul", "0", "0", False),
        ("seoul", "101", None, False),
        ("daejeon", "ST0003", "ST3", False),
        ("daejeon", "003", "003", False),
    ],
)
def test_station_number_uses_regional_csv_rules(region, key, number, valid):
    meta = {"region": region, "run_id": "original", "local_only": "false"}
    table = pa.table(
        {
            "sourceStationId": [key],
            "station_no": [number],
            "predictionAt": [AT],
            "availableAt": [AT - timedelta(minutes=3)],
        }
    ).replace_schema_metadata(meta)
    manifest = dict(
        meta,
        algorithm="lightgbm",
        feature_columns=["station_no"],
        category_values={"station_no": ["101", "0101"]},
    )
    dynamic = SimpleNamespace(selected={}, history=None)
    if valid:
        # 지역 번호 비교가 학습 사전의 원본 범주를 바꾸면 안 된다.
        assert encode_static(table, manifest, dynamic)["station_no"].to_pylist() == [1]
    else:
        with pytest.raises(ValueError, match="sourceStationId.*station_no"):
            encode_static(table, manifest, dynamic)


@pytest.mark.parametrize(
    "problem", [None, "local", "run", "late", "duplicate", "extra"]
)
def test_live_inputs_checked_before_publication(tmp_path, problem):
    source, _ = _forecast_candidate(tmp_path, "sd_rental_sum_30m")
    path = tmp_path / "rows.parquet"
    neighbors = tmp_path / "neighbors.json"
    neighbors.write_text('{"sd":{"both":{"101":[]}}}')
    metadata = {
        "region": "seoul",
        "run_id": "wrong" if problem == "run" else "run-01",
        "local_only": "true" if problem == "local" else "false",
    }
    data = {
        "sourceStationId": ["101"],
        "predictionAt": [AT],
        "availableAt": [AT - timedelta(minutes=2 if problem == "late" else 3)],
        "station_no": ["101"],
    }
    if problem == "extra":
        data["target"] = [1]
    table = pa.table(data).replace_schema_metadata(metadata)
    if problem == "duplicate":
        table = pa.concat_tables([table, table])
    pq.write_table(table, path)

    def build():
        return build_package(
            source,
            tmp_path,
            "seoul",
            "forecast",
            "v03",
            split_features=path,
            neighbors=neighbors,
        )

    if problem:
        with pytest.raises(ValueError):
            build()
        assert not (tmp_path / "models/seoul/forecast/v03").exists()
        return
    model = load(tmp_path, build(), "seoul")
    assert model.predictor.static["station_no"].to_pylist() == [1]
    assert model.dynamic.selected == {"sd_rental_sum_30m": 0}


def test_mixed_features_follow_station_and_live_neighbor_usage(tmp_path):
    # 각 대여소에서 이웃 실적 두 값을 모두 학습해 어느 한 열만으로는 정답을 맞힐 수 없다.
    inputs = np.array([[0, 0], [8, 0], [0, 1], [8, 1]], dtype=float)
    x = np.repeat(inputs, 40, axis=0)
    source, record = _forecast_candidate(
        tmp_path, "sd_rental_sum_30m", training=(x, x[:, 0] + 20 * x[:, 1])
    )
    expected = np.column_stack(
        [
            load_lightgbm_model(source / record["models"][target]).predict(
                inputs, num_threads=1
            )
            for target in TARGETS
        ]
    )
    assert len(np.unique(expected[:, 0])) == 4
    by_features = dict(zip(map(tuple, inputs), expected, strict=True))

    # 피처 파일은 요청 순서의 역순이다. 학습 사전에서 003은 0, 101은 1이다.
    rows = pa.table(
        {
            "sourceStationId": ["101", "3"],
            "predictionAt": [AT] * 2,
            "availableAt": [AT - timedelta(minutes=3)] * 2,
            "station_no": ["101", "003"],
        }
    ).replace_schema_metadata(
        {"region": "seoul", "run_id": "run-01", "local_only": "false"}
    )
    path = tmp_path / "rows.parquet"
    pq.write_table(rows, path)
    neighbors = tmp_path / "neighbors.json"
    neighbors.write_text('{"sd":{"both":{"3":["101"],"101":["3"]}}}')
    package = build_package(
        source,
        tmp_path,
        "seoul",
        "forecast",
        "mixed",
        split_features=path,
        neighbors=neighbors,
    )
    restored = load(tmp_path, package, "seoul")

    # 실적을 바꾸면 각 지점의 동적 열에는 상대 대여소의 실적이 들어간다.
    for a, b in [(8, 0), (0, 8)]:
        snapshot = NetworkSnapshot(
            AT,
            (
                StationState("3", None, 20, 3, True, recent_30m=Usage(a, 0)),
                StationState("101", None, 20, 3, True, recent_30m=Usage(b, 0)),
            ),
        )
        forecasts = restored.predict(snapshot, full_plan=True)
        for key, features in (("3", (b, 0)), ("101", (a, 1))):
            f = forecasts[key]
            actual = [
                value
                for demand in (f.first_30m, f.next_30m, f.last_60m)
                for value in (demand.rentals, demand.returns)
            ]
            np.testing.assert_allclose(actual, by_features[features])
