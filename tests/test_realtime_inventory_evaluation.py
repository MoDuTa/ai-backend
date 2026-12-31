import json
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import duckdb
import lightgbm
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.collection.sources import KST
from ai_backend.preprocessing.realtime_month import BIKE_SCHEMA
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.realtime_inventory import (
    STOCK,
    evaluate_realtime,
    evaluation_month,
    list_sets,
    publish_inventory,
    read_set,
    score_stock,
)


def write_source(tmp_path: Path, region: str):
    first = datetime(2026, 12, 5, 7, 59, 45, tzinfo=KST)
    path = tmp_path / region / "inventory" / "2026-12.parquet"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "source": "seoul_open_data" if region == "seoul" else "tashu",
            "region": region,
            "station_no": station,
            "collected_at": first + timedelta(minutes=offset),
            "bike_count": count,
        }
        for station, offset, count in (
            ("001", 0, 5),
            ("001", 0, 5),
            ("001", 30, 0),
            ("001", 60, 7),
            # Conflicting same-time observations are dropped rather than guessed.
            ("002", 0, 1),
            ("002", 0, 2),
            ("002", 30, 4),
            ("003", 0, 1),
            ("003", 31, 4),
        )
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=BIKE_SCHEMA), path)
    return path


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_publish_and_score_shared_realtime_inventory(tmp_path, region):
    source = write_source(tmp_path, region)
    drive = tmp_path / "drive"
    drive.mkdir()
    day = date(2026, 12, 5)
    meta = publish_inventory(source, drive, region, day, day)
    assert publish_inventory(source, drive, region, day, day) == meta
    assert list_sets(drive, region) == {meta["id"]: meta}
    assert list_sets(drive, "daejeon" if region == "seoul" else "seoul") == {}
    stock = next(drive.rglob(STOCK))
    assert read_set(stock.parent, region, verify=True)["rows"] == 6

    forecasts = tmp_path / "forecasts.parquet"
    t = datetime(2026, 12, 5, 8, 0)
    pq.write_table(
        pa.table(
            {
                "station_no": ["001", "001"],
                "prediction_at_kst": [t, t + timedelta(minutes=30)],
                "rental_0_30": [6.0, float("nan")],
                "return_0_30": [0.0, 0.0],
                "rental_30_60": [0.0, 0.0],
                "return_30_60": [8.0, 0.0],
            }
        ),
        forecasts,
    )
    with duckdb.connect() as db:
        scores = score_stock(db, stock, forecasts, PredictionHorizon())
    assert scores[0] == {
        "minutes": 30,
        "observed_pairs": 2,
        "scored": 1,
        "coverage": 0.5,
        "mae": 0.0,
        "unchanged_inventory_mae": 5.0,
    }
    assert scores[1]["scored"] == 1
    assert scores[1]["mae"] == 0
    assert scores[1]["unchanged_inventory_mae"] == 2
    with stock.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="체크섬"):
        read_set(stock.parent, region, verify=True)


def test_requires_a_month_after_training_and_tuning():
    model = SimpleNamespace(
        region="daejeon",
        training_months=("2025-06",),
        validation_months=("2025-12",),
        tuning_validation_months=("2026-01",),
    )
    with pytest.raises(ValueError, match="마지막 월"):
        evaluation_month(model, {"region": "daejeon", "start": "2026-01-20"})
    with pytest.raises(ValueError, match="지역"):
        evaluation_month(model, {"region": "seoul", "start": "2026-12-05"})
    assert (
        evaluation_month(model, {"region": "daejeon", "start": "2026-12-05"})
        == "2026-12"
    )


@pytest.mark.parametrize(
    "policy",
    [{}, {"local_only": True}, {"tuning_origin": {"local_only": True}}],
    ids=["shareable", "local-model", "local-study"],
)
def test_reads_and_scores_a_saved_lightgbm_model(tmp_path, monkeypatch, policy):
    from ai_backend import local_job

    monkeypatch.setattr(local_job, "_lock_folder", lambda: tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    day = date(2026, 12, 5)
    meta = publish_inventory(write_source(tmp_path, "seoul"), drive, "seoul", day, day)
    folder = tmp_path / "run-model"
    folder.mkdir()
    columns = ["station_no", "rack_count"]
    models = {}
    for target, amount in zip(PredictionHorizon(30).targets, (3.0, 1.0), strict=True):
        trained = lightgbm.train(
            {"num_threads": 1, "verbosity": -1},
            lightgbm.Dataset(
                np.array([[0, 4], [0, 5], [0, 6]]),
                label=[amount] * 3,
                feature_name=columns,
            ),
            num_boost_round=1,
        )
        name = f"{target}.txt"
        (folder / name).write_text(trained.model_to_string(), encoding="utf8")
        models[target] = name
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "run-model",
                **policy,
                "profile": "legacy",
                "algorithm": "lightgbm",
                "feature_columns": columns,
                "categorical": ["station_no"],
                "category_values": {"station_no": ["001"]},
                "models": models,
                "training_months": ["2025-06"],
                "validation_months": ["2025-07"],
                "max_minutes": 30,
            }
        ),
        encoding="utf8",
    )
    feature_folder = tmp_path / "2026-12"
    feature_folder.mkdir()
    features = feature_folder / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["001"],
                "prediction_at_kst": [datetime(2026, 12, 5, 8)],
                "rack_count": [5],
            }
        ),
        features,
    )
    (feature_folder / "manifest.json").write_text(
        json.dumps({"month": "2026-12"}), encoding="utf8"
    )
    report = evaluate_realtime(
        read_model_run(folder, "로컬"), drive, meta["id"], features
    )
    assert report["metrics"][0]["scored"] == 1
    assert report["metrics"][0]["mae"] == 3
    assert not list(drive.rglob("metrics-*.json"))

    # 동일한 입력을 제한 평가로 게시하더라도 기록은 구분하고 파일 변경은 거부한다.
    from ai_backend.features import realtime_holdout as rt

    model = read_model_run(folder, "로컬")
    info = {
        "schema": rt.SCHEMA,
        "set": meta["id"],
        "region": model.region,
        "start": meta["start"],
        "end": meta["end"],
        "month": "2026-12",
        "profile": model.profile,
        "station_snapshot": "2026-06",
        "evaluation_kind": "limited_retrospective",
        "feature_columns": columns,
        "features_sha256": rt.checksum(features),
        "rows": 1,
        "null_counts": {"station_no": 0, "rack_count": 0},
        "unavailable_columns": [],
    }
    info["id"] = rt.feature_id(info)
    limited = rt.feature_root(drive, model.region) / info["id"] / "2026-12"
    limited.mkdir(parents=True)
    (limited / "manifest.json").write_text(json.dumps(info))
    saved = limited / "features.parquet"
    saved.write_bytes(features.read_bytes())
    if policy:
        assert not rt.limited_choices(drive, model, meta)
        with pytest.raises(ValueError, match="공유 가능한"):
            rt.publish_features(drive, model, meta["id"], [])
        with pytest.raises(ValueError, match="공유 가능한"):
            evaluate_realtime(model, drive, meta["id"], saved)
        with pytest.raises(ValueError, match="공유 가능한"):
            rt.publish_shared_score(drive, model, meta, saved, report)
        assert not list(drive.rglob("metrics-*.json"))
        assert not list(drive.rglob(".score-*"))
        return
    scored = evaluate_realtime(model, drive, meta["id"], saved)
    assert scored["evaluation_kind"] == "limited_retrospective"
    assert scored["metrics"] == report["metrics"]
    assert scored["null_counts"] == info["null_counts"]
    score = limited.parent / f"metrics-{model.version}.json"
    assert rt.shared_score(drive, model, meta, saved) == scored
    # 목록은 명세만 조회하되 공유 결과를 열 때는 현재 실측 파일까지 대조한다.
    stock = next(drive.rglob(STOCK))
    stock_bytes = stock.read_bytes()
    changed = pq.read_table(stock).slice(1)
    pq.write_table(changed, stock)
    assert list_sets(drive, model.region)[meta["id"]] == meta
    with pytest.raises(ValueError, match="실측 파일.*체크섬"):
        rt.shared_score(drive, model, meta, saved)
    stock.write_bytes(stock_bytes)
    assert rt.shared_score(drive, model, meta, saved) == scored
    original = score.read_bytes()
    repeated = evaluate_realtime(model, drive, meta["id"], saved)
    assert repeated["evaluation_id"] != scored["evaluation_id"]
    assert repeated["previous_shared_id"] == scored["evaluation_id"]
    assert score.read_bytes() == original
    assert not list(limited.parent.glob(".score-*"))
    score.write_text(json.dumps({**scored, "model": "other-model"}))
    with pytest.raises(ValueError, match="판본"):
        rt.shared_score(drive, model, meta, saved)
    conflict = evaluate_realtime(model, drive, meta["id"], saved)
    assert "판본" in conflict["sharing_error"]
    assert conflict["metrics"] == scored["metrics"]
    assert json.loads(score.read_text())["model"] == "other-model"
    assert not list(limited.parent.glob(".score-*"))
    pq.write_table(pq.read_table(features).slice(0, 0), saved)
    with pytest.raises(ValueError, match="체크섬"):
        evaluate_realtime(model, drive, meta["id"], saved)
