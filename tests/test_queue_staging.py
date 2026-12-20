"""대기열에서 재사용하는 월별 결합 파일의 범위와 학습 입력 동일성을 검증한다."""

import json
from datetime import datetime

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_daejeon_target_policies import sample
from test_prediction_horizons import EXPECTED, make_month

from ai_backend.features.data_versions import dataset_checksum
from ai_backend.training import model_c_preparation
from ai_backend.training.model_c_data import install_encoding
from ai_backend.training.model_c_metrics import feature_batch, fill_feature_batch
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.queue_staging import queue_staging


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    scratch = tmp_path / "작업"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    sources = {
        f"2024-{month:02}": make_month(
            tmp_path, datetime(2024, month, day, 21), EXPECTED
        )
        for month, day in [(1, 31), (2, 29), (3, 31)]
    }
    joins = []
    stage = model_c_preparation.stage_month

    def track(db, source, output, month, *args, **kwargs):
        joins.append(month)
        return stage(db, source, output, month, *args, **kwargs)

    monkeypatch.setattr(model_c_preparation, "stage_month", track)

    def prepare(training=("2024-01",), validation=("2024-02",), minutes=120, **kwargs):
        return prepare_model_c_data(
            tmp_path,
            "features-base",
            sources,
            training,
            validation,
            threads=1,
            horizon=PredictionHorizon(minutes),
            **kwargs,
        )

    return prepare, joins, sources, scratch


def test_reuse_checks_source_and_output_content_and_keeps_snapshots_separate(inputs):
    prepare, joins, sources, scratch = inputs
    with queue_staging():
        with prepare() as data:
            old = data.staged.copy()
            old_snapshot = data.validation_features["2024-02"]
            rows = data.training_rows.copy()
            versions = {m: dataset_checksum(paths) for m, paths in sources.items()}
        assert not old_snapshot.exists()
        with prepare(expected_datasets=versions) as data:
            assert data.training_rows == rows
            assert data.staged == old
            assert data.validation_features["2024-02"] != old_snapshot
        assert joins == ["2024-01", "2024-02"]

        # 읽을 수 있는 Parquet으로 교체해도 체크섬이 다르면 다시 결합한다.
        pq.write_table(pa.table({"other": [1]}), old["2024-01"])
        with prepare() as data:
            assert data.training_rows == rows
            assert "prediction_at_kst" in pq.read_schema(data.staged["2024-01"]).names
        assert joins[2:] == ["2024-01"]

        features = sources["2024-02"][0]
        table = pq.read_table(features)
        pq.write_table(table.set_column(2, "slot_10min", pa.array([2] * 18)), features)
        with (
            pytest.raises(ValueError, match="품질 확인 이후"),
            prepare(expected_datasets=versions),
        ):
            pytest.fail("이전 검증 자료가 재사용됐습니다.")
        with prepare() as data:
            assert set(
                pq.read_table(data.staged["2024-02"])["slot_10min"].to_pylist()
            ) == {2}
        assert joins[3:] == ["2024-02"]
    assert not list(scratch.iterdir())


def test_split_and_horizon_changes_replace_staged_months(inputs):
    prepare, joins, _, scratch = inputs
    with queue_staging():
        with prepare() as data:
            assert data.training_rows["rental_60_120"] == 7
        with prepare(("2024-01", "2024-02"), ("2024-03",)) as data:
            assert data.training_rows["rental_60_120"] == 18 + 7
            previous = data.staged["2024-03"]
        with prepare(minutes=30) as data:
            assert data.horizon.model_count == 2
            assert not previous.exists()
        assert len(joins) == 7
    assert not list(scratch.iterdir())


def test_local_only_and_non_queue_inputs_are_not_retained(inputs):
    prepare, joins, sources, _ = inputs
    with prepare() as data:
        path = data.staged["2024-01"]
    assert not path.exists()
    manifest = sources["2024-01"][0].with_name("manifest.json")
    with queue_staging():
        with prepare() as data:
            cached = data.staged["2024-01"]
        assert cached.exists()
        manifest.write_text(
            json.dumps({**json.loads(manifest.read_bytes()), "local_only": True})
        )
        for _ in range(2):
            with prepare() as data:
                assert data.local_only
                path = data.staged["2024-01"]
            assert not path.exists()
            assert not cached.exists()
    assert len(joins) == 8


def test_daejeon_weights_stay_separate_for_same_months(tmp_path, inputs):
    _, joins, _, _ = inputs
    with queue_staging():
        for policy, weights in (("B", [1.0] * 4), ("C", [0.5, 0.5, 0.5, 1.0])):
            sources = {m: sample(tmp_path, m, policy) for m in ("2025-03", "2025-07")}
            profile = sources["2025-03"][0].parent.parent.name
            for _ in range(2):
                with prepare_model_c_data(
                    tmp_path,
                    profile,
                    sources,
                    ("2025-03",),
                    ("2025-07",),
                    threads=1,
                    region="daejeon",
                ) as data:
                    table = pq.read_table(data.staged["2025-03"])
                    assert (
                        sorted(table["weight_0_30"].drop_null().to_pylist()) == weights
                    )
    assert joins == ["2025-03", "2025-07"] * 2


def test_nested_and_interrupted_runs_release_temporary_data(inputs):
    prepare, _, _, scratch = inputs
    with pytest.raises(KeyboardInterrupt), queue_staging(), prepare() as outer:
        with prepare(minutes=30) as nested:
            assert outer.staged != nested.staged
        assert all(p.is_file() for p in outer.staged.values())
        raise KeyboardInterrupt
    assert not list(scratch.iterdir())


def test_category_codes_keep_training_order_and_empty_columns():
    with duckdb.connect() as db:
        labels = ["서울", "2", "101", "가'나", ""]
        install_encoding(db, {"station_no": labels, "holiday_name": []})
        assert db.execute("SELECT * FROM code_station_no ORDER BY code").fetchall() == [
            (value, float(i)) for i, value in enumerate(labels)
        ]
        assert db.execute("SELECT * FROM code_holiday_name").fetchall() == []


def test_direct_matrix_write_preserves_offsets_missing_values_and_order(tmp_path):
    batch = pa.record_batch(
        {"x": [1.2, None, -4.0], "y": [None, 2.0, 0.0], "target": [1, 2, 3]}
    )
    dest = np.memmap(tmp_path / "matrix", mode="w+", shape=(5, 2), dtype=np.float32)
    dest[:] = -99
    fill_feature_batch(batch, dest[1:4])
    np.testing.assert_array_equal(dest[[0, 4]], -99)
    expected = np.array([[1.2, np.nan], [np.nan, 2], [-4, 0]], dtype=np.float32)
    np.testing.assert_array_equal(dest[1:4], expected)
    np.testing.assert_array_equal(feature_batch(batch, 2), expected)


def test_union_cache_preserves_selected_columns_values_and_scores(inputs, monkeypatch):
    from ai_backend.training import model_c_data
    from ai_backend.training.model_c_metrics import lightgbm_scoring, score_flows
    from ai_backend.training.model_diagnostics import sample_split

    prepare, joins, sources, scratch = inputs
    for path, _ in sources.values():
        table = pq.read_table(path)
        for key, value in (
            ("month_of_year", 1),
            ("season", 4),
            ("is_weekend", False),
            ("is_holiday", True),
            ("holiday_name", "설날"),
            ("is_substitute_holiday", False),
        ):
            table = table.append_column(key, pa.array([value] * len(table)))
        pq.write_table(table, path)
        manifest = path.with_name("manifest.json")
        info = json.loads(manifest.read_bytes())
        info["feature_groups"] = ["month", "season", "weekend", "holidays"]
        manifest.write_text(json.dumps(info), "utf8")

    class Predict:
        def predict(self, matrix, **kwargs):
            assert matrix.shape[1] == 3
            return matrix[:, 2]

    def results(data):
        fields, codes = data.encoded_projection
        scorer = lightgbm_scoring(
            fields,
            codes,
            len(data.columns),
            {k: Predict() for k in data.horizon.targets},
            1,
        )
        with data.training_matrix("rental_0_30") as (matrix, labels):
            x, y = matrix.copy(), labels.copy()
        scores = score_flows(data.db, str(data.staged["2024-02"]), scorer, data.horizon)
        return x, y, scores

    with prepare(training_features=("month",)) as direct:
        assert direct.columns == ("station_no", "slot_10min", "month_of_year")
        assert "season" not in pq.read_schema(direct.train_files[0]).names
        expected = results(direct)
    joins.clear()
    plans = []

    def plan():
        plans.append(True)
        return ("season", "month", "holidays")

    # 작은 한도로 여러 배치 경계에서도 행렬과 점수가 같은지 검사한다.
    monkeypatch.setattr(model_c_data, "FEATURE_BATCH_BYTES", 3 * 4 * 5)
    with queue_staging(plan):
        with prepare(training_features=("month",)) as data:
            staged = pq.read_schema(data.train_files[0]).names
            assert "holiday_name" in staged and "season" in staged
            assert "is_weekend" not in staged
            assert "holiday_name" not in data.encoding
            assert "season" not in data.categorical
            sample = sample_split(
                data.db, data.train_files, (*data.columns, *data.horizon.target_columns)
            )
            assert sample.column_names == [*data.columns, *data.horizon.target_columns]
            x, y, scores = results(data)
            np.testing.assert_array_equal(x, expected[0])
            np.testing.assert_array_equal(y, expected[1])
            assert scores == expected[2]
        with prepare(training_features=("holidays",)) as other:
            assert other.encoding["holiday_name"] == ["설날"]
            assert "month_of_year" not in other.columns
        with prepare(training_features=("season",)) as season:
            assert season.columns == ("station_no", "slot_10min", "season")
        assert joins == ["2024-01", "2024-02"]
        assert len(plans) == 1
        # 등록 이후 늦게 추가된 열은 누락된 캐시를 쓰지 않는다.
        with prepare(training_features=("weekend",)) as late:
            assert "is_weekend" in pq.read_schema(late.train_files[0]).names
        assert joins == ["2024-01", "2024-02"] * 2
    assert not list(scratch.iterdir())


def test_wide_batches_bound_float32_width():
    from ai_backend.training.model_c_data import (
        BATCH_ROWS,
        FEATURE_BATCH_BYTES,
        feature_batch_rows,
    )

    assert feature_batch_rows(12) == BATCH_ROWS
    assert feature_batch_rows(128) == BATCH_ROWS // 2
    assert feature_batch_rows(231) * 231 * 4 <= FEATURE_BATCH_BYTES
    assert feature_batch_rows(128, 17) == 17
