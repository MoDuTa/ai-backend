"""모델 C 검증·탐색에서 사용하지 않는 입력을 읽지 않는지 확인한다."""

from datetime import datetime
from unittest.mock import Mock

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.training.daejeon_policy import WEIGHTED
from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.target_data import TargetData
from ai_backend.training.xgboost_adapter import _TrainingBatches


def test_ordered_matrix_keeps_months_labels_and_weights_aligned(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path / "scratch"))
    files = []
    for month in (1, 2):
        path = tmp_path / f"{month}.parquet"
        values = [month * 10 + i for i in (3, 2, 1, 0)]
        pq.write_table(
            pa.table(
                {
                    "station_no": ["ST2", "ST1", "ST1", "ST1"],
                    "prediction_at_kst": [1, 3, 2, 1],
                    "v": values,
                    "target_rental_0_30": [*values[:3], None],
                    "weight_0_30": [0.5, 1.0, 0.25, None],
                }
            ),
            path,
        )
        files.append(str(path))
    with duckdb.connect(config={"threads": 4}) as db:
        data = TargetData(
            db=db,
            columns=("v",),
            train_files=files,
            training_rows={"rental_0_30": 6},
            target_basis=WEIGHTED,
            encoding={},
            categorical=[],
        )
        with data.weighted_matrix("rental_0_30", stable_order=True) as (x, y, weights):
            np.testing.assert_array_equal(x[:, 0], [11, 12, 13, 21, 22, 23])
            np.testing.assert_array_equal(y, x[:, 0])
            np.testing.assert_array_equal(weights, [0.25, 1.0, 0.5] * 2)


def test_xgboost_reset_only_opens_queries_for_consumed_passes(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_backend.training.xgboost_adapter.BATCH_ROWS", 1)
    path = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {
                "v": [1, 2, 3],
                "target_rental_0_30": [0, None, 5],
                "weight_0_30": [1.0, None, 0.5],
            }
        ),
        path,
    )
    with duckdb.connect() as db:
        queries = Mock(wraps=db.sql)
        data = TargetData(
            db=Mock(sql=queries),
            columns=("v",),
            train_files=[str(path)],
            training_rows={"rental_0_30": 2},
            target_basis=WEIGHTED,
            encoding={},
            categorical=[],
        )
        batches = _TrainingBatches(data, "rental_0_30", {})
        batches.reset()
        queries.assert_not_called()
        for count in (1, 2):
            output = Mock()
            for feature, label, weight in ((1, 0, 1.0), (3, 5, 0.5)):
                assert batches.next(output)
                values = output.call_args.kwargs
                np.testing.assert_array_equal(values["data"]["v"], [feature])
                np.testing.assert_array_equal(values["label"], [label])
                np.testing.assert_array_equal(values["weight"], [weight])
            assert not batches.next(output)
            batches.reset()
            assert batches.reader is None
            assert queries.call_count == count


@pytest.mark.parametrize(("minutes", "inventory"), [(30, True), (60, False), (120, False)])
def test_flow_only_cache_uses_staged_rows_and_preserves_partial_labels(
    tmp_path, monkeypatch, minutes, inventory
):
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path / "scratch"))
    horizon = PredictionHorizon(minutes)
    month = "2024-02"
    staged = tmp_path / "joined.parquet"
    table = pa.table(
        {
            "station_no": ["1", "2", "3"],
            "prediction_at_kst": pa.array([0, 1, 2], type=pa.timestamp("us")),
            "extra": [9, 8, 7],
            "v": [-1, 1, 3],
            **{
                key: [0, None if i else 2, 4]
                for i, key in enumerate(horizon.target_columns)
            },
        }
    )
    pq.write_table(table, staged)
    calls = []

    def load(target):
        def predict(batch):
            assert batch.schema.names == ["v"]
            calls.append((target, batch.num_rows))
            return {target: batch.column(0).to_numpy()}

        return ScoringFeatures("x.v", "", 1, predict)

    def predict_all(batch):
        return {target: batch.column(0).to_numpy() for target in horizon.targets}

    with duckdb.connect() as db:
        def evaluate(features):
            return evaluate_months(
                db,
                {month: tmp_path / "unused.parquet"},
                {month: staged},
                (month,),
                features,
                None,
                include_inventory=inventory,
                horizon=horizon,
            )

        expected = evaluate(ScoringFeatures("x.v", "", 1, predict_all))
        assert evaluate(load) == expected
    assert calls == [(target, 3) for target in horizon.targets]
    assert expected["overall"]["rental_0_30"]["samples"] == 3
    assert expected["overall"]["return_0_30"]["samples"] == 2
    assert all(row["candidate_samples"] == 3 for row in expected["overall"].values())
    assert expected["pooled_flows"]["candidate_samples"] == 3 * horizon.model_count
    assert not list((tmp_path / "scratch").iterdir())


def test_inventory_cache_keeps_unlabelled_hourly_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path / "scratch"))
    month = "2024-02"
    horizon = PredictionHorizon(120)
    original = tmp_path / "features.parquet"
    staged = tmp_path / "joined.parquet"
    stock = tmp_path / "inventory"
    stock.mkdir()
    # 07:00에는 수요 정답이 없고 07:10에만 정답이 있다.
    features = pa.table(
        {
            "station_no": ["1", "1"],
            "prediction_at_kst": [datetime(2024, 2, 1, 7, m) for m in (0, 10)],
            "v": [2, 1],
        }
    )
    pq.write_table(features, original)
    labelled = features.slice(1)
    for key in horizon.target_columns:
        labelled = labelled.append_column(key, [[1]])
    pq.write_table(labelled, staged)
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"] * 3,
                "observed_at_kst": [datetime(2024, 2, 1, h) for h in (7, 8, 9)],
                "stock_count": [5, 6, 7],
            }
        ),
        stock / f"{month}.parquet",
    )

    def load(target):
        return ScoringFeatures(
            "x.v", "", 1, lambda batch: {target: batch.column(0).to_numpy()}
        )

    with duckdb.connect() as db:
        report = evaluate_months(
            db, {month: original}, {month: staged}, (month,), load, stock, horizon=horizon
        )
    assert not report["inventory_notes"]
    for key in horizon.metric_keys:
        assert report["overall"][key]["samples"] == 1
    for key in horizon.flow_metrics:
        assert report["overall"][key]["mae"] == 0
    assert report["overall"]["inventory_60"]["mae"] == 1
    assert report["overall"]["inventory_120"]["mae"] == 2
