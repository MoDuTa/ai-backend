"""서울 T02의 학습 구간 가중치와 정답 경계 검사."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.training.build_targets import (
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.model_c_data import feature_columns, stage_month
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.seoul_weight import checked_weight, saved_weight
from ai_backend.training.target_data import TargetData


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_interval_weights_and_boundary(tmp_path, minutes):
    horizon = PredictionHorizon(minutes)
    start = datetime(2025, 1, 1)
    # 2월 1일보다 정확히 28일 앞인 1월 4일의 추정 칸은 학습에서 제외한다.
    boundary = datetime(2025, 1, 4)
    keys = {
        "station_no": [1, 2, 3],
        "prediction_at_kst": [start, start, boundary],
    }
    features, targets, output = (
        tmp_path / f"{name}.parquet" for name in ("x", "y", "out")
    )
    pq.write_table(pa.table(keys), features)
    labels = dict(keys)
    for lo, hi in horizon.intervals:
        estimated = start + timedelta(minutes=lo)
        labels[f"last_estimate_{lo}_{hi}"] = [
            estimated if lo != 30 else None,
            None if lo != 30 else estimated,
            boundary if lo == 0 else None,
        ]
        for direction in ("rental", "return"):
            labels[f"target_{direction}_{lo}_{hi}"] = [1, 0, 2]
    pq.write_table(pa.table(labels), targets)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"target_basis": ESTIMATED_TARGET_BASIS})
    )
    with duckdb.connect() as db:
        counts = stage_month(
            db,
            (features, targets),
            output,
            "2025-01",
            date(2025, 2, 1),
            ("station_no",),
            horizon=horizon,
        )
        data = TargetData(
            db=db,
            columns=("station_no",),
            train_files=[str(output)],
            training_rows=counts,
            encoding={},
            categorical=[],
            horizon=horizon,
            target_basis=ESTIMATED_TARGET_BASIS,
            seoul_weight=0.4,
        )
        for target in horizon.targets:
            expected = {1: 0.4, 2: 1.0}
            if "30_60" in target:
                expected = {1: 1.0, 2: 0.4}
            if not target.endswith("0_30"):
                expected[3] = 1.0
            with data.weighted_matrix(target) as (x, y, weights):
                assert dict(zip(x[:, 0], weights, strict=True)) == pytest.approx(
                    expected
                )
                assert sorted(y) == ([0, 1, 2] if 3 in expected else [0, 1])
            assert replace(data, seoul_weight=1.0).weight_sql(target) == ""
            with pytest.raises(ValueError, match="T02"):
                replace(data, target_basis=RECORDED_TARGET_BASIS).weight_sql(target)


@pytest.mark.parametrize("value", [None, 0, 0.15, 1.1, True, "0.5", float("nan")])
def test_invalid_weight(value):
    with pytest.raises(ValueError, match="가중치"):
        checked_weight(value, estimated=True)


def test_old_and_regional_defaults():
    assert saved_weight({"target_basis": ESTIMATED_TARGET_BASIS}) == 1.0
    assert saved_weight({"region": "daejeon", "estimated_weight": 0.5}) == 1.0
    with pytest.raises(ValueError, match="T02"):
        saved_weight({"target_basis": RECORDED_TARGET_BASIS, "estimated_weight": 0.5})


def test_marker_is_never_a_feature(tmp_path):
    path = tmp_path / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": [1],
                "prediction_at_kst": [datetime(2025, 1, 1)],
                "last_estimate_0_30": [1],
            }
        ),
        path,
    )
    with pytest.raises(ValueError, match="last_estimate_0_30"):
        feature_columns([path])


def test_workflow_preserves_weight():
    from ai_backend.flows.workflow_state import WorkflowRequest

    request = WorkflowRequest(
        "raw",
        "sets",
        "models",
        "tracking",
        ("2025-01",),
        "2025-02",
        "2025-02",
        (),
        False,
        include_estimated_zeros=True,
        seoul_weight=0.3,
    )
    assert WorkflowRequest(**request.to_record()).seoul_weight == 0.3
    assert request.estimate_input().seoul_weight == 0.3
    assert "seoul_weight" not in replace(request, seoul_weight=1.0).to_record()
    with pytest.raises(ValueError, match="T02"):
        replace(request, include_estimated_zeros=False)


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "xgboost", "random_forest", "catboost"]
)
def test_weighted_fit_keeps_unweighted_evaluation(tmp_path, algorithm):
    from ai_backend.training.model_c_preparation import prepare_model_c_data
    from ai_backend.training.train_model_c import fit_model_c, score_model_c

    sources = {}
    for month in ("2025-01", "2025-03"):
        folder = tmp_path / "features-base" / month
        folder.mkdir(parents=True)
        times = [
            datetime.fromisoformat(month + "-01") + timedelta(minutes=i * 10)
            for i in range(48)
        ]
        keys = {"station_no": ["1"] * len(times), "prediction_at_kst": times}
        features, labels = folder / "features.parquet", folder / "targets.parquet"
        (folder / "manifest.json").write_text(
            json.dumps({"target_basis": ESTIMATED_TARGET_BASIS})
        )
        pq.write_table(pa.table({**keys, "slot_10min": range(len(times))}), features)
        pq.write_table(
            pa.table(
                {
                    **keys,
                    "target_rental_0_30": [0, 4] * 24,
                    "target_return_0_30": [1, 5] * 24,
                    "last_estimate_0_30": [
                        t if i % 2 == 0 else None for i, t in enumerate(times)
                    ],
                }
            ),
            labels,
        )
        sources[month] = (features, labels)
    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2025-01",),
        ("2025-03",),
        threads=1,
        horizon=PredictionHorizon(30),
        seoul_weight=0.2,
    ) as data:
        models = fit_model_c(
            data, algorithm=algorithm, report=lambda _: None, rounds=2, threads=1
        )
        scores = score_model_c(data, models, threads=1, algorithm=algorithm)
        baseline = score_model_c(
            replace(data, seoul_weight=1.0), models, threads=1, algorithm=algorithm
        )
        assert scores["overall"] == baseline["overall"]
        assert scores["overall"]["rental_0_30"]["samples"] == 48
        if algorithm == "lightgbm":
            from ai_backend.training.lightgbm_early_stopping import EarlyStoppingSpec
            from ai_backend.training.tuning_monitor import MonitorSpec, build_monitor

            # 조기 종료는 가중 학습을 하더라도 동일한 검증 표본을 사용한다.
            monitor = build_monitor(data, MonitorSpec())
            assert (
                monitor.metadata()
                == build_monitor(
                    replace(data, seoul_weight=1.0), MonitorSpec()
                ).metadata()
            )
            records = []
            fit_model_c(
                data,
                report=lambda _: None,
                rounds=5,
                threads=1,
                monitor=monitor,
                on_rounds=records.append,
                early_stopping=EarlyStoppingSpec(
                    min_rounds=2, patience=1, min_delta=1e6
                ),
            )
            assert set(records[0].executed_rounds_by_target.values()) == {2}
