"""마스킹된 월별 입력부터 중간 점수까지의 공용 계약."""

import json
from dataclasses import replace

import duckdb
import numpy as np
import pytest
from test_prediction_horizons import prepare

from ai_backend.training.daejeon_policy import ESTIMATED, WEIGHTED
from ai_backend.training.flow_errors import FlowErrors
from ai_backend.training.model_c_data import install_encoding
from ai_backend.training.model_c_preparation import PreparedModelCData
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.tuning_control import TuningStopRequested
from ai_backend.training.tuning_monitor import MonitorSpec, build_monitor

RENT, RETURN = PredictionHorizon(30).targets


@pytest.fixture
def staged(tmp_path):
    with duckdb.connect(config={"threads": 1}) as db:
        encoding = {"model_station_id": ["B", "A"]}
        install_encoding(db, encoding)

        def make(*, reverse=False, sizes=(4, 2)):
            files = {}
            for i, size in enumerate(sizes, 1):
                month = f"2025-{i:02}"
                path = tmp_path / f"{month}-{reverse}.parquet"
                db.sql(f"""
                    SELECT 'ST' || n AS station_no,
                           TIMESTAMP '{month}-01' + n * INTERVAL '10 minutes' AS prediction_at_kst,
                           n AS slot, ['A', 'B', 'unknown'][n%3+1] AS model_station_id,
                           nullif(n, 0) AS weather, 45 AS last_estimate_0_30,
                           if(n=0, 0.5, 1) AS weight_0_30,
                           n::DOUBLE AS target_rental_0_30,
                           CASE WHEN n=0 THEN NULL WHEN n=1 THEN 'NaN'::DOUBLE
                                WHEN n=2 THEN 'Inf'::DOUBLE ELSE n END AS target_return_0_30
                    FROM range({size}) t(n) ORDER BY n {"DESC" if reverse else "ASC"}
                """).write_parquet(str(path))
                files[month] = path
            return PreparedModelCData(
                db=db,
                columns=("slot", "model_station_id", "weather"),
                categorical=["model_station_id"],
                encoding=encoding,
                region="daejeon",
                target_basis=WEIGHTED,
                horizon=PredictionHorizon(30),
                validation_features={
                    key: tmp_path / "never-read" for key in reversed(files)
                },
                staged={**files, "2026-01": tmp_path / "forbidden"},
                train_files=[],
                training_rows={},
                validation_rows={},
                inputs=[],
                local_only=True,
                target_boundaries=[],
            )

        yield make


def test_six_month_cap_order_and_digest(staged):
    sizes = (900,) * 6
    first = build_monitor(staged(sizes=sizes), MonitorSpec())
    second = build_monitor(staged(sizes=sizes, reverse=True), MonitorSpec())
    assert first.metadata() == second.metadata()
    for target in (RENT, RETURN):
        sample = first.for_target(target)
        assert sample is first.for_target(target)
        assert list(sample.monthly_counts) == sorted(sample.monthly_counts)
        assert list(sample.monthly_counts.values()) == [683] * 4 + [682] * 2
        assert sample.count == 4096
        assert sample.version == "v1"
        assert len(sample.digest) == 64
        np.testing.assert_equal(sample.X, second.for_target(target).X)
        np.testing.assert_equal(sample.y, sample.X[:, 0])
        if target == RETURN:
            assert min(sample.y) >= 3
    payload = json.dumps(first.metadata(), allow_nan=False)
    assert all(
        s not in payload for s in ("ST", "parquet", "station", "2026-01", "unknown")
    )


def test_short_month_encoding_and_policy(staged):
    data = staged()
    spec = MonitorSpec(max_rows=6)
    monitor = build_monitor(data, spec)
    sample = monitor.for_target(RENT)
    assert sample.monthly_counts == {"2025-01": 3, "2025-02": 2}
    assert monitor.for_target(RETURN).monthly_counts == {"2025-01": 1, "2025-02": 0}
    assert monitor.columns == data.columns
    assert monitor.categorical == ("model_station_id",)
    full = build_monitor(data, MonitorSpec()).for_target(RENT)
    assert full.X.dtype == np.float32
    assert not full.X.flags.writeable and not full.y.flags.writeable
    np.testing.assert_equal(
        full.X[:4][full.X[:4, 0].argsort()],
        [
            [0, 1, np.nan],
            [1, 0, 1],
            [2, np.nan, 2],
            [3, 1, 3],
        ],
    )
    other = build_monitor(replace(data, target_basis=ESTIMATED), spec).for_target(RENT)
    np.testing.assert_equal(sample.y, other.y)
    assert sample.digest != other.digest
    assert sample.digest != full.digest


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_real_staging_uses_split_masks(tmp_path, minutes):
    with prepare(tmp_path, minutes) as data:
        monitor = build_monitor(data, MonitorSpec())
        assert tuple(monitor.metadata()["targets"]) == data.horizon.targets
        for target, count in zip(data.horizon.targets, [16, 16, 13, 13, 7, 7]):
            sample = monitor.for_target(target)
            assert sorted(sample.y) == list(range(count))
            assert sample.count == data.validation_rows[target]


def test_refuse_evidence_or_empty_samples(staged):
    data = staged(sizes=(3,))
    with pytest.raises(ValueError, match=RETURN):
        build_monitor(data, MonitorSpec())
    for name in (
        "last_estimate_0_30",
        "target_rental_0_30",
        "weight_0_30",
        "estimated_slots_0_30",
    ):
        with pytest.raises(ValueError, match="피처"):
            build_monitor(replace(data, columns=(name,)), MonitorSpec())
    with pytest.raises(ValueError, match="검증 월"):
        build_monitor(replace(data, validation_features={}), MonitorSpec())


def test_stop_between_months(staged):
    checks = []

    def stop(*, force):
        checks.append(force)
        if len(checks) == 2:
            raise TuningStopRequested()

    with pytest.raises(TuningStopRequested):
        build_monitor(replace(staged(), check_stop=stop), MonitorSpec())
    assert checks == [True, True]


@pytest.mark.parametrize(
    ("metric", "expected"), [("mae", 7 / 6), ("mse", 15 / 6), ("rmse", (15 / 6) ** 0.5)]
)
def test_unweighted_pooled_score_and_target_mean(staged, metric, expected):
    monitor = build_monitor(staged(), MonitorSpec(metric))
    sample = monitor.for_target(RENT)
    predictions = np.full(6, -2, dtype=np.float32)
    errors = FlowErrors()
    errors.add_pairs(sample.y, np.zeros(6), 6)
    score = monitor.score(RENT, predictions)
    assert score == pytest.approx(expected)
    assert score == errors.report()[metric]
    assert monitor.score(RETURN, [3]) == 0
    assert monitor.average({RENT: score, RETURN: 0}) == score / 2
    assert monitor.average({RENT: score}) == score
    with pytest.raises(ValueError):
        monitor.average({})
    with pytest.raises(ValueError):
        monitor.average({RENT: np.nan})


def test_invalid_inputs(staged):
    monitor = build_monitor(staged(), MonitorSpec())
    for values in (
        [np.nan],
        [np.inf],
        [-np.inf],
        [1e300],
        [1, 2],
        [],
        1,
        [[1]],
        ["1"],
        [True],
        [1j],
    ):
        with pytest.raises(ValueError):
            monitor.score(RETURN, values)
    with pytest.raises(ValueError):
        monitor.for_target("invalid")
    for options in (
        {"version": "v2"},
        {"max_rows": 4097},
        {"max_rows": 0},
        {"max_rows": True},
        {"selection_metric": "r2"},
    ):
        with pytest.raises(ValueError):
            MonitorSpec(**options)
