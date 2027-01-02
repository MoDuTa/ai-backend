"""학습 실행 시각, 비교 범위, 기준선 분모와 성능 검증 화면의 연결을 확인한다."""

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from nicegui.testing.user_simulation import user_simulation

from ai_backend.training import daejeon_policy
from ai_backend.training.build_targets import (
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.inventory_benchmarks import SAMPLE_BASIS_VERSION
from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months
from ai_backend.training.model_catalog import ModelRun, read_inventory_comparison
from ai_backend.training.model_trends import improvement, timeline
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.ui.model_trends import ModelTrends, changes, chart_options


def record(day=1, algorithm="lightgbm", region="seoul", basis=RECORDED_TARGET_BASIS):
    manifest = {
        "run_id": f"run-202612{day:02}-110000-{algorithm}",
        "run_title": f"{algorithm} 실험 {day}",
        "region": region,
        "target_basis": basis,
        "max_minutes": 120,
        "training_settings": {"max_depth": day},
    }
    model = ModelRun(
        Path(manifest["run_id"]),
        "로컬",
        algorithm,
        "features-demo",
        ("station_no", "temp") if day > 1 else ("station_no",),
        ("2025-02",),
        ("2025-03",),
        {},
        manifest,
    )
    # Avoid filesystem checksums in synthetic UI tests.
    model.__dict__["identity"] = manifest["run_id"]
    score = {"mae": 1 / day, "samples": 12, "rmse": 2 / day}
    row = {
        "rental_0_60": score,
        "rental_0_30": dict(score, mae=0.1),
        "rental_30_60": dict(score, mae=0.2),
        "inventory_60": score,
    }
    context = {
        "scoring_version": FLOW_SCORING_VERSION,
        "datasets": {"2025-03": "a" * 64},
        "region": region,
        "profile": model.profile,
        "evaluation_kind": "training_validation",
        "target_basis": basis,
    }
    pair = {
        "rental_0_60": {
            "methods": {
                "model": dict(score, samples=7, mae=0.6),
                "historical_mean": dict(score, samples=7, mae=0.8, rmse=1.7),
            }
        }
    }
    stock = {
        "model_c": dict(score, samples=9),
        "persistence": dict(score, samples=9, mae=2),
        "observed_samples": 12,
        "candidate_samples": 13,
        "sample_basis": {
            "version": SAMPLE_BASIS_VERSION,
            "observed_sha256": "c" * 64,
            "common_sha256": "d" * 64,
        },
    }
    return model, {
        **context,
        "max_minutes": 120,
        "comparison_context": context,
        "monthly": {"2025-03": deepcopy(row)},
        "overall": row,
        "demand_comparison": {
            "version": "recorded_56d_v4",
            "inputs": {"2025-03": {"2025-02": "b" * 64}},
            "monthly": {"2025-03": deepcopy(pair)},
            "overall": pair,
        },
        "inventory_comparison": {
            "monthly": {"2025-03": deepcopy(stock)},
            "overall": stock,
        },
    }


def test_trend_uses_saved_cumulative_errors_and_matching_paired_rows():
    records = [record(2), record()]
    first, last = timeline(records, "seoul", "rental", 60, "mae")
    assert first.score == 1 and last.score == 0.5 and first.samples == 12
    assert first.cohort and first.cohort == last.cohort
    assert first.baseline is None
    assert "max_depth" in " ".join(changes(last.model, first.model))
    assert next(iter(changes(last.model, first.model))).startswith("피처 추가")
    paired = timeline(records, "seoul", "rental", 60, "mae", paired=True)[0]
    assert paired.score == 0.6 and paired.samples == 7
    assert improvement(paired.score, paired.baseline) == pytest.approx(25)
    assert improvement(1, 0) is None
    assert timeline(records, "seoul", "rental", 120, "mae") == []
    stock = timeline(records, "seoul", "inventory", 60, "mae", paired=True)[0]
    assert stock.baseline == 2 and stock.samples == 9 and stock.cohort
    assert timeline(records, "seoul", "inventory", 30, "mae") == []


@pytest.mark.parametrize(
    "change", ["policy", "weight", "hash", "count", "legacy", "period", "invalid"]
)
def test_mismatching_conditions_never_form_a_trend(change):
    first = record(1, basis=ESTIMATED_TARGET_BASIS)
    model, report = record(
        2, basis=RECORDED_TARGET_BASIS if change == "policy" else ESTIMATED_TARGET_BASIS
    )
    if change == "weight":
        model.manifest["estimated_weight"] = 0.5
    elif change == "hash":
        report["comparison_context"]["datasets"]["2025-03"] = "d" * 64
    elif change == "count":
        report["monthly"]["2025-03"]["rental_0_60"]["samples"] = 2
    elif change == "legacy":
        report.pop("comparison_context")
    elif change == "period":
        report["period_issue"] = "partial"
    elif change == "invalid":
        report["selection_unavailable_reason"] = "invalid"
    a, b = timeline([first, (model, report)], "seoul", "rental", 60, "mae")
    assert a.cohort and b.cohort != a.cohort
    assert (
        chart_options({"lightgbm": [a, b]}, b, False)["series"][0]["type"] == "scatter"
    )


def test_paired_group_tolerates_last_digit_noise_but_not_a_different_reference():
    records = [record(day) for day in range(1, 4)]
    for (_, report), delta in zip(records, [0, 1e-15, 0.001], strict=True):
        comparison = report["demand_comparison"]
        for row in (comparison["overall"], comparison["monthly"]["2025-03"]):
            row["rental_0_60"]["methods"]["historical_mean"]["mae"] += delta
    a, b, c = timeline(records, "seoul", "rental", 60, "mae", paired=True)
    assert a.cohort and a.cohort == b.cohort != c.cohort
    assert a.baseline != b.baseline
    graph = chart_options({"lightgbm": [a, b]}, b, True)
    assert graph["yAxis"]["max"] > b.baseline


def test_incomplete_stock_and_missing_metrics():
    model, report = record()
    report["inventory_comparison"]["failures"] = {"2025-03": "history"}
    [stock] = timeline([(model, report)], "seoul", "inventory", 60, "mae")
    assert stock.cohort is None
    report["overall"]["rental_0_60"].pop("rmse")
    assert not timeline([(model, report)], "seoul", "rental", 60, "rmse")
    report["overall"]["rental_0_60"]["samples"] = 0
    assert not timeline([(model, report)], "seoul", "rental", 60, "mae")


@pytest.mark.parametrize("minutes", [60, 120])
def test_inventory_trend_distinguishes_the_rows_used_by_the_baseline(tmp_path, minutes):
    month = "2025-03"
    horizon = PredictionHorizon(minutes)
    start = datetime(2025, 3, 3, 8)
    history_start = datetime(2025, 2, 3, 8)
    features = tmp_path / "evaluation.parquet"
    stock_dir = tmp_path / "stock"
    stock_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "2"],
                "prediction_at_kst": [start, start],
                "station_index": [0, 1],
                **{key: [1, 1] for key in horizon.target_columns},
            }
        ),
        features,
    )
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "1", "2", "2"],
                "observed_at_kst": [start, start + timedelta(minutes=minutes)] * 2,
                "stock_count": [2, 1, 2, 1],
            }
        ),
        stock_dir / f"{month}.parquet",
    )

    def predict(batch):
        index = batch["station_index"].to_numpy()
        return {
            **{key: np.zeros(batch.num_rows) for key in horizon.targets},
            "rental_0_30": 1 - index,
            "return_0_30": index,
        }

    def score(station):
        bins = minutes // 10
        pq.write_table(
            pa.table(
                {
                    "station_no": [station] * bins,
                    "bucket_start_kst": [
                        history_start + timedelta(minutes=10 * i) for i in range(bins)
                    ],
                    "rental_count": [0] * bins,
                    "return_count": [0] * bins,
                }
            ),
            tmp_path / "2025-02.parquet",
        )
        dates = {month: features}
        with duckdb.connect() as db:
            return evaluate_months(
                db,
                dates,
                dates,
                (month,),
                ScoringFeatures("x.station_index", "", 1, predict),
                stock_dir,
                rental_dir=tmp_path,
                horizon=horizon,
            )

    first, repeated, second = score("1"), score("1"), score("2")
    comparison_key = (
        "inventory_comparison" if minutes == 60 else "inventory_comparison_120"
    )
    legacy = deepcopy(second)
    legacy[comparison_key]["monthly"][month].pop("sample_basis", None)

    records = []
    for day, saved in enumerate((first, repeated, second, legacy), 1):
        model, report = record(day)
        model.manifest["max_minutes"] = minutes
        report.update(
            max_minutes=minutes,
            overall=saved["overall"],
            monthly=saved["monthly"],
        )
        report[comparison_key] = read_inventory_comparison(saved[comparison_key])
        records.append((model, report))

    for metric in ("mae", "rmse"):
        a, repeat, b, old = timeline(
            records, "seoul", "inventory", minutes, metric, paired=True
        )
        assert a.samples == b.samples == 1
        assert a.baseline == b.baseline == 1
        assert (a.score, b.score, old.score) == (0, 2, 2)
        assert a.cohort and a.cohort == repeat.cohort
        assert b.cohort and a.cohort != b.cohort
        assert old.cohort is None
        assert (
            chart_options({"lightgbm": [a, b]}, b, False)["series"][0]["type"]
            == "scatter"
        )
        assert (
            chart_options({"lightgbm": [a, repeat]}, repeat, True)["series"][0]["type"]
            == "line"
        )
        observed = timeline(records, "seoul", "inventory", minutes, metric)
        assert observed[0].cohort and len({p.cohort for p in observed[:3]}) == 1
        assert observed[-1].cohort is None

    if minutes == 60:

        async def exercise():
            async with user_simulation(
                lambda: ModelTrends("seoul", lambda _: None).update(records)
            ) as user:
                await user.open("/")

                def element(name):
                    [value] = user.find(marker=f"trend-{name}").elements
                    return value

                with user:
                    element("flow").set_value("inventory")
                    element("paired").set_value(True)
                    element("cohort").set_value("all")
                assert element("chart").options["series"][0]["type"] == "scatter"
                await user.should_not_see("직전 실행에서 달라진 점")
                matching = timeline(
                    records, "seoul", "inventory", 60, "mae", paired=True
                )
                with user:
                    element("cohort").set_value(matching[0].cohort)
                    user.find(marker="trend-row-1").click()
                assert element("chart").options["series"][0]["type"] == "line"
                assert element("title").text == "lightgbm 실험 2"
                await user.should_see("직전 실행에서 달라진 점")

        asyncio.run(exercise())


def test_daejeon_policy_isolation_and_training_validation_only():
    records = [
        record(i, region="daejeon", basis=b)
        for i, b in enumerate(daejeon_policy.BASES.values(), 1)
    ]
    other, report = record(4, region="daejeon")
    report["evaluation_kind"] = "independent_test"
    records.extend([(other, report), record()])
    pts = timeline(records, "daejeon", "rental", 60, "rmse")
    assert [p.policy for p in pts] == ["A", "B", "C"]
    assert len({p.cohort for p in pts}) == 3
    assert not timeline(records, "daejeon", "inventory", 60, "mae")


def test_interactive_history_controls_and_open_model():
    opened = []

    def page():
        ModelTrends("seoul", opened.append).update(
            [record(1), record(2), record(3, "xgboost")]
        )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")

            def element(name):
                [value] = user.find(marker=f"trend-{name}").elements
                return value

            assert len(element("chart").options["series"]) == 2
            user.find(marker="trend-lightgbm").click()
            await user.should_see("직전 실행에서 달라진 점")
            user.find(marker="trend-only").click()
            assert len(element("chart").options["series"]) == 1
            user.find(marker="trend-row-0").click()
            assert element("title").text == "lightgbm 실험 1"
            user.find(marker="trend-open").click()
            assert opened[0].title == "lightgbm 실험 1"
            with user:
                element("metric").set_value("rmse")
                element("paired").set_value(True)
            assert element("chart").options["series"][0]["markLine"]["data"] == [
                {"yAxis": 1.7}
            ]
            with user:
                element("minutes").set_value(30)
                element("flow").set_value("inventory")
            assert (
                element("minutes").value == 60 and 30 not in element("minutes").options
            )
            with user:
                element("flow").set_value("return")
            await user.should_see("이 조건으로 저장된 학습 시 검증 점수가 없습니다.")

    asyncio.run(exercise())
