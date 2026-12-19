import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pytest

from ai_backend.training.inventory_benchmarks import (
    InventoryScores,
    StockErrors,
    compare_methods,
    load_history,
)
from ai_backend.training.model_c_metrics import ScoringFeatures, score_inventory
from ai_backend.training.model_catalog import read_report
from ai_backend.ui.model_c_results import monthly_mae_series


def test_inventory_baselines_share_only_observed_historical_rows(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("ai_backend.training.model_c_metrics.INVENTORY_BATCH_STATIONS", 1)
    rentals, inventory = (tmp_path / name for name in ("flows", "stock"))
    rentals.mkdir()
    inventory.mkdir()
    with duckdb.connect() as db:
        db.sql(
            """
            SELECT station_no, base::TIMESTAMP + i * INTERVAL '10 minutes' AS bucket_start_kst,
                   rentals AS rental_count, 0::BIGINT AS return_count
            FROM (VALUES ('1', '2024-02-16 07:00', 1),
                         ('1', '2024-02-23 07:00', 0),
                         ('2', '2024-02-23 07:00', 2),
                         ('3', '2024-02-23 07:00', 2),
                         ('4', '2024-02-23 07:00', 1)) data(station_no, base, rentals)
            CROSS JOIN range(6) bins(i)
            WHERE station_no <> '3' OR i < 5
            UNION ALL SELECT '3', TIMESTAMP '2024-02-23 07:00', 2, 0
            """
        ).write_parquet(str(rentals / "2024-02.parquet"))
        db.sql(
            """
            SELECT '1' AS station_no, TIMESTAMP '2024-03-01 07:00' AS bucket_start_kst,
                   'future-data' AS rental_count, 0 AS return_count
            """
        ).write_parquet(str(rentals / "2024-03.parquet"))
        db.sql(
            """
            SELECT station_no, ts::TIMESTAMP AS observed_at_kst, stock_count
            FROM (VALUES ('1','2024-03-01 07:00', 10), ('1','2024-03-01 08:00', 6),
                         ('1','2024-03-01 07:30', 99), ('1','2024-03-01 08:00', 6),
                         ('2','2024-03-01 07:00', 5), ('2','2024-03-01 08:00', 0),
                         ('3','2024-03-01 07:00', 20), ('3','2024-03-01 08:00', 18),
                         ('4','2024-03-01 08:00', 2), ('4','2024-03-01 08:00', 3),
                         ('4','2024-03-01 09:00', 2),
                         ('4','2024-03-01 07:00', 2)) observations(station_no, ts, stock_count)
            """
        ).write_parquet(str(inventory / "2024-03.parquet"))
        features = tmp_path / "features.parquet"
        db.sql(
            """
            SELECT station_no, TIMESTAMP '2024-03-01 07:00' AS prediction_at_kst, 1 AS f
            FROM unnest(['1', '2', '3', '4']) data(station_no)
            UNION ALL SELECT '1', TIMESTAMP '2024-03-01 07:10', 1
            """
        ).write_parquet(str(features))
        scoring = ScoringFeatures(
            "x.f",
            "",
            1,
            lambda batch: {
                "rental_0_30": np.full(batch.num_rows, 3),
                "rental_30_60": np.zeros(batch.num_rows),
                "return_0_30": np.zeros(batch.num_rows),
                "return_30_60": np.zeros(batch.num_rows),
            },
        )
        scores = InventoryScores()
        loaded = load_history(db, rentals, date(2024, 3, 1))
        assert loaded
        score_inventory(
            db,
            inventory,
            features,
            "2024-03",
            date(2024, 4, 1),
            scoring,
            scores,
            use_history=loaded,
        )
        without_inventory = InventoryScores()
        score_inventory(
            db,
            None,
            features,
            "2024-03",
            date(2024, 4, 1),
            scoring,
            without_inventory,
            use_history=False,
        )
        outside_features = InventoryScores()
        score_inventory(
            db,
            None,
            features,
            "2024-04",
            date(2024, 5, 1),
            scoring,
            outside_features,
            use_history=False,
        )
        assert without_inventory.candidates == 4
        assert without_inventory.comparison()["observation_coverage_pct"] == 0
        assert outside_features.candidates == 0
        assert outside_features.comparison()["observation_coverage_pct"] is None
    report = scores.comparison()
    assert scores.model.samples == 3
    assert report["candidate_samples"] == 4
    assert report["observed_samples"] == 3
    assert report["observation_coverage_pct"] == 75
    assert report["samples"] == 2
    assert report["model_c"]["mae"] == 1.5
    assert report["model_c"]["rmse"] == pytest.approx(2.5**0.5)
    assert report["model_c"]["bias"] == 1.5
    assert report["model_c"]["within_1_pct"] == 50
    assert report["model_c"]["within_2_pct"] == 100
    assert report["persistence"]["mae"] == 4.5
    assert report["historical"]["mae"] == 0.5
    assert report["improvement_pct"]["persistence"] == pytest.approx(200 / 3)
    assert report["improvement_pct"]["historical"] == -200
    assert scores.periods["morning"]["model_c"].samples == 2
    assert scores.periods["overnight"]["model_c"].samples == 0


def test_hit_rates_pool_unrounded_errors_across_months() -> None:
    first, second = StockErrors(), StockErrors()
    assert first.report()["within_1_pct"] is None
    first.add(np.array([-1.0, 1.01, 2.0]))
    second.add(np.array([-2.01]))
    first.merge(second)
    assert first.report()["within_1_pct"] == 25
    assert first.report()["within_2_pct"] == 75


def test_perfect_baseline_has_no_relative_improvement() -> None:
    scores = InventoryScores(candidates=1)
    stock = np.array([8])
    scores.add(stock, stock, np.array([5]), np.array([0]), np.array([1]))
    assert scores.comparison()["improvement_pct"] == {
        "persistence": None,
        "historical": None,
    }


def test_chart_keeps_inventory_sample_types_separate() -> None:
    month = "2024-03"
    report = {
        "monthly": {month: {"inventory_60": {"mae": 8.0}}},
        "inventory_comparison": {
            "overall": {"samples": 5},
            "monthly": {
                month: {
                    "model_c": {"mae": 1.0},
                    "persistence": {"mae": 2.0},
                    "historical": {"mae": 3.0},
                }
            },
        },
    }
    months = [month, "2024-04"]
    [observed] = monthly_mae_series(report, "실행 A", months, "inventory_60")
    assert observed["name"].startswith("전체 실측 표본")
    assert observed["data"] == [8.0, None]
    common = monthly_mae_series(report, "실행 A", months, "inventory_60", common=True)
    assert all(series["name"].startswith("공통 표본") for series in common)
    assert [series["data"] for series in common] == [
        [1.0, None],
        [2.0, None],
        [3.0, None],
    ]
    del report["inventory_comparison"]
    assert not monthly_mae_series(report, "실행 A", months, "inventory_60", common=True)


def test_report_ignores_unrepresentable_numbers(tmp_path: Path) -> None:
    scores = InventoryScores()
    report = {
        "overall": {"inventory_60": {"mae": 1.5, "samples": 3}},
        "monthly": {},
        "inventory_comparison": {
            "history_days": 56,
            "overall": scores.comparison(),
            "monthly": {},
            "periods": {
                period: compare_methods(stats)
                for period, stats in scores.periods.items()
            },
        },
    }
    path = tmp_path / "metrics.json"

    def reload_report():
        path.write_text(json.dumps(report), encoding="utf-8")
        return read_report(path, "features-base")

    assert "inventory_comparison" in reload_report()
    report["inventory_comparison"]["overall"]["model_c"]["mae"] = 10**400
    valid = reload_report()
    assert valid["overall"]["inventory_60"]["mae"] == 1.5
    assert "inventory_comparison" not in valid
    report["overall"]["inventory_60"]["mae"] = 10**400
    assert reload_report() is None


def test_history_counts_only_confirmed_empty_buckets(tmp_path: Path) -> None:
    rentals = tmp_path / "rentals"
    rentals.mkdir()
    operations, coverage = (
        tmp_path / f"{name}.parquet" for name in ("operations", "coverage")
    )
    with duckdb.connect() as db:
        db.sql(
            """
            SELECT station_no, TIMESTAMP '2024-02-23 07:00' + i * INTERVAL '10 minutes'
                       AS bucket_start_kst, 1 AS rental_count, 0 AS return_count
            FROM unnest(['1', '2', '3', '5']) stations(station_no)
            CROSS JOIN range(6) AS bins(i) WHERE station_no = '5' OR i < 5
            UNION ALL SELECT '3', TIMESTAMP '2024-02-23 07:00', 1, 0
            """
        ).write_parquet(str(rentals / "2024-02.parquet"))
        db.sql(
            """
            SELECT station_no, first::TIMESTAMP AS start_kst, last::TIMESTAMP AS end_kst
            FROM (VALUES ('1', '2024-02-23 07:00', '2024-02-23 07:30'),
                         ('1', '2024-02-23 07:30', '2024-02-23 08:00'),
                         ('2', '2024-02-23 07:00', '2024-02-23 07:50'),
                         ('3', '2024-02-23 07:00', '2024-02-23 08:00'),
                         ('4', '2024-02-23 07:00', '2024-02-23 08:00'),
                         ('6', '2024-01-26 07:00', '2024-01-26 08:00')) data(station_no, first, last)
            """
        ).write_parquet(str(operations))
        db.sql(
            """
            SELECT first::TIMESTAMP AS start_kst, last::TIMESTAMP AS end_kst
            FROM (VALUES ('2024-02-23 07:00', '2024-02-23 08:00'),
                         ('2024-01-26 07:00', '2024-01-26 08:00')) data(first, last)
            """
        ).write_parquet(str(coverage))
        assert load_history(
            db, rentals, date(2024, 3, 1), evidence=(operations, coverage)
        )
        assert db.sql(
            "SELECT station_no, net_returns FROM inventory_history ORDER BY station_no"
        ).fetchall() == [("1", -5.0), ("4", 0.0), ("5", -6.0)]


def test_partial_inventory_batches_do_not_publish_coverage(monkeypatch):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.inventory_benchmarks import compare_methods
    from ai_backend.training.model_catalog import read_inventory_comparison

    class Batches:
        rows = iter([[("1",), ("2",)], [(100, 100)]])

        def execute(self, *args):
            return self

        def fetchall(self):
            result = next(self.rows, None)
            if result is None:
                raise OSError("second batch")
            return result

    monkeypatch.setattr(metrics, "INVENTORY_BATCH_STATIONS", 1)
    failed = InventoryScores()
    with pytest.raises(OSError, match="second batch"):
        metrics.score_inventory(
            Batches(), None, Path("features.parquet"), "2024-01", date(2024, 2, 1),
            None, failed, use_history=False,
        )
    assert failed.candidates is None
    overall = InventoryScores(candidates=1)
    overall.model.add(np.array([1.0]))
    overall.merge(failed)
    overall.merge(InventoryScores(candidates=3))
    report = read_inventory_comparison({
        "history_days": 56,
        "overall": overall.comparison(),
        "monthly": {"2024-01": failed.comparison()},
        "periods": {k: compare_methods(v) for k, v in overall.periods.items()},
    })
    assert report["overall"]["observed_samples"] == 1
    for row in (report["overall"], report["monthly"]["2024-01"]):
        assert row["candidate_samples"] is None
        assert row["observation_coverage_pct"] is None
