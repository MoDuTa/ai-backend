import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pytest

from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.model_c_data import TARGETS, validation_months
from ai_backend.training.train_model_c import Selection, load_reports, train_model_c


def make_training_fixture(root: Path) -> tuple[Path, Path]:
    datasets = root / "sets"
    inventory = root / "inventory"
    inventory.mkdir()
    for month, last_day, start_hour in (
        ("2024-01", 31, 7),
        ("2024-02", 29, 7),
        ("2024-03", 31, 10),
    ):
        folder = datasets / "features-base" / month
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps({"target_basis": RECORDED_TARGET_BASIS}), encoding="utf-8"
        )
        with duckdb.connect() as db:
            db.execute(
                """CREATE TABLE keys AS SELECT station_no, t AS prediction_at_kst
                   FROM (VALUES ('1'), ('2')) AS stations(station_no)
                   CROSS JOIN range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS slots(t)
                   UNION ALL SELECT '1', ?::TIMESTAMP""",
                [
                    f"{month}-01 {start_hour:02d}:00",
                    f"{month}-02 08:00",
                    f"{month}-{last_day} 23:20",
                ],
            )
            db.sql(
                """SELECT station_no, prediction_at_kst, '2023-12' AS snapshot_month,
                          isodow(prediction_at_kst)::UTINYINT AS weekday,
                          (hour(prediction_at_kst)*6 + minute(prediction_at_kst)//10)::UTINYINT AS slot_10min
                   FROM keys"""
            ).write_parquet(str(folder / "features.parquet"))
            db.sql(
                """SELECT station_no, prediction_at_kst,
                          (hour(prediction_at_kst) + station_no::INTEGER) % 5
                              + 10 * (month(prediction_at_kst) = 3)::INTEGER AS target_rental_0_30,
                          2 + hour(prediction_at_kst) % 3 AS target_return_0_30,
                          CASE WHEN minute(prediction_at_kst) <> 10 THEN hour(prediction_at_kst) % 4 END AS target_rental_30_60,
                          3 + station_no::INTEGER AS target_return_30_60
                   FROM keys"""
            ).write_parquet(str(folder / "targets.parquet"))
    with duckdb.connect() as db:
        db.sql(
            """SELECT '1' AS station_no, observed_at_kst::TIMESTAMP AS observed_at_kst, stock_count
               FROM (VALUES ('2024-02-01 07:00:00', 9), ('2024-02-01 08:00:00', 10))
                    AS observations(observed_at_kst, stock_count)"""
        ).write_parquet(str(inventory / "2024-02.parquet"))
    return datasets, inventory


def test_trains_four_models_and_scores_held_out_rows() -> None:
    with TemporaryDirectory(prefix="moduta-") as temp:
        root = Path(temp)
        datasets, inventory = make_training_fixture(root)
        selection = Selection("features-base", ("2024-01",), "2024-02", "2024-03")
        events = []
        result = train_model_c(
            datasets,
            root / "models",
            selection,
            inventory_dir=inventory,
            rounds=6,
            progress=events.append,
        )
        assert {event.stage for event in events} == {
            "data",
            "fit",
            "score",
            "save",
            "done",
        }
        assert events[-1].fitted == 4
        manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["target_basis"] == RECORDED_TARGET_BASIS
        assert manifest["training_rows"]["rental_0_30"] == 300
        assert manifest["training_rows"]["rental_30_60"] == 250
        assert manifest["category_values"]["station_no"] == ["1", "2"]
        for key in TARGETS:
            model = lgb.Booster(model_file=str(result / f"{key}.txt"))
            assert model.feature_name() == manifest["feature_columns"]
            assert np.isfinite(
                model.predict(np.array([[0, 4, 42]]), num_threads=1)
            ).all()
        report = load_reports(root / "models")[result.name]
        assert report["target_basis"] == RECORDED_TARGET_BASIS
        monthly = report["monthly"]
        assert set(monthly) == {"2024-02", "2024-03"}
        assert monthly["2024-02"]["rental_0_30"]["samples"] == 301
        assert monthly["2024-03"]["rental_0_30"]["samples"] == 264
        assert (
            monthly["2024-02"]["rental_0_30"]["mae"]
            != monthly["2024-03"]["rental_0_30"]["mae"]
        )
        assert report["overall"]["rental_0_30"]["samples"] == 565
        assert report["overall"]["rental_0_60"]["samples"] == 471
        assert report["overall"]["inventory_60"]["samples"] == 1, report[
            "inventory_notes"
        ]
        for key in ("rental_0_30", "return_0_60", "inventory_60"):
            scores = [month[key] for month in monthly.values() if month[key]["samples"]]
            samples = sum(score["samples"] for score in scores)
            overall = report["overall"][key]
            assert overall["samples"] == samples
            assert overall["mae"] == pytest.approx(
                sum(score["mae"] * score["samples"] for score in scores) / samples
            )


@pytest.mark.parametrize(
    ("third_manifest", "error"),
    [
        (json.dumps({"target_basis": CONFIRMED_TARGET_BASIS}), "정답 기준이 다른 월"),
        (None, "정답 기준을 확인할 수 없는 월"),
        ("{}", "정답 기준을 확인할 수 없는 월"),
    ],
)
def test_rejects_incompatible_targets_before_loading_parquet(
    tmp_path: Path, third_manifest: str | None, error: str
) -> None:
    datasets = tmp_path / "sets"
    for month in ("2024-01", "2024-02", "2024-03"):
        folder = datasets / "features-base" / month
        folder.mkdir(parents=True)
        # Parquet을 열기 전에 기준이 확인되어야 합니다.
        (folder / "features.parquet").touch()
        (folder / "targets.parquet").touch()
        metadata = (
            third_manifest
            if month == "2024-03"
            else json.dumps({"target_basis": RECORDED_TARGET_BASIS})
        )
        if metadata is not None:
            (folder / "manifest.json").write_text(metadata, encoding="utf-8")

    models = tmp_path / "models"
    with pytest.raises(ValueError, match=rf"{error}.*2024-03"):
        train_model_c(
            datasets,
            models,
            Selection("features-base", ("2024-01",), "2024-02", "2024-03"),
        )
    assert not models.exists()


@pytest.mark.parametrize("manifest", [None, "{}", "{"])
def test_saved_report_can_be_compared_without_target_basis(
    tmp_path: Path, manifest: str | None
) -> None:
    run = tmp_path / "run-previous"
    run.mkdir()
    metrics = {
        "run_id": run.name,
        "monthly": {"2024-05": {"rental_0_30": {"mae": 1.2, "samples": 30}}},
        "overall": {"rental_0_30": {"mae": 1.2, "samples": 30}},
    }
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if manifest is not None:
        (run / "manifest.json").write_text(manifest, encoding="utf-8")
    assert load_reports(tmp_path) == {run.name: {**metrics, "target_basis": None}}


def test_disallows_overlap_and_missing_validation_months() -> None:
    available = {"2024-01", "2024-02", "2024-04"}
    with pytest.raises(ValueError, match="앞서야"):
        validation_months(("2024-02",), "2024-02", "2024-04", available)
    with pytest.raises(ValueError, match="2024-03"):
        validation_months(("2024-01",), "2024-02", "2024-04", available)
