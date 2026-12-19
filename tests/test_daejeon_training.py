"""타슈 정제 표부터 지역별 모델 게시까지 작은 기간으로 검증한다."""

import json
import sys
from pathlib import Path

import duckdb
import pytest

from ai_backend.features.daejeon_monthly import source_path
from ai_backend.features.daejeon_periods import split
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.regions import DAEJEON, regional_output
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.evaluate_model_c import evaluate_saved_model, evaluation_months
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import (
    evaluation_reports,
    list_model_runs,
    saved_report,
)
from ai_backend.training.train_model_c import Selection, main, train_model_c

SELECTION = Selection("features-base", ("2025-06",), "2025-07", "2025-07")


def metadata(path: Path, **values):
    path.write_text(json.dumps({"region": DAEJEON, **values}), encoding="utf-8")


@pytest.fixture
def monthly(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    plan = MonthlyPipeline(drive, tmp_path / "sets", (), DAEJEON)
    stations = source_path(drive, "monthly_stations", "2025-06")
    stations.parent.mkdir(parents=True)
    with duckdb.connect() as db:
        db.sql("""
            SELECT station_no, snapshot_month, last_day AS month_end_exclusive_kst,
                   false AS excluded_from_trips, 66 AS nx, 101 AS ny
            FROM (VALUES ('ST0003'), ('ST0004')) AS s(station_no)
            CROSS JOIN (VALUES ('2025-05', TIMESTAMP '2025-06-01'),
                               ('2025-06', TIMESTAMP '2025-07-01'),
                               ('2025-12', TIMESTAMP '2026-01-01')) AS m(snapshot_month, last_day)
        """).write_parquet(str(stations))
        metadata(
            stations.parent.parent / "manifest.json",
            trip_checksums={"2025-05": "may", "2025-06": "june", "2025-12": "dec"},
            outputs={
                "monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 6}
            },
        )
        for month, last in (("2025-06", "30"), ("2025-07", "31"), ("2026-01", "31")):
            target = source_path(drive, "targets", month)
            target.parent.mkdir(parents=True)
            # 경계 뒤 정답까지 일부러 채워 분할 바깥 값이 실제로 차단되는지 검사한다.
            db.sql(
                """
                WITH keys AS (
                    SELECT station_no, t AS prediction_at_kst
                    FROM (VALUES ('ST0003'), ('ST0004')) AS s(station_no)
                    CROSS JOIN range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS d(t)
                    UNION ALL SELECT 'ST0003', t FROM (VALUES
                        (?::TIMESTAMP), (?::TIMESTAMP), (?::TIMESTAMP)) AS x(t)
                )
                SELECT *, hour(prediction_at_kst) % 4 AS target_rental_0_30,
                       minute(prediction_at_kst) % 3 AS target_return_0_30,
                       hour(prediction_at_kst) % 5 AS target_rental_30_60,
                       minute(prediction_at_kst) % 4 AS target_return_30_60
                FROM keys
            """,
                params=[
                    f"{month}-01",
                    f"{month}-02",
                    *(f"{month}-{last} {at}" for at in ("23:00", "23:30", "23:40")),
                ],
            ).write_parquet(str(target))
            metadata(
                target.with_name("manifest.json"),
                month=month,
                split=split(month),
                target_basis=RECORDED_TARGET_BASIS,
                gap_policy="within_split",
                sha256=checksum(target),
            )
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    return plan


@pytest.mark.parametrize(
    "algorithm,settings",
    [
        ("lightgbm", {"rounds": 2, "num_threads": 1}),
        ("xgboost", {"rounds": 2, "nthread": 1, "max_bin": 32}),
        ("catboost", {"rounds": 2, "thread_count": 1, "depth": 3}),
        ("random_forest", {"n_estimators": 3, "n_jobs": 1, "min_samples_leaf": 2}),
    ],
)
def test_daejeon_training_and_publication(monthly, tmp_path, algorithm, settings):
    models = tmp_path / "models"
    datasets = monthly.datasets
    if algorithm == "lightgbm":
        for month in ("2025-06", "2025-07"):
            monthly.publish(month, monthly.verify(month))
        datasets = monthly.drive / "regions/daejeon/training_sets"
    saved = train_model_c(
        datasets,
        models,
        SELECTION,
        region=DAEJEON,
        algorithm=algorithm,
        settings=settings,
        require_tracking=True,
        share_drive=monthly.drive,
    )
    assert saved.parent == regional_output(models, DAEJEON)
    assert not (monthly.drive / "models").exists()
    assert list_model_runs(models, monthly.drive) == ([], 0)
    [shared], skipped = list_model_runs(
        tmp_path / "empty", monthly.drive, region=DAEJEON
    )
    assert not skipped and shared.region == DAEJEON
    assert (
        shared.folder
        == monthly.drive / "regions/daejeon/models" / algorithm / saved.name
    )
    assert set(shared.files) == set(TARGETS)
    assert all(path.stat().st_size > 0 for path in shared.files.values())
    info = shared.manifest
    assert info["region"] == DAEJEON and info["target_basis"] == RECORDED_TARGET_BASIS
    assert "station_no" in info["categorical"]
    if algorithm != "catboost":
        assert info["category_values"]["station_no"] == ["ST0003", "ST0004"]
    metrics = json.loads((saved / "metrics.json").read_bytes())
    assert metrics["comparison_context"]["region"] == DAEJEON
    assert metrics["region"] == DAEJEON and metrics["selection_score"] is not None
    assert (
        "inventory_60" not in metrics["overall"]
        and "inventory_comparison" not in metrics
    )
    for key in TARGETS:
        count = 290 if key.endswith("_0_30") else 289
        assert info["training_rows"][key] == metrics["overall"][key]["samples"] == count
    assert metrics["overall"]["rental_0_60"]["samples"] == 289
    export = json.loads((saved / "run.json").read_bytes())["mlflow"]
    assert export["params"]["region"] == DAEJEON
    assert info["target_policy"] == export["params"]["target_policy"] == "A"
    assert metrics["target_policy_version"] == "v1"

    # Drive 사본의 범주형 변환을 복원해 최초 검증과 같은 정답을 채점한다.
    rescored = evaluate_saved_model(shared, datasets, "2025-07", "2025-07")
    assert rescored["region"] == DAEJEON
    assert rescored["selection_score"] == pytest.approx(metrics["selection_score"])
    assert "inventory_60" not in saved_report(shared)["overall"]
    for target in TARGETS:
        assert rescored["overall"][target] == pytest.approx(metrics["overall"][target])


def test_daejeon_independent_evaluation_is_scoped_and_reloaded(monthly, tmp_path):
    models = tmp_path / "models"
    monthly.generate("2026-01")
    train_model_c(
        monthly.datasets,
        models,
        SELECTION,
        region=DAEJEON,
        settings={"rounds": 2, "num_threads": 1},
    )
    [model], _ = list_model_runs(models, None, region=DAEJEON)
    report = evaluate_saved_model(
        model,
        monthly.datasets,
        "2026-01",
        "2026-01",
        evaluation_kind="independent_test",
        record_to=models,
        share_drive=monthly.drive,
    )
    assert report["record_warning"] is None
    assert report["comparison_context"]["region"] == DAEJEON
    assert report["overall"]["rental_0_30"]["samples"] == 290
    assert report["overall"]["rental_30_60"]["samples"] == 289
    local = (
        regional_output(models, DAEJEON)
        / "evaluations"
        / model.identity
        / report["evaluation_id"]
    )
    assert (
        not (models / "evaluations").exists()
        and not (monthly.drive / "models").exists()
    )
    assert (
        json.loads((local / "run.json").read_bytes())["mlflow"]["params"]["region"]
        == DAEJEON
    )
    for root, drive in ((models, None), (tmp_path / "empty", monthly.drive)):
        [(_, saved)] = evaluation_reports(model, root, drive).values()
        assert saved["region"] == DAEJEON and "inventory_60" not in saved["overall"]
        assert saved["evaluation_kind"] == "independent_test"
        assert saved["evaluation_months"] == ["2026-01"]
        assert saved["comparison_context"] == report["comparison_context"]
    for month, kind in (
        ("2026-01", "revalidation"),
        ("2025-12", "independent_test"),
        ("2026-07", "independent_test"),
        ("2026-07", "revalidation"),
    ):
        with pytest.raises(ValueError, match="대전"):
            evaluation_months(model, month, month, {month}, kind)
    with pytest.raises(ValueError, match="서울 전용"):
        evaluate_saved_model(
            model, monthly.datasets, "2025-07", "2025-07", inventory_dir=tmp_path
        )

    path = monthly.folder("2025-07") / "manifest.json"
    original = json.loads(path.read_bytes())
    for change, message in (
        ({"target_basis": CONFIRMED_TARGET_BASIS}, "정답 기준"),
        ({"split": "train"}, "기록 기반"),
        ({"dataset_id": "changed"}, "체크섬"),
    ):
        path.write_text(json.dumps(original | change), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            evaluate_saved_model(model, monthly.datasets, "2025-07", "2025-07")


def test_daejeon_cli_selects_the_regional_months(monthly, tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    settings.write_text('{"rounds": 2, "num_threads": 1}', encoding="utf-8")
    monkeypatch.delenv("MODUTA_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model_c",
            "--region",
            DAEJEON,
            "--profile",
            "features-base",
            "--train-months",
            "2025-06",
            "--validation-start",
            "2025-07",
            "--validation-end",
            "2025-07",
            "--dataset-dir",
            str(monthly.datasets),
            "--models-dir",
            str(tmp_path / "models"),
            "--settings",
            str(settings),
        ],
    )
    main()
    [model], _ = list_model_runs(tmp_path / "models", None, region=DAEJEON)
    assert model.region == DAEJEON and model.training_months == ("2025-06",)


@pytest.mark.parametrize(
    "train,valid,tuning",
    [
        ("2025-07", "2025-08", ()),
        ("2025-05", "2025-06", ()),
        ("2025-06", "2026-01", ()),
        ("2025-06", "2026-07", ()),
        ("2025-06", "2025-07", ("2026-01",)),
    ],
)
def test_wrong_periods_are_blocked_before_training(tmp_path, train, valid, tuning):
    with pytest.raises(ValueError, match="대전"):
        train_model_c(
            tmp_path / "sets",
            tmp_path / "models",
            Selection("features-base", (train,), valid, valid),
            region=DAEJEON,
            tuning_validation_months=tuning,
        )
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize(
    "change,message",
    [
        ({"region": "seoul"}, "지역"),
        ({"split": "test"}, "기록 기반"),
        ({"target_basis": CONFIRMED_TARGET_BASIS}, "정답 기준"),
        ({"gap_policy": "unknown"}, "기록 기반"),
        ({"dataset_id": "mismatch"}, "체크섬"),
    ],
)
def test_recheck_selected_month_before_fit(monthly, change, message):
    sources = output_profiles(monthly.output, region=DAEJEON)[monthly.profile]
    path = monthly.folder("2025-07") / "manifest.json"
    path.write_text(
        json.dumps({**json.loads(path.read_bytes()), **change}), encoding="utf-8"
    )
    with (
        pytest.raises(ValueError, match=message),
        prepare_model_c_data(
            monthly.output,
            monthly.profile,
            sources,
            ("2025-06",),
            ("2025-07",),
            threads=1,
            region=DAEJEON,
        ),
    ):
        pytest.fail("다른 지역 또는 정답 기준의 월이 학습에 포함됐습니다.")
