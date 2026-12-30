import json
import shutil
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sklearn
import skops
import xgboost as xgb
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

from ai_backend.features.data_versions import dataset_checksum
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.training import evaluate_model_c as evaluation_module
from ai_backend.training import train_model_c as training_module
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.evaluate_model_c import (
    evaluate_saved_model,
    restore_catboost,
    restore_random_forest,
    restore_xgboost,
)
from ai_backend.training.lightgbm_settings import resolve_lightgbm_settings
from ai_backend.training.model_c_data import TARGETS, validation_months
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import (
    evaluation_label,
    evaluation_reports,
    list_model_runs,
    model_labels,
    read_model_run,
    saved_report,
)
from ai_backend.training.run_history import (
    EXPERIMENT,
    SOURCE_RUN_TAG,
    Operator,
    import_run,
    list_training_failures,
    publish_run,
    tracked_run,
    tracking_client,
)
from ai_backend.training.train_model_c import (
    Selection,
    fit_model_c,
    load_reports,
    score_model_c,
    train_model_c,
)
from ai_backend.training.train_model_c import (
    main as train_cli,
)
from ai_backend.training.xgboost_adapter import categorical_frame
from ai_backend.ui.model_validation import saved_key, scan_validation_sources


def assert_diagnostics(report, method):
    # 작은 예제는 모든 유효 검증 행을 포함하므로 마지막 점과 전체 MAE가 같다.
    records = report["training_diagnostics"]
    assert len(records) == 4
    for target, row in records.items():
        assert row["method"] == method
        assert 0 < len(row["curve"]) <= 10
        assert row["curve"][-1]["round"] == row["rounds"]
        assert row["train_n"] > 0
        assert row["validation_n"] == report["overall"][target]["samples"]
        if row["validation_n"]:
            assert row["curve"][-1]["validation"] == pytest.approx(
                report["overall"][target]["mae"], abs=1e-6
            )
    assert (
        report["inventory_breakdown"]["60"]["capacity"]["unknown"]["samples"]
        == report["overall"]["inventory_60"]["samples"]
    )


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


def test_prepared_months_support_multiple_fits_without_source_files(
    tmp_path: Path,
) -> None:
    dataset_dir, inventory = make_training_fixture(tmp_path)
    sources = output_profiles(dataset_dir)["features-base"]
    with (
        pytest.raises(ValueError, match="학습 월"),
        prepare_model_c_data(
            dataset_dir, "features-base", sources, ("2024-02",), ("2024-02",), threads=1
        ),
    ):
        pytest.fail("학습과 검증에 같은 월이 허용됐습니다.")
    prepared_months = []
    with prepare_model_c_data(
        dataset_dir,
        "features-base",
        sources,
        ("2024-01",),
        ("2024-02",),
        threads=1,
        progress=prepared_months.append,
    ) as data:
        scratch = data.staged["2024-01"].parent
        dataset_dir.rename(tmp_path / "offline-sets")
        assert data.training_rows == dict(
            zip(TARGETS, [301, 301, 250, 300], strict=True)
        )
        assert data.validation_rows == data.training_rows
        for rounds in (2, 4):
            models = fit_model_c(
                data, rounds=rounds, threads=1, report=lambda event: None
            )
            scores = score_model_c(data, models, threads=1, inventory_dir=inventory)
            assert list(models) == list(TARGETS)
            assert all(model.current_iteration() == rounds for model in models.values())
            assert scores["overall"]["rental_30_60"]["samples"] == 250
            assert scores["overall"]["inventory_60"]["samples"] == 1
    assert prepared_months == ["2024-01", "2024-02"]
    assert not scratch.exists()


def test_random_forest_fits_each_observed_target_and_scores_unseen_labels(
    tmp_path, monkeypatch
):
    dataset_dir, inventory = make_training_fixture(tmp_path)
    sources = output_profiles(dataset_dir)["features-base"]
    scratch = tmp_path / "임시 배열"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    for month, holiday in (("2024-01", "신정"), ("2024-02", "설날")):
        for path in sources[month]:
            table = pq.read_table(path)
            if month == "2024-02":
                stations = [
                    "3" if s == "2" else s for s in table["station_no"].to_pylist()
                ]
                table = table.set_column(0, "station_no", pa.array(stations))
            if path.name == "features.parquet":
                table = table.append_column(
                    "holiday_name",
                    pa.array([holiday if i % 3 else None for i in range(len(table))]),
                )
            pq.write_table(table, path)
    progress = []
    with prepare_model_c_data(
        dataset_dir, "features-base", sources, ("2024-01",), ("2024-02",), threads=1
    ) as data:
        assert data.encoding == {"station_no": ["1", "2"], "holiday_name": ["신정"]}
        models = fit_model_c(
            data,
            algorithm="random_forest",
            settings={"n_estimators": 13, "min_samples_leaf": 2, "max_samples": 1.0},
            threads=1,
            report=progress.append,
        )
        assert list(models) == list(TARGETS)
        for target, model in models.items():
            assert len(model.estimators_) == 13
            assert len(model.estimators_samples_[0]) == data.training_rows[target]
            assert model.n_jobs == 1
        assert progress[-1].fraction == 1.0
        assert [p.fraction for p in progress] == sorted(p.fraction for p in progress)
        scores = score_model_c(
            data, models, algorithm="random_forest", threads=2, inventory_dir=inventory
        )
        assert all(model.n_jobs == 1 for model in models.values())
        for target in TARGETS:
            assert scores["overall"][target]["samples"] == data.validation_rows[target]
            assert np.isfinite(scores["overall"][target]["mae"])
        assert scores["overall"]["inventory_60"]["samples"] == 1
        with pytest.raises(ValueError, match="학습에 사용할 정답"):
            fit_model_c(
                replace(data, training_rows=data.training_rows | {TARGETS[0]: 0}),
                algorithm="random_forest",
                report=progress.append,
            )
    assert list(scratch.iterdir()) == []


def test_random_forest_shared_bundle_revalidates_and_imports_mlflow(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, inventory = make_training_fixture(tmp_path)
    for month, holiday in (("2024-01", "신정"), ("2024-02", "설날"), ("2024-03", None)):
        path = datasets / "features-base" / month / "features.parquet"
        table = pq.read_table(path)
        holidays = pa.array([holiday] * len(table), type=pa.string())
        pq.write_table(table.append_column("holiday_name", holidays), path)

    drive = tmp_path / "공유"
    drive.mkdir()
    local = train_model_c(
        datasets,
        tmp_path / "학습 모델",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        algorithm="random_forest",
        settings={"n_estimators": 5, "n_jobs": 1, "min_samples_leaf": 2},
        inventory_dir=inventory,
        tracking_dir=tmp_path / "tracking",
        operator=Operator("team-01", "팀원"),
        run_description="공휴일 포함\r\n기본 모델과 비교",
        share_drive=drive,
        require_tracking=True,
    )
    runs, skipped = list_model_runs(local.parent, drive)
    (run,) = runs
    assert not skipped and run.folder == drive / "models" / "random_forest" / local.name
    assert run.label.startswith("Random Forest")
    assert run.manifest["category_values"]["holiday_name"] == ["신정"]
    assert run.manifest["random_forest_version"] == sklearn.__version__
    assert run.manifest["skops_version"] == skops.__version__
    assert "training_order_version" not in run.manifest
    for target in TARGETS:
        assert run.files[target].name == f"{target}.skops"
        assert (
            run.files[target].read_bytes()
            == (local / run.files[target].name).read_bytes()
        )

    # 다른 PC에는 공유본과 학습셋만 있다고 가정한다.
    local.rename(tmp_path / "offline")
    other = tmp_path / "other-tracking"
    imported = import_run(run.folder, other)
    client = tracking_client(other)
    history = client.get_run(imported)
    assert history.data.params["algorithm"] == "random_forest"
    assert (
        history.data.tags["mlflow.note.content"]
        == run.description
        == "공휴일 포함\n기본 모델과 비교"
    )
    assert history.data.params["rounds"] == "5"
    assert history.data.params["n_jobs"] == "1"
    assert history.data.params["skops_version"] == skops.__version__
    assert history.data.tags["moduta.operator_id"] == "team-01"
    assert history.data.metrics["validation/inventory_60/samples"] == 1
    assert {
        f.path for f in client.list_artifacts(imported) if f.path.endswith(".skops")
    } == {path.name for path in run.files.values()}
    result = evaluate_saved_model(
        run,
        datasets,
        "2024-02",
        "2024-02",
        inventory_dir=inventory,
        record_to=tmp_path / "evaluated",
        tracking_dir=other,
        share_drive=drive,
    )
    assert not result["record_warning"]
    # 학습과 재검증 시 병렬 트리의 예측 합산 순서가 달라질 수 있다.
    assert_diagnostics(saved_report(run), "impurity_decrease")
    expected = saved_report(run)["overall"]
    assert result["overall"].keys() == expected.keys()
    for key, scores in expected.items():
        assert result["overall"][key]["samples"] == scores["samples"]
        assert result["overall"][key] == pytest.approx(scores, abs=1e-12, rel=1e-12)
    shared_eval = (
        drive / "models" / "evaluations" / run.identity / result["evaluation_id"]
    )
    assert (shared_eval / "artifacts" / "metrics.json").is_file()
    independent = evaluate_saved_model(
        run,
        datasets,
        "2024-03",
        "2024-03",
        evaluation_kind="independent_test",
        inventory_dir=inventory,
    )
    # 두 대여소의 22시간 실적에 말일 23:20의 30분 정답 한 건도 포함된다.
    assert independent["evaluation_months"] == ["2024-03"]
    assert independent["overall"]["rental_0_30"]["samples"] == 22 * 6 * 2 + 1

    with duckdb.connect() as db:
        swapped = dict(run.files)
        a, b = TARGETS[:2]
        swapped[a], swapped[b] = swapped[b], swapped[a]
        with pytest.raises(ValueError, match="정답"):
            restore_random_forest(db, replace(run, files=swapped), 1)
        with pytest.raises(ValueError, match="피처 순서"):
            restore_random_forest(db, replace(run, columns=run.columns[::-1]), 1)
        encoding = run.manifest["category_values"] | {"station_no": ["2", "1"]}
        with pytest.raises(ValueError, match="범주 코드"):
            restore_random_forest(
                db,
                replace(run, manifest=run.manifest | {"category_values": encoding}),
                1,
            )
        with pytest.raises(ValueError, match="scikit-learn"):
            restore_random_forest(
                db,
                replace(run, manifest=run.manifest | {"random_forest_version": "0"}),
                1,
            )
        run.files[a].write_bytes(b"truncated")
        with pytest.raises(ValueError, match="Random Forest"):
            restore_random_forest(db, run, 1)


def test_cli_settings_match_boosters_manifest_and_mlflow(tmp_path, monkeypatch):
    datasets, _ = make_training_fixture(tmp_path)
    models = tmp_path / "models"
    tracking = tmp_path / "tracking"
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tracking))
    monkeypatch.delenv("MODUTA_DRIVE_ROOT", raising=False)
    config = {
        "objective": "huber",
        "alpha": 0.8,
        "learning_rate": 0.06,
        "seed": 51,
        "num_threads": 1,
        "rounds": 3,
    }
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model_c",
            "--profile",
            "features-base",
            "--train-months",
            "2024-01",
            "--validation-start",
            "2024-02",
            "--validation-end",
            "2024-02",
            "--dataset-dir",
            str(datasets),
            "--models-dir",
            str(models),
            "--settings",
            str(settings_file),
            "--run-description",
            "설정 파일 비교",
        ],
    )
    train_cli()
    (folder,) = models.glob("run-*")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = resolve_lightgbm_settings(config)
    assert manifest["run_description"] == "설정 파일 비교"
    assert manifest["training_settings"] == expected
    assert manifest["rounds"] == 3
    assert manifest["lightgbm_version"] == lgb.__version__
    assert manifest["training_order_version"] == "month-station-time-v1"
    params = tracking_client(tracking).get_run(manifest["mlflow_run_id"]).data.params
    assert {key: params[key] for key in expected} == {
        key: str(value) for key, value in expected.items()
    }
    assert params["lightgbm_version"] == lgb.__version__
    assert params["training_order_version"] == manifest["training_order_version"]
    for target in TARGETS:
        raw = (folder / manifest["models"][target]).read_text(encoding="utf-8")
        booster = lgb.Booster(model_str=raw)
        assert booster.current_iteration() == 3
        assert booster.dump_model()["objective"] == "huber"
        for key in ("alpha", "learning_rate", "seed", "num_threads"):
            assert f"[{key}: {config[key]}]" in raw


def test_xgboost_boolean_matrix_keeps_false_and_missing_distinct():
    batch = pa.record_batch(
        {
            "flag": pa.array([True, False, None], type=pa.bool_()),
            "unknown_flag": pa.nulls(3, type=pa.bool_()),
        }
    )
    frame = categorical_frame(batch, ("flag", "unknown_flag"), {})
    matrix = xgb.DMatrix(frame, nthread=1).get_data()
    # XGBoost's sparse view includes the observed zero but omits missing entries.
    np.testing.assert_array_equal(matrix.indptr, [0, 1, 2, 2])
    np.testing.assert_array_equal(matrix.indices, [0, 0])
    np.testing.assert_array_equal(matrix.data, [1, 0])


def test_xgboost_bundle_preserves_predictions_with_unseen_categories(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.setattr("ai_backend.training.xgboost_adapter.BATCH_ROWS", 64)
    datasets, inventory = make_training_fixture(tmp_path)
    profile = datasets / "features-base"
    # No holiday occurs in January. February introduces a holiday and a new station.
    for month in ("2024-01", "2024-02"):
        for name in ("features", "targets"):
            path = profile / month / f"{name}.parquet"
            table = pq.read_table(path)
            if month == "2024-02":
                station_ids = [
                    "신설" if value == "2" else value
                    for value in table["station_no"].to_pylist()
                ]
                table = table.set_column(
                    table.schema.get_field_index("station_no"),
                    "station_no",
                    pa.array(station_ids),
                )
            if name == "features":
                holiday = None if month == "2024-01" else "설날"
                table = table.append_column(
                    "holiday_name", pa.array([holiday] * len(table), type=pa.string())
                )
                flags = [
                    (True, False, None)[slot % 3]
                    for slot in table["slot_10min"].to_pylist()
                ]
                table = table.append_column(
                    "is_holiday", pa.array(flags, type=pa.bool_())
                )
            pq.write_table(table, path)

    before = {}
    batch = pa.record_batch(
        {
            "station_no": ["1", "신설", None, "1"],
            "weekday": [1, 7, None, 1],
            "slot_10min": [45, 45, 45, 45],
            "holiday_name": [None, "설날", None, None],
            "is_holiday": [True, None, None, False],
        }
    )
    original_scoring = training_module.xgboost_scoring

    def capture_predictions(*args, **kwargs):
        scorer = original_scoring(*args, **kwargs)
        before.update(scorer.predict(batch))
        return scorer

    monkeypatch.setattr(training_module, "xgboost_scoring", capture_predictions)
    drive = tmp_path / "공유"
    drive.mkdir()
    local = train_model_c(
        datasets,
        tmp_path / "모델",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        algorithm="xgboost",
        settings={"rounds": 3, "nthread": 1, "max_bin": 32},
        inventory_dir=inventory,
        tracking_dir=tmp_path / "mlflow",
        share_drive=drive,
        require_tracking=True,
    )
    runs, skipped = list_model_runs(tmp_path / "empty", drive)
    (run,) = runs
    assert skipped == 0 and run.version == local.name and run.algorithm == "xgboost"
    assert run.manifest["category_values"]["station_no"] == ["1", "2"]
    assert run.manifest["category_values"]["holiday_name"] == []
    assert run.manifest["training_settings"]["max_bin"] == 32
    assert run.manifest["training_rows"] == dict(
        zip(TARGETS, [301, 301, 250, 300], strict=True)
    )
    assert set(before) == set(TARGETS)
    after = restore_xgboost(run, threads=1).predict(batch)
    for key in TARGETS:
        assert run.files[key].suffix == ".ubj"
        assert np.isfinite(after[key]).all()
        assert (
            after[key][1] == after[key][2]
        )  # Unseen categories follow the missing branch.
        np.testing.assert_array_equal(before[key], after[key])
    scored = evaluate_saved_model(
        run, datasets, "2024-02", "2024-02", inventory_dir=inventory
    )
    saved = json.loads((local / "metrics.json").read_text(encoding="utf-8"))
    assert_diagnostics(saved, "total_gain")
    assert scored["overall"] == saved["overall"]
    assert scored["overall"]["inventory_60"]["samples"] == 1


def test_catboost_retry_recovers_only_intact_completed_targets(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    models = tmp_path / "models"
    args = (
        datasets,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
    )
    options = {
        "algorithm": "catboost",
        "settings": {"rounds": 2, "thread_count": 1},
        "tracking_dir": tmp_path / "tracking",
    }
    targets = list(TARGETS)

    def interrupt(event):
        if event.stage == "fit" and event.fitted == 2:
            raise RuntimeError("interrupt after two targets")

    with pytest.raises(RuntimeError, match="interrupt after two targets"):
        train_model_c(*args, **options, progress=interrupt)
    assert not list(models.glob("run-*"))
    checkpoint = next((models / ".catboost").glob("*/fit.lock")).parent
    assert sorted(p.stem for p in checkpoint.glob("*.cbm")) == sorted(targets[:2])
    (checkpoint / f"{targets[1]}.cbm").write_bytes(b"truncated")

    progress = []
    saved = train_model_c(*args, **options, progress=progress.append)
    assert (
        json.loads((saved / "manifest.json").read_bytes())["resumed_targets"]
        == targets[:1]
    )
    assert [
        event.fitted for event in progress if "완료 모델 복원" in event.message
    ] == [1]
    events = [
        json.loads(line)
        for line in (models / ".catboost" / f"{saved.name}.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [e["target"] for e in events if e["stage"] == "restored"] == targets[:1]
    fits = [e for e in events if e["stage"] == "pool_ready"]
    assert [e["target"] for e in fits] == targets[1:]
    assert all(e["worker_rss_bytes"] > 0 and e["parent_rss_bytes"] > 0 for e in fits)
    exports = [e for e in events if e["stage"] == "export_done"]
    assert len(exports) == len(fits)
    assert all(
        Path(e["scratch_dir"]).parent == scratch
        and e["tsv_bytes"] > 0
        and e["disk_free_bytes"] > 0
        for e in exports
    )
    assert list(scratch.iterdir()) == []
    assert len(list(saved.glob("*.cbm"))) == 4
    assert not list(checkpoint.glob("*.cbm"))


def test_catboost_shared_bundle_restores_categories_and_predictions(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, inventory = make_training_fixture(tmp_path)
    token = training_module.CATBOOST_MISSING_TOKEN
    for month in ("2024-01", "2024-02"):
        folder = datasets / "features-base" / month
        for name in ("features", "targets"):
            path = folder / f"{name}.parquet"
            table = pq.read_table(path)
            # The literal missing token is a valid source label with different demand.
            keys = zip(
                table["station_no"].to_pylist(),
                table["prediction_at_kst"].to_pylist(),
                strict=True,
            )
            flags = [crc32(f"{station}-{when}".encode()) % 2 for station, when in keys]
            if name == "features":
                values = [token if flag else None for flag in flags]
                if month == "2024-02":
                    values[0] = '신규 행사\t"봄"\n2일차'
                table = table.append_column(
                    "holiday_name", pa.array(values, type=pa.string())
                )
            else:
                label = "target_rental_0_30"
                table = table.set_column(
                    table.schema.get_field_index(label),
                    label,
                    pa.array([20 * flag for flag in flags]),
                )
            pq.write_table(table, path)

    probe = pa.table(
        {
            "station_no": ["1", "1", "새 대여소"],
            "weekday": [1, 1, None],
            "slot_10min": [45, 45, 45],
            "holiday_name": [token, None, '신규 행사\t"봄"\n2일차'],
        }
    )

    def predict_probe(scorer):
        with duckdb.connect() as db:
            db.register("probe", probe)
            rows = db.sql(f"SELECT {scorer.fields} FROM probe x").to_arrow_table()
        return scorer.predict(rows.to_batches()[0])

    before = {}
    original_scoring = training_module.catboost_scoring

    def capture(*args, **kwargs):
        scoring = original_scoring(*args, **kwargs)
        before.update(predict_probe(scoring))
        return scoring

    monkeypatch.setattr(training_module, "catboost_scoring", capture)

    drive = tmp_path / "팀 공유"
    drive.mkdir()
    local = train_model_c(
        datasets,
        tmp_path / "모델",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        algorithm="catboost",
        settings={"rounds": 18, "thread_count": 1, "depth": 4, "learning_rate": 0.25},
        inventory_dir=inventory,
        tracking_dir=tmp_path / "tracking",
        share_drive=drive,
        require_tracking=True,
    )
    runs, skipped = list_model_runs(tmp_path / "empty", drive)
    (shared,) = runs
    assert skipped == 0 and shared.folder == drive / "models" / "catboost" / local.name
    assert shared.manifest["category_missing_token"] == token
    assert (
        shared.manifest["category_encoding"]
        == training_module.CATBOOST_CATEGORY_ENCODING
    )
    assert shared.manifest["training_rows"] == dict(
        zip(TARGETS, [301, 301, 250, 300], strict=True)
    )
    assert {path.suffix for path in shared.files.values()} == {".cbm"}
    params = (
        tracking_client(tmp_path / "tracking")
        .get_run(shared.manifest["mlflow_run_id"])
        .data.params
    )
    assert (
        params["algorithm"] == "catboost"
        and params["catboost_version"] == shared.manifest["catboost_version"]
    )
    for key, value in shared.manifest["training_settings"].items():
        assert params[key] == str(value)
    after = predict_probe(restore_catboost(shared, threads=1))
    assert set(before) == set(after) == set(TARGETS)
    for key in TARGETS:
        assert np.isfinite(after[key]).all()
        np.testing.assert_array_equal(after[key], before[key])
    assert after["rental_0_30"][0] > after["rental_0_30"][1] + 5
    rescored = evaluate_saved_model(
        shared, datasets, "2024-02", "2024-02", inventory_dir=inventory
    )
    saved = json.loads((local / "metrics.json").read_text(encoding="utf-8"))
    assert_diagnostics(saved, "PredictionValuesChange")
    assert rescored["overall"] == saved["overall"]
    assert rescored["overall"]["inventory_60"]["samples"] == 1
    for key in ("category_encoding", "category_missing_token"):
        incomplete = dict(shared.manifest)
        del incomplete[key]
        with pytest.raises(ValueError, match="범주형|category_missing_token"):
            restore_catboost(replace(shared, manifest=incomplete), threads=1)


def test_trains_four_models_and_scores_held_out_rows(monkeypatch) -> None:
    # Windows cannot remove a SQLite file while MLflow retains pooled connections.
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    with TemporaryDirectory(prefix="moduta-") as temp:
        root = Path(temp)
        datasets, inventory = make_training_fixture(root)
        selection = Selection("features-base", ("2024-01",), "2024-02", "2024-03")
        drive = root / "drive"
        stock = drive / INVENTORY_COUNTS
        stock.parent.mkdir(parents=True)
        shutil.copytree(inventory, stock)
        rentals = drive / RENTAL_COUNTS
        rentals.mkdir()
        duckdb.sql(
            """
            SELECT '1' AS station_no, t AS bucket_start_kst, 0 AS rental_count, 0 AS return_count
            FROM range(TIMESTAMP '2024-01-25 07:00', TIMESTAMP '2024-01-25 07:50',
                       INTERVAL '10 minutes') AS slots(t)
            """
        ).write_parquet(str(rentals / "2024-01.parquet"))
        operations, coverage = (drive / path for path in TARGET_EVIDENCE_FILES)
        operations.parent.mkdir(parents=True)
        evidence = duckdb.sql(
            """
            SELECT '1' AS station_no, TIMESTAMP '2024-01-25 07:00' AS start_kst,
                   TIMESTAMP '2024-01-25 08:00' AS end_kst
            """
        )
        evidence.write_parquet(str(operations))
        evidence.project("start_kst, end_kst").write_parquet(str(coverage))
        events = []
        result = train_model_c(
            datasets,
            root / "models",
            selection,
            rounds=6,
            progress=events.append,
            operator=Operator("ai-01", "팀원 A"),
            tracking_dir=root / "tracking",
            share_drive=drive,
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
        assert manifest["training_rows"]["rental_0_30"] == 301
        stages = manifest["training_telemetry"]["stages"]
        assert [s["stage"] for s in stages] == ["prepare", *TARGETS, "score", "verify"]
        assert all(s["seconds"] >= 0 and s["samples"] >= 2 for s in stages)
        assert manifest["training_rows"]["rental_30_60"] == 250
        assert manifest["category_values"]["station_no"] == ["1", "2"]
        for key in TARGETS:
            model = lgb.Booster(
                model_str=(result / f"{key}.txt").read_text(encoding="utf-8")
            )
            assert model.feature_name() == manifest["feature_columns"]
            assert np.isfinite(
                model.predict(np.array([[0, 4, 42]]), num_threads=1)
            ).all()
        report = load_reports(root / "models")[result.name]
        assert report["target_basis"] == RECORDED_TARGET_BASIS
        monthly = report["monthly"]
        assert set(monthly) == {"2024-02", "2024-03"}
        assert monthly["2024-02"]["rental_0_30"]["samples"] == 301
        assert monthly["2024-03"]["rental_0_30"]["samples"] == 265
        assert (
            monthly["2024-02"]["rental_0_30"]["mae"]
            != monthly["2024-03"]["rental_0_30"]["mae"]
        )
        assert report["overall"]["rental_0_30"]["samples"] == 566
        assert report["overall"]["rental_0_60"]["samples"] == 471
        assert report["overall"]["inventory_60"]["samples"] == 1, report[
            "inventory_notes"
        ]
        comparison = report["inventory_comparison"]
        assert comparison["overall"]["samples"] == 1
        assert comparison["overall"]["observed_samples"] == 1
        assert comparison["overall"]["persistence"]["mae"] == 1
        assert comparison["overall"]["historical"]["mae"] == 1
        assert comparison["periods"]["morning"]["samples"] == 1
        for key in ("rental_0_30", "return_0_60", "inventory_60"):
            scores = [month[key] for month in monthly.values() if month[key]["samples"]]
            samples = sum(score["samples"] for score in scores)
            overall = report["overall"][key]
            assert overall["samples"] == samples
            assert overall["mae"] == pytest.approx(
                sum(score["mae"] * score["samples"] for score in scores) / samples
            )

        folder = drive / "models" / "lightgbm" / result.name
        runs, skipped = list_model_runs(root / "models", drive)
        assert not skipped and len(runs) == 1 and runs[0].source == "공유 Drive"
        assert runs[0].operator == Operator("ai-01", "팀원 A")
        assert_diagnostics(saved_report(runs[0]), "gain")
        assert saved_report(runs[0])["overall"] == report["overall"]
        assert saved_report(runs[0])["target_basis"] == RECORDED_TARGET_BASIS
        assert saved_report(runs[0])["inventory_comparison"] == comparison
        local_manifest = (result / "manifest.json").read_bytes()
        assert all("min_free_bytes" in stage for stage in stages)
        assert publish_run(result, drive) == folder
        assert (result / "manifest.json").read_bytes() == local_manifest
        shared = json.loads((folder / "artifacts/manifest.json").read_bytes())
        expected = json.loads(local_manifest)
        for stage in expected["training_telemetry"]["stages"]:
            del stage["min_free_bytes"]
        assert shared == expected
        recorded_client = tracking_client(root / "tracking")
        recorded = recorded_client.get_run(manifest["mlflow_run_id"])
        assert recorded.info.status == "FINISHED"
        assert recorded.data.tags["moduta.run_id"] == result.name
        assert recorded.data.tags["moduta.operator_id"] == "ai-01"
        assert recorded.data.params["rounds"] == "6"
        assert recorded.data.metrics["validation/inventory_60/samples"] == 1
        assert (
            recorded.data.metrics["validation/inventory_60_comparison/historical/mae"]
            == 1
        )
        assert {item.dataset.name for item in recorded.inputs.dataset_inputs} == {
            f"features-base/{month}" for month in ("2024-01", "2024-02", "2024-03")
        }
        assert all(len(item["sha256"]) == 64 for item in manifest["datasets"])
        other_tracking = root / "other-tracking"
        with (
            pytest.raises(ValueError, match="로컬 학습 실패"),
            tracked_run(
                other_tracking,
                result.name,
                datetime(2024, 1, 1, tzinfo=UTC),
                Operator("local-failed", "로컬 실행자"),
                {"rounds": 99},
            ) as failed,
        ):
            raise ValueError("로컬 학습 실패")
        [failed_run] = list_training_failures(other_tracking)
        assert failed_run.mlflow_run_id == failed.id

        model_name = f"{TARGETS[0]}.txt"
        remote_model = folder / "artifacts" / model_name
        contents = remote_model.read_bytes()
        remote_model.unlink()
        with pytest.raises(ValueError, match="산출물|누락"):
            import_run(folder, other_tracking)
        restored_client = tracking_client(other_tracking)
        assert not restored_client.search_runs(
            [restored_client.get_run(failed.id).info.experiment_id],
            "attributes.status = 'FINISHED'",
        )
        remote_model.write_bytes(contents)

        restored_id = import_run(folder, other_tracking)
        assert restored_id != recorded.info.run_id
        assert restored_id != failed.id
        assert import_run(folder, other_tracking) == restored_id
        local_artifacts = Path.from_uri(
            restored_client.get_run(restored_id).info.artifact_uri
        )
        local_model = local_artifacts / model_name
        local_model.unlink()
        assert import_run(folder, other_tracking) == restored_id
        changed = bytes([contents[0] ^ 1]) + contents[1:]
        local_model.write_bytes(changed)
        assert local_model.stat().st_size == remote_model.stat().st_size
        assert import_run(folder, other_tracking) == restored_id
        assert local_model.read_bytes() == contents

        copy_artifacts = MlflowClient.log_artifacts

        def alter_after_copy(client, run_id, local_dir, artifact_path=None):
            copy_artifacts(client, run_id, local_dir, artifact_path=artifact_path)
            assert run_id == restored_id
            local_model.write_bytes(changed)

        local_model.write_bytes(changed)
        with monkeypatch.context() as patched:
            patched.setattr(MlflowClient, "log_artifacts", alter_after_copy)
            with pytest.raises(
                ValueError, match="로컬 산출물의 내용이 일치하지 않습니다"
            ):
                import_run(folder, other_tracking)
        assert restored_client.get_run(restored_id).info.status == "FAILED"
        assert import_run(folder, other_tracking) == restored_id
        assert local_model.read_bytes() == contents

        assert restored_client.get_run(failed.id).info.status == "FAILED"
        restored = restored_client.get_run(restored_id)
        assert restored.info.start_time == recorded.info.start_time
        assert restored.info.end_time == recorded.info.end_time
        assert restored.data.metrics == recorded.data.metrics
        assert restored.data.tags == {
            **recorded.data.tags,
            SOURCE_RUN_TAG: recorded.info.run_id,
        }
        assert {
            item.dataset.name: item.to_dictionary()
            for item in restored.inputs.dataset_inputs
        } == {
            item.dataset.name: item.to_dictionary()
            for item in recorded.inputs.dataset_inputs
        }
        assert {item.path for item in restored_client.list_artifacts(restored_id)} == {
            "manifest.json",
            "metrics.json",
            *(f"{target}.txt" for target in TARGETS),
        }
        for target in TARGETS:
            name = f"{target}.txt"
            assert (local_artifacts / name).read_bytes() == (result / name).read_bytes()
        shared = drive / "training_sets"
        for month in monthly:
            shutil.copytree(
                datasets / "features-base" / month, shared / "features-base" / month
            )
        rescored = evaluate_saved_model(
            runs[0],
            shared,
            "2024-02",
            "2024-03",
            operator=Operator("ai-02", "팀원 B"),
            record_to=root / "models",
            tracking_dir=root / "other-tracking",
            share_drive=drive,
        )
        assert rescored["overall"] == report["overall"]
        assert rescored["target_basis"] == RECORDED_TARGET_BASIS
        assert rescored["inventory_comparison"] == comparison
        assert not rescored["record_warning"]

        def fail_input_logging(client, run_id, *, datasets):
            assert len(datasets) == 2
            raise MlflowException("입력 이력 기록 실패")

        with monkeypatch.context() as patched:
            patched.setattr(MlflowClient, "log_inputs", fail_input_logging)
            local_only = evaluate_saved_model(
                runs[0],
                shared,
                "2024-02",
                "2024-03",
                record_to=root / "models",
                tracking_dir=root / "other-tracking",
                share_drive=drive,
            )
        assert local_only["overall"] == rescored["overall"]
        assert "입력 이력 기록 실패" in local_only["record_warning"]
        relative = Path("evaluations") / runs[0].identity / local_only["evaluation_id"]
        local_folder = root / "models" / relative
        local_manifest = json.loads(
            (local_folder / "manifest.json").read_text(encoding="utf-8")
        )
        local_metrics = json.loads(
            (local_folder / "metrics.json").read_text(encoding="utf-8")
        )
        assert len(local_manifest["datasets"]) == 2
        assert local_metrics["overall"] == local_only["overall"]
        assert (
            restored_client.get_run(local_manifest["mlflow_run_id"]).info.status
            == "FAILED"
        )
        assert not (local_folder / "run.json").exists()
        assert not (drive / "models" / relative).exists()

        external_rentals = root / "extract" / "rental_10min"
        adjacent_rentals = rentals.with_name("alternative_extract")
        for extract in (external_rentals, adjacent_rentals):
            shutil.copytree(rentals, extract)
            extracted = evaluate_saved_model(
                runs[0],
                shared,
                "2024-02",
                "2024-03",
                rental_dir=extract,
                share_drive=drive,
            )
            assert extracted["inventory_comparison"]["overall"]["samples"] == 0
            assert (
                extracted["overall"]["inventory_60"]
                == report["overall"]["inventory_60"]
            )
        shutil.copytree(operations.parent, external_rentals.parent / "features")
        with_evidence = evaluate_saved_model(
            runs[0],
            shared,
            "2024-02",
            "2024-03",
            rental_dir=external_rentals,
            share_drive=drive,
        )
        assert with_evidence["inventory_comparison"] == comparison

        eval_id = rescored["evaluation_id"]
        eval_folder = drive / "models" / "evaluations" / runs[0].identity / eval_id
        data = json.loads((eval_folder / "run.json").read_text(encoding="utf-8"))[
            "mlflow"
        ]
        assert data["tags"]["moduta.model_run_id"] == result.name
        assert data["tags"]["moduta.operator_id"] == "ai-02"
        evaluations = evaluation_reports(runs[0], root / "empty", drive)
        label, saved = evaluations[f"evaluated:{runs[0].identity}:{eval_id}"]
        assert "팀원 B (ai-02)" in label
        assert label.endswith(f" · {eval_id[-8:]}")
        assert saved["overall"] == report["overall"]
        assert saved["target_basis"] == RECORDED_TARGET_BASIS
        assert saved["inventory_comparison"] == comparison
        imported_evaluation = import_run(eval_folder, root / "other-tracking")
        assert restored_client.get_run(imported_evaluation).info.status == "FINISHED"
        with pytest.raises(ValueError, match="앞서야"):
            evaluate_saved_model(runs[0], shared, "2024-01", "2024-01")


def test_inventory_uses_recorded_snapshot_after_feature_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, inventory = make_training_fixture(tmp_path)
    month = datasets / "features-base" / "2024-02"
    features, targets = (
        month / name for name in ("features.parquet", "targets.parquet")
    )
    original = features.read_bytes()
    altered = tmp_path / "altered.parquet"
    trimmed_targets = tmp_path / "trimmed_targets.parquet"
    # 재고 실측이 있는 행의 대여·반납 정답을 빼서 전체 피처로 평가하는지도 검증합니다.
    condition = (
        "NOT (station_no = '1' AND prediction_at_kst = TIMESTAMP '2024-02-01 07:00')"
    )
    with duckdb.connect() as db:
        db.sql(
            f"SELECT * FROM read_parquet(?) WHERE {condition}", params=[str(features)]
        ).write_parquet(str(altered))
        db.sql(
            f"SELECT * FROM read_parquet(?) WHERE {condition}", params=[str(targets)]
        ).write_parquet(str(trimmed_targets))
    trimmed_targets.replace(targets)
    expected = dataset_checksum((features, targets))

    def replace_features() -> None:
        replacement = month / "replacement.parquet"
        shutil.copyfile(altered, replacement)
        replacement.replace(features)

    def assert_snapshot(
        manifest_path: Path, report: dict, basis: str = RECORDED_TARGET_BASIS
    ) -> None:
        assert features.read_bytes() == altered.read_bytes()
        assert dataset_checksum((features, targets)) != expected
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        [validation] = [
            item for item in manifest["datasets"] if item["context"] == "validation"
        ]
        assert validation["sha256"] == expected
        assert manifest["target_basis"] == report["target_basis"] == basis
        assert report["overall"]["inventory_60"]["samples"] == 1

    models, tracking = tmp_path / "models", tmp_path / "tracking"
    result = train_model_c(
        datasets,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        inventory_dir=inventory,
        rounds=1,
        progress=lambda event: replace_features() if event.stage == "score" else None,
        tracking_dir=tracking,
    )
    assert_snapshot(result / "manifest.json", load_reports(models)[result.name])

    features.write_bytes(original)
    runs, _ = list_model_runs(models, None)
    selected = runs[0]
    model_manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    for target, path in selected.files.items():
        relocated = path.with_name(f"relocated-{path.name}")
        shutil.copyfile(path, relocated)
        model_manifest["models"][target] = relocated.name
        path.write_text("unrelated original model", encoding="utf-8")
    (result / "manifest.json").write_text(json.dumps(model_manifest), encoding="utf-8")

    # 평가 시작 직전에 새 정답과 정답 기준이 함께 게시되는 상황을 재현합니다.
    new_targets = tmp_path / "replacement_targets.parquet"
    with duckdb.connect() as db:
        db.sql(
            "SELECT * REPLACE (target_rental_0_30 + 1 AS target_rental_0_30) FROM read_parquet(?)",
            params=[str(targets)],
        ).write_parquet(str(new_targets))
    expected = dataset_checksum((features, new_targets))

    def replace_evaluation_inputs(message: str) -> None:
        if message == "저장된 모델 읽는 중":
            new_targets.replace(targets)
            (month / "manifest.json").write_text(
                json.dumps({"target_basis": CONFIRMED_TARGET_BASIS}), encoding="utf-8"
            )
        elif "검증 지표" in message:
            replace_features()

    restore = evaluation_module.restore_lightgbm
    remote_model = result / model_manifest["models"][TARGETS[0]]
    held_model = remote_model.with_suffix(".held")
    evaluation_scratch = (tmp_path / "모델 재검증").resolve()
    evaluation_scratch.mkdir()
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(evaluation_scratch))

    def restore_while_source_is_replaced(db, snapshot, threads):
        remote_model.rename(held_model)
        remote_model.write_text("temporary different model", encoding="utf-8")
        try:
            assert all(
                file.is_relative_to(evaluation_scratch)
                for file in snapshot.files.values()
            )
            return restore(db, snapshot, threads)
        finally:
            held_model.replace(remote_model)

    monkeypatch.setattr(
        evaluation_module, "restore_lightgbm", restore_while_source_is_replaced
    )
    rescored = evaluate_saved_model(
        selected,
        datasets,
        "2024-02",
        "2024-02",
        inventory_dir=inventory,
        progress=replace_evaluation_inputs,
        record_to=models,
        tracking_dir=tracking,
    )
    evaluation = models / "evaluations" / runs[0].identity / rescored["evaluation_id"]
    assert_snapshot(evaluation / "manifest.json", rescored, CONFIRMED_TARGET_BASIS)
    legacy = models / "evaluations" / result.name / "eval-legacy"
    shutil.copytree(evaluation, legacy)
    old_manifest = json.loads((legacy / "manifest.json").read_text(encoding="utf-8"))
    del old_manifest["model_identity"]
    old_manifest["run_id"] = legacy.name
    (legacy / "manifest.json").write_text(json.dumps(old_manifest), encoding="utf-8")
    reports = evaluation_reports(runs[0], models, None)
    assert len(reports) == 2
    old = reports[f"evaluated:{runs[0].identity}:{legacy.name}"][1]
    assert old["overall"]["inventory_60"]["samples"] == 1
    assert "평가 ID" in old["selection_unavailable_reason"]
    assert old["selection_score"] is None
    assert "comparison_context" not in old
    assert "pooled_flows" not in old
    current = reports[f"evaluated:{runs[0].identity}:{evaluation.name}"][1]
    assert current["selection_score"] is not None
    assert "comparison_context" in current

    # 이전 형식이어도 다른 모델의 점수를 연결하지 않는다.
    legacy_metrics = legacy / "metrics.json"
    original_metrics = legacy_metrics.read_bytes()
    mismatched = {**json.loads(original_metrics), "run_id": "run-other"}
    legacy_metrics.write_text(json.dumps(mismatched), encoding="utf-8")
    assert set(evaluation_reports(runs[0], models, None)) == {
        f"evaluated:{runs[0].identity}:{evaluation.name}"
    }
    legacy_metrics.write_bytes(original_metrics)

    drive = tmp_path / "drive"
    other_model = drive / "models" / "lightgbm" / result.name
    shutil.copytree(result, other_model)
    (other_model / model_manifest["models"][TARGETS[0]]).write_text(
        "different weights", encoding="utf-8"
    )
    catalog, _ = list_model_runs(models, drive)
    assert len(catalog) == 2 and len({item.identity for item in catalog}) == 2
    foreign = next(item for item in catalog if item.folder == other_model)
    assert not evaluation_reports(foreign, models, drive, catalog=catalog)
    assert set(evaluation_reports(runs[0], models, drive, catalog=catalog)) == {
        f"evaluated:{runs[0].identity}:{evaluation.name}"
    }


@pytest.mark.parametrize(
    "title",
    ["가" * 81, "제목\n", "첫\r줄", "제\x00목", "제\t목", "첫\u2028줄", "첫\u2029줄"],
)
def test_invalid_run_title_is_rejected_before_training(tmp_path, title):
    with pytest.raises(ValueError, match="실행 제목"):
        train_model_c(
            tmp_path / "sets",
            tmp_path / "models",
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            run_title=title,
        )
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("description", ["가" * 501, "잘못된\x00설명"])
def test_invalid_run_description_is_rejected_before_training(tmp_path, description):
    with pytest.raises(ValueError, match="실행 설명"):
        train_model_c(
            tmp_path / "sets",
            tmp_path / "models",
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            run_description=description,
        )
    assert not (tmp_path / "models").exists()


def test_legacy_titles_and_repeated_titles_keep_distinct_runs(tmp_path):
    runs = []
    for i in range(3):
        folder = tmp_path / f"run-20240102-10000{min(i, 1)}-{i:08d}"
        folder.mkdir()
        manifest = {
            "run_id": folder.name,
            "algorithm": "lightgbm",
            "profile": "features-base",
            "feature_columns": ["station_no"],
            "models": {target: f"{target}.txt" for target in TARGETS},
        }
        if i == 0:
            manifest["created_at_kst"] = "2024-01-01T16:30:00+00:00"
        for filename in manifest["models"].values():
            (folder / filename).write_text("model")
        path = folder / "manifest.json"
        path.write_text(json.dumps(manifest))
        run = read_model_run(folder, "로컬")
        assert run.title == "2024-01-02"
        assert run.description == ""
        assert json.loads(path.read_text()) == manifest
        runs.append(run)
    names = model_labels(runs)
    assert len(set(names.values())) == 3
    assert names[runs[0].identity].endswith("01:30:00")
    titled = [
        replace(run, manifest={**run.manifest, "run_title": "서울"}) for run in runs
    ]
    assert names.keys() == model_labels(titled).keys()
    assert len(set(model_labels(titled).values())) == 3

    # 세 번째 제목이 같은 초에 만든 두 모델 중 하나의 최종 표시 이름과 겹친다.
    other, first, second = titled
    copied = f"서울 · 2024-01-02 10:00:01 · {first.identity[-8:]}"
    other = replace(other, manifest={**other.manifest, "run_title": copied})
    labels = model_labels([first, second, other])
    assert labels[other.identity] == other.label
    assert len(set(labels.values())) == 3
    assert labels == model_labels([other, second, first])


def test_same_second_evaluation_labels_keep_id_suffix():
    args = ("LightGBM · 서울", "재검증", "2024-03", "2024-03", Operator("ai-01"))
    first = evaluation_label(*args, "eval-20240102-100001-1234abcd")
    second = evaluation_label(*args, "eval-20240102-100001-abcd1234")
    assert first.endswith("2024-01-02 10:00:01 · 1234abcd")
    assert second.endswith("2024-01-02 10:00:01 · abcd1234")
    assert evaluation_label(*args, "eval-legacy").endswith(" · eval-legacy")


def test_separates_external_executions_and_keeps_reports_from_copies(
    tmp_path: Path,
) -> None:
    models, drive = tmp_path / "models", tmp_path / "drive"
    original = models / "run-external"
    original.mkdir(parents=True)
    manifest = {
        "algorithm": "xgboost",
        "profile": "features-base",
        "feature_columns": ["station_no"],
        "training_months": ["2024-01"],
        "validation_months": ["2024-02"],
        "operator_id": "ai-01",
        "models": {target: f"{target}.ubj" for target in TARGETS},
    }
    for target, filename in manifest["models"].items():
        (original / filename).write_text(target, encoding="utf-8")

    def save_manifest(folder: Path, **changes: object) -> None:
        (folder / "manifest.json").write_text(
            json.dumps(manifest | changes), encoding="utf-8"
        )

    def save_metrics(folder: Path, mae: int) -> None:
        (folder / "metrics.json").write_text(
            json.dumps(
                {"overall": {"rental_0_30": {"mae": mae, "samples": 4}}, "monthly": {}}
            ),
            encoding="utf-8",
        )

    save_manifest(original)
    save_metrics(original, 1)
    shared = drive / "models" / "xgboost" / original.name / "artifacts"
    shutil.copytree(original, shared)
    (shared / "metrics.json").unlink()

    [run], skipped, _, reports = scan_validation_sources(
        models, tmp_path / "sets", drive
    )
    assert not skipped and run.source == "공유 Drive"
    assert reports[saved_key(run)][1]["overall"]["rental_0_30"]["mae"] == 1

    save_manifest(original, operator_id="ai-replacement")
    save_metrics(original, 99)
    assert saved_report(run) is None
    save_manifest(original)
    save_metrics(original, 1)
    weights = original / manifest["models"][TARGETS[0]]
    weights.write_text("replacement weights", encoding="utf-8")
    assert saved_report(run) is None
    weights.write_text(TARGETS[0], encoding="utf-8")
    assert saved_report(run)["overall"]["rental_0_30"]["mae"] == 1

    previous = models / "evaluations" / run.previous_identity / "eval-old"
    previous.mkdir(parents=True)
    save_metrics(previous, 5)
    previous_metadata = {
        "run_id": previous.name,
        "model_identity": run.previous_identity,
    }
    save_manifest(previous, **previous_metadata)
    assert not evaluation_reports(run, models, drive)
    save_manifest(previous, **previous_metadata, model_run_id="run-other-execution")
    assert not evaluation_reports(run, models, drive)
    save_manifest(previous, **previous_metadata, model_run_id=run.version)
    assert set(evaluation_reports(run, models, drive)) == {
        f"evaluated:{run.identity}:{previous.name}"
    }

    other_operator = drive / "models" / "xgboost" / "run-other-operator"
    shutil.copytree(original, other_operator)
    save_manifest(other_operator, operator_id="ai-02")
    save_metrics(other_operator, 2)
    other_month = models / "run-other-month"
    shutil.copytree(original, other_month)
    save_manifest(other_month, validation_months=["2024-03"])
    save_metrics(other_month, 3)

    # 읽을 수 있는 Drive 지표가 돌아오면 같은 실행의 로컬 사본보다 먼저 표시합니다.
    save_metrics(shared, 4)
    runs, skipped, _, reports = scan_validation_sources(
        models, tmp_path / "sets", drive
    )
    assert not skipped and len(runs) == len(reports) == 3
    assert {
        (item.operator.id, item.validation_months): reports[saved_key(item)][1][
            "overall"
        ]["rental_0_30"]["mae"]
        for item in runs
    } == {
        ("ai-01", ("2024-02",)): 4,
        ("ai-02", ("2024-02",)): 2,
        ("ai-01", ("2024-03",)): 3,
    }


@pytest.mark.parametrize(
    "failure", ["initialize", "log_param", "log_inputs", "settings_batch"]
)
def test_tracking_failure_allows_local_training_only_when_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    tracking, drive = tmp_path / "tracking", tmp_path / "drive"
    drive.mkdir()
    if failure == "initialize":
        tracking.touch()
    elif failure == "settings_batch":
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "true")
        original = SqlAlchemyStore.log_batch

        def fail_settings(self, run_id, metrics, params, tags):
            if any(param.key == "rounds" for param in params):
                raise OSError("MLflow 학습 설정 저장 실패")
            return original(self, run_id, metrics, params, tags)

        monkeypatch.setattr(SqlAlchemyStore, "log_batch", fail_settings)
    else:

        def unavailable(*args, **kwargs) -> None:
            raise OSError("MLflow 저장소 연결 실패")

        monkeypatch.setattr(MlflowClient, failure, unavailable)

    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    events = []
    result = train_model_c(
        datasets,
        tmp_path / "models",
        selection,
        rounds=1,
        tracking_dir=tracking,
        share_drive=drive,
        progress=events.append,
    )
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mlflow_run_id"] is None
    assert len(manifest["datasets"]) == 2
    assert all((result / file).is_file() for file in manifest["models"].values())
    assert (result / "metrics.json").is_file()
    assert not (result / "run.json").exists()
    assert not (drive / "models").exists()
    assert events[-1].stage == "done" and "MLflow 기록" in events[-1].message

    with pytest.raises(OSError):
        train_model_c(
            datasets,
            tmp_path / "required",
            selection,
            rounds=1,
            tracking_dir=tracking,
            share_drive=drive,
            require_tracking=True,
        )
    assert not list((tmp_path / "required").glob("run-*"))
    if failure == "settings_batch":
        client = tracking_client(tracking)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 2 and all(run.info.status == "FAILED" for run in runs)


def test_training_rejects_non_ascii_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="학습 실행 ID"):
        train_model_c(
            tmp_path / "datasets",
            tmp_path / "models",
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            run_id="run-２０２４０１０１-000000-00000001",
        )


@pytest.mark.parametrize(
    ("algorithm", "integer_dtype"),
    [
        ("catboost", None),
        ("xgboost", "int64"),
        ("xgboost", "uint8"),
        ("xgboost", "mixed"),
    ],
)
def test_reloads_native_categorical_models(
    algorithm: str, integer_dtype: str | None
) -> None:
    with TemporaryDirectory(prefix="moduta-") as temp:
        root = Path(temp)
        datasets, inventory = make_training_fixture(root)
        folder = root / "drive" / "models" / algorithm / f"run-{algorithm}"
        folder.mkdir(parents=True)
        categories = {"station_no": ["1", "2"], "weekday": list(range(1, 8))}
        frame = pd.DataFrame(
            {
                "station_no": ["1", "2"] * 20,
                "weekday": [1, 4, 2, 5] * 10,
                "slot_10min": list(range(40)),
            }
        )
        target = np.asarray([1, 3, 2, 4] * 10)
        if algorithm == "catboost":
            from catboost import CatBoostRegressor

            frame["weekday"] = frame["weekday"].astype("string")
            model = CatBoostRegressor(
                iterations=2,
                verbose=False,
                thread_count=1,
                allow_writing_files=False,
                cat_features=list(categories),
            )
            suffix = ".cbm"
        else:
            from xgboost import XGBRegressor

            for key, values in categories.items():
                typed = (
                    pd.Index(
                        values,
                        dtype="int64" if integer_dtype == "mixed" else integer_dtype,
                    )
                    if key == "weekday"
                    else values
                )
                frame[key] = pd.Categorical(frame[key], categories=typed)
            model = XGBRegressor(
                n_estimators=2, n_jobs=1, tree_method="hist", enable_categorical=True
            )
            suffix = ".ubj"
        model.fit(frame, target)
        files = {key: f"{key}{suffix}" for key in TARGETS}
        fitted = {key: (model, frame) for key in TARGETS}
        if integer_dtype == "mixed":
            unsigned = frame.copy()
            unsigned["weekday"] = pd.Categorical(
                frame["weekday"],
                categories=pd.Index(categories["weekday"], dtype="uint8"),
            )
            alternative = XGBRegressor(
                n_estimators=2, n_jobs=1, tree_method="hist", enable_categorical=True
            )
            alternative.fit(unsigned, target + 5)
            fitted.update({key: (alternative, unsigned) for key in TARGETS[1::2]})
        for key, filename in files.items():
            fitted[key][0].save_model(str(folder / filename))
        manifest = {
            "algorithm": algorithm,
            "profile": "features-base",
            "feature_columns": list(frame),
            "categorical": list(categories),
            "category_values": categories,
            "category_missing_token": "__MISSING__",
            "training_months": ["2024-01"],
            "models": files,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        models, skipped = list_model_runs(root / "empty", root / "drive")
        assert not skipped and models[0].algorithm == algorithm
        assert models[0].operator.label == "미기록"
        if algorithm == "xgboost":
            batch = pa.RecordBatch.from_pandas(
                frame.assign(
                    station_no=frame["station_no"].astype("string"),
                    weekday=frame["weekday"].astype("int64"),
                )
            )
            predictions = restore_xgboost(models[0], threads=1).predict(batch)
            assert set(predictions) == set(TARGETS)
            for key, (original_model, training_frame) in fitted.items():
                np.testing.assert_allclose(
                    predictions[key], original_model.predict(training_frame)
                )
        scores = evaluate_saved_model(
            models[0], datasets, "2024-02", "2024-02", inventory_dir=inventory
        )
        assert scores["overall"]["rental_0_30"]["samples"] == 301
        assert scores["overall"]["inventory_60"]["samples"] == 1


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


def test_mlflow_marks_failed_runs_without_a_model_version(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    with TemporaryDirectory(prefix="moduta-") as temp:
        tracking = Path(temp)
        with (
            pytest.raises(ValueError, match="invalid input"),
            tracked_run(
                tracking,
                "run-failure",
                datetime.now(UTC),
                Operator("ai-01"),
                {"algorithm": "lightgbm"},
            ) as run,
        ):
            raise ValueError("invalid input")
        saved = tracking_client(tracking).get_run(run.id)
        assert saved.info.status == "FAILED"
        assert saved.data.tags["moduta.run_id"] == "run-failure"
        assert not tracking_client(tracking).list_artifacts(run.id)


def test_training_failure_history_includes_validation_and_fit_errors(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")

    def fail_fit(*args, **kwargs):
        raise lgb.basic.LightGBMError(
            str(
                OSError(
                    5,
                    "테스트 학습 오류",
                    r"C:\Users\Example User\datasets\features.parquet",
                )
            )
        )

    with TemporaryDirectory(prefix="moduta-") as temp:
        root = Path(temp)
        tracking = root / "mlflow"
        models = root / "models"
        assert list_training_failures(tracking) == []
        assert not tracking.exists()
        datasets, _ = make_training_fixture(root)

        with pytest.raises(ValueError, match="학습셋이 없는 월"):
            train_model_c(
                datasets,
                models,
                Selection("features-base", ("2024-01",), "2024-04", "2024-04"),
                tracking_dir=tracking,
                run_id="run-20240101-000000-00000001",
            )
        monkeypatch.setattr("ai_backend.training.train_model_c.run_worker", fail_fit)
        with pytest.raises(lgb.basic.LightGBMError, match="테스트 학습 오류"):
            train_model_c(
                datasets,
                models,
                Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
                tracking_dir=tracking,
                run_id="run-20240101-000000-00000002",
                run_title="실패 기록 테스트",
            )

        fit, validation = list_training_failures(tracking)
        assert fit.run_id == "run-20240101-000000-00000002"
        assert fit.title == "실패 기록 테스트"
        assert fit.stage == "fit"
        assert "테스트 학습 오류" in fit.summary
        assert "<사용자 홈>" in fit.summary and "features.parquet" in fit.summary
        assert "Example User" not in fit.summary
        assert validation.run_id == "run-20240101-000000-00000001"
        assert validation.stage == "data"
        assert "2024-04" in validation.summary
        assert list(models.glob("run-*")) == []

        client = tracking_client(tracking)
        for failure in (fit, validation):
            saved = client.get_run(failure.mlflow_run_id)
            assert saved.info.status == "FAILED"
            assert saved.data.tags["moduta.run_id"] == failure.run_id
            assert saved.data.tags["moduta.failure_summary"] == failure.summary
            assert failure.failed_at is not None
            assert round(failure.failed_at.timestamp() * 1000) == saved.info.end_time


def test_local_profile_and_manual_model_publication(tmp_path: Path, monkeypatch):
    from ai_backend.features import local_data
    from ai_backend.training.run_history import publish_run

    monkeypatch.setattr(local_data, "DATA", tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    profile = "features-month-elevation-weather"
    with pytest.raises(ValueError, match="로컬"):
        local_data.check_training_paths(drive / "models", drive=drive)
    (tmp_path / "run.json").write_text(
        json.dumps({"mlflow": {"params": {"profile": profile}}}), encoding="utf8"
    )
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_run(tmp_path, drive)
    assert not list(drive.iterdir())


def test_elevation_training_and_evaluation_stay_local(tmp_path, monkeypatch):
    from ai_backend.features import local_data

    monkeypatch.setattr(local_data, "DATA", tmp_path.resolve())
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.delenv("MODUTA_SCRATCH_DIR", raising=False)
    datasets, inventory = make_training_fixture(tmp_path)
    profile = "features-elevation"
    (datasets / "features-base").rename(datasets / profile)
    for path in (datasets / profile).glob("*/features.parquet"):
        table = pq.read_table(path)
        pq.write_table(
            table.append_column("elevation_m", pa.array([1.5] * len(table))), path
        )
    drive = tmp_path / "drive"
    drive.mkdir()
    models = tmp_path / "models"
    tracking = tmp_path / "mlflow"
    folder = train_model_c(
        datasets,
        models,
        Selection(profile, ("2024-01",), "2024-02", "2024-02"),
        settings={"rounds": 2, "num_threads": 1},
        inventory_dir=inventory,
        tracking_dir=tracking,
        share_drive=drive,
        require_tracking=True,
    )
    (run,), _ = list_model_runs(models, None)
    assert "elevation_m" in run.manifest["feature_columns"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_run(folder, drive)
    report = evaluate_saved_model(
        run,
        datasets,
        "2024-03",
        "2024-03",
        inventory_dir=inventory,
        record_to=models,
        tracking_dir=tracking,
        share_drive=drive,
    )
    assert report["record_warning"] is None
    assert not list(drive.iterdir())
