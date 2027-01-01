import asyncio
import errno
import gzip
import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import UUID

import duckdb
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from prefect.client.orchestration import get_client
from prefect.testing.utilities import prefect_test_harness

from ai_backend.features.custom_features import CustomFeature, register_custom_feature
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
    WEATHER_FILES,
)
from ai_backend.flows import training_pipeline, workflow_state
from ai_backend.flows.workflow_state import (
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
)
from ai_backend.preprocessing.migrate_regions import MANIFEST, migrate
from ai_backend.training.evaluate_model_c import (
    restore_catboost,
    restore_random_forest,
    restore_xgboost,
)
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.run_history import Operator, publish_run, read_run_export
from ai_backend.training.study_sharing import read_shared_study
from ai_backend.training.tuning_storage import load_local_study
from ai_backend.ui import workflow_workspace as workflow_ui


@pytest.mark.parametrize("legacy", [True, False])
def test_resume_unranked_study_keeps_original_experiment_condition(tmp_path, monkeypatch, legacy):
    import optuna

    from ai_backend.training.tuning_storage import _configure

    (tmp_path / "drive").mkdir()
    request = WorkflowRequest(
        str(tmp_path / "drive"), str(tmp_path / "sets"), str(tmp_path / "models"),
        str(tmp_path / "tracking"), ("2024-05",), "2024-06", "2024-06", (), True,
        tuning_trials=2, tuning_space={"ranges": {"rounds": [2, 3]}},
    )
    job = create_workflow(tmp_path / "jobs", request)
    if legacy:
        record = job.read()
        del record["experiment"]
        job.path.write_text(json.dumps(record), encoding="utf-8")
    study = optuna.create_study()
    # Keep code identity fixed so only the experiment link varies on resume.
    initial = {"n_trials": 2, "code_version": {"commit": "1" * 40, "dirty": False}}
    _configure(study, initial, resume=False)
    study.tell(study.ask(), 1.0)
    monkeypatch.setattr(training_pipeline.TuningContext, "local", lambda *args: study)
    monkeypatch.setattr(training_pipeline, "run_stage", lambda job, key, action: action())

    def resume(*args, **kwargs):
        assert kwargs["resume"]
        metadata = initial.copy()
        if kwargs["workflow_experiment"] is not None:
            metadata["workflow_experiment"] = kwargs["workflow_experiment"]
        _configure(study, metadata, resume=True)
        raise RuntimeError("resumed")

    monkeypatch.setattr("ai_backend.flows.tuning_pipeline.run_tuning_flow", resume)
    if legacy:
        with pytest.raises(RuntimeError, match="resumed"):
            training_pipeline.tune_workflow_settings(job, request, {})
    else:
        with pytest.raises(ValueError, match="workflow_experiment"):
            training_pipeline.tune_workflow_settings(job, request, {})
    assert "workflow_experiment" not in study.user_attrs
    assert study.best_value == 1.0


def write_workflow_inputs(drive: Path) -> None:
    stations = drive / STATION_SNAPSHOTS
    stations.parent.mkdir(parents=True)
    stations.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-04,2024-04-30,1,60,127\n",
        encoding="utf-8",
    )
    raw = drive / "raw/bike/seoul/rental_history/2024"
    raw.mkdir(parents=True)
    header = "대여일시,대여대여소번호,반납일시,반납대여소번호\n"
    for month in (4, 5):
        base = datetime(2024, month, 6, 7)
        times = [base + timedelta(minutes=10 * i) for i in range(12)]
        if month == 5:
            times.extend(datetime(2024, 5, 30, 7, 10 * i) for i in range(6))
        (raw / f"trips_24{month:02d}.csv").write_text(
            header + "".join(f"{slot},1,{slot},1\n" for slot in times),
            encoding="utf-8",
        )
    counts = drive / RENTAL_COUNTS
    counts.mkdir(parents=True)
    duckdb.sql(
        """
        SELECT '1' AS station_no, bucket_start_kst, 2 AS rental_count, 1 AS return_count
        FROM range(TIMESTAMP '2024-06-06 07:00', TIMESTAMP '2024-06-06 09:00',
                   INTERVAL '10 minutes') AS bins(bucket_start_kst)
        """
    ).write_parquet(str(counts / "2024-06.parquet"))
    inventory = drive / INVENTORY_COUNTS
    inventory.mkdir()
    duckdb.sql(
        """
        SELECT '1' AS station_no, ts::TIMESTAMP AS observed_at_kst, stock_count
        FROM (VALUES ('2024-06-06 07:00', 10), ('2024-06-06 08:00', 8)) stock(ts, stock_count)
        """
    ).write_parquet(str(inventory / "2024-06.parquet"))
    operations, coverage = (drive / path for path in TARGET_EVIDENCE_FILES)
    operations.parent.mkdir(parents=True)
    with duckdb.connect() as db:
        evidence = db.sql(
            """
            SELECT '1' AS station_no, t::TIMESTAMP AS start_kst,
                   t::TIMESTAMP + INTERVAL '2 hours' AS end_kst
            FROM unnest(['2024-05-06 07:00', '2024-05-30 07:00', '2024-06-06 07:00']) slots(t)
            """
        )
        evidence.write_parquet(str(operations))
        evidence.project("start_kst, end_kst").write_parquet(str(coverage))


@pytest.mark.parametrize(
    "algorithm, early", [("lightgbm", False), ("random_forest", False), ("lightgbm", True)]
)
def test_monthly_workflow_uses_the_winning_trial_for_the_final_bundle(
    tmp_path, monkeypatch, algorithm, early
):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "true")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    request = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        algorithm=algorithm,
        selection_metric="rmse",
        tuning_trials=2,
        tuning_options={"early_stopping": {}} if early else None,
        tuning_space={
            "ranges": {"rounds": [2, 3]},
            "fixed_settings": {"num_threads": 1},
        },
    )
    job = create_workflow(tmp_path / "workflows", request)
    # An interrupted Study publication must keep its original Trial and avoid extra fits.
    publish = training_pipeline.publish_study

    def offline(*args):
        raise OSError("Study 공유 연결 끊김")

    with prefect_test_harness():
        with monkeypatch.context() as m:
            m.setattr(training_pipeline, "publish_study", offline)
            with pytest.raises(RuntimeError, match="공유 연결 끊김"):
                training_pipeline.execute_workflow(job)
        checkpoint = job.read()["steps"]["tune"]
        assert checkpoint["tuning_origin"]["trial_number"] == checkpoint["best_trial"]
        assert not (tmp_path / "models" / job.model_id).exists()
        assert training_pipeline.publish_study is publish
        monkeypatch.setattr(
            "ai_backend.flows.tuning_pipeline.run_tuning_flow",
            lambda *a, **kw: pytest.fail(
                "게시 재시도 시 완료한 탐색을 다시 실행했습니다."
            ),
        )
        output = training_pipeline.execute_workflow(job)
    step = job.read()["steps"]["tune"]
    assert step["status"] == "reused"

    study = load_local_study(job.path.parent / "studies", step["study_id"])
    assert len(study.trials) == 2
    assert step["best_trial"] == study.best_trial.number
    assert step["score"] == study.best_value
    manifest = read_model_run(Path(output), "workflow").manifest
    assert manifest["algorithm"] == algorithm == study.user_attrs["algorithm"]
    assert Path(output).parent == drive / "models" / algorithm
    if algorithm == "random_forest":
        assert (
            manifest["random_forest_version"] == study.user_attrs["algorithm_version"]
        )
        assert all(name.endswith(".skops") for name in manifest["models"].values())
    assert (
        manifest["training_settings"]
        == step["training_settings"]
        == study.best_trial.user_attrs["training_settings"]
    )
    assert manifest["selection_metric"] == "rmse"
    assert manifest["datasets"] == study.user_attrs["datasets"]
    origin = manifest["tuning_origin"]
    assert manifest["tuning_validation_months"] == origin["validation_months"]
    shared_study = read_shared_study(
        drive, origin["study_uuid"], origin["share_digest"]
    )
    local_study = json.loads(
        (Path(request.models) / job.model_id / "source_study.json").read_bytes()
    )
    assert {**local_study, "share_digest": origin["share_digest"]} == shared_study
    assert origin == checkpoint["tuning_origin"] == step["tuning_origin"]
    assert origin["study_id"] == shared_study["study_id"] == study.study_name
    assert origin["trial_number"] == shared_study["ranking"][0]["trial"]
    assert origin["score"] == step["score"]
    tags = read_run_export(Path(output))["tags"]
    assert tags["moduta.study_id"] == study.study_name
    assert tags["moduta.study_uuid"] == origin["study_uuid"]
    assert tags["moduta.trial_number"] == str(origin["trial_number"])
    assert tags["moduta.study_snapshot_sha256"] == origin["share_digest"]
    # A later retry can recover the source from Drive even without this PC's SQLite DB.
    monkeypatch.setattr(
        "ai_backend.training.tuning_storage.load_local_study",
        lambda *a, **kw: pytest.fail("공유된 원본 대신 로컬 DB를 다시 열었습니다."),
    )
    if early:
        assert checkpoint["best_rounds_by_target"] == manifest["best_rounds_by_target"]
        assert origin["monitor_metadata"]["selection_metric"] == "rmse"
        request = job.experiment().request
    restored = training_pipeline.tune_workflow_settings(job, request, step["datasets"])
    assert restored.settings == manifest["training_settings"]
    assert job.read()["steps"]["tune"]["status"] == "reused"
    changed = {**step["datasets"], "2024-06": "changed"}
    with pytest.raises(ValueError, match="데이터 버전"):
        training_pipeline.tune_workflow_settings(job, request, changed)


def test_prefect_resumes_validation_using_checked_artifacts(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    published = []

    def fail_until_resume(folder: Path, drive: Path) -> Path:
        published.append(folder)
        if len(published) == 1:
            raise OSError(errno.EIO, "temporary offline Drive")
        if len(published) == 2:
            raise FileExistsError(errno.EEXIST, "publish blocked")
        return publish_run(folder, drive)

    monkeypatch.setattr(training_pipeline, "publish_run", fail_until_resume)
    with TemporaryDirectory(prefix="moduta-flow-") as temp:
        root = Path(temp)
        drive = root / "drive"
        write_workflow_inputs(drive)
        relative = "raw/bike/nationwide/daily_usage/seoul/2024/05/common.csv"
        source = drive / relative
        source.parent.mkdir(parents=True)
        source.write_text(
            "available_at_kst,value\n2024-05-01 00:00,2\n2024-06-01 00:00,3\n",
            encoding="utf-8",
        )
        manifest = drive / MANIFEST
        manifest.parent.mkdir()
        manifest.write_text(f"path\n{relative}\n", encoding="utf-8")
        custom = register_custom_feature(
            drive,
            CustomFeature(
                "공통 지표",
                (relative,),
                "common",
                (),
                "available_at_kst",
                ("value",),
                44_640,
            ),
        )
        request = WorkflowRequest(
            str(drive),
            str(root / "sets"),
            str((root / "모델 출력").resolve()),
            str(root / "tracking"),
            ("2024-05",),
            "2024-06",
            "2024-06",
            (custom,),
            True,
            4,
            "tester",
            "워크플로우 테스트",
            settings={"learning_rate": 0.03, "seed": 17},
            selection_metric="rmse",
        )
        job = create_workflow(root / "jobs", request)
        with prefect_test_harness():
            with pytest.raises(RuntimeError, match="publish blocked"):
                training_pipeline.execute_workflow(job)
            failed = job.read()
            assert failed["status"] == "failed"
            assert failed["steps"]["prepare:2024-05"]["status"] == "completed"
            for month in ("2024-05", "2024-06"):
                assert failed["steps"][f"share:{month}"]["status"] == "completed"
                shared_month = drive / "training_sets" / request.profile / month
                assert {path.name for path in shared_month.iterdir()} == {
                    "features.parquet",
                    "targets.parquet",
                    "manifest.json",
                    "quality.json",
                }
            assert failed["steps"]["train"]["status"] == "completed"
            assert failed["steps"]["validate"]["task_attempt"] == 2
            assert not (job.path.parent / "validation/2024-06.json").exists()
            assert (Path(request.models) / job.model_id / "metrics.json").is_file()
            assert (drive / RENTAL_COUNTS / "2024-05.parquet").is_file()
            assert migrate(drive, "seoul", apply=True) == (1, 1)
            assert not source.exists()
            assert (
                drive / "regions/seoul/raw/bike/daily_usage/2024/05/common.csv"
            ).is_file()
            original = published[0]
            model = original / "rental_0_30.txt"
            original_model = model.stat().st_mtime_ns
            targets = (
                Path(request.datasets) / request.profile / "2024-06" / "targets.parquet"
            )
            recorded = json.loads(
                targets.with_name("manifest.json").read_text(encoding="utf-8")
            )
            assert set(TARGET_EVIDENCE_FILES) <= set(recorded["source_files"])
            training_pipeline.matching_sources(request, "2024-06", recorded)
            coverage = drive / TARGET_EVIDENCE_FILES[1]
            original_coverage = coverage.read_bytes()
            try:
                pq.write_table(pq.read_table(coverage).slice(0, 1), coverage)
                with pytest.raises(ValueError, match="기존 학습셋의 입력 버전"):
                    training_pipeline.matching_sources(request, "2024-06", recorded)
            finally:
                coverage.write_bytes(original_coverage)
            contents = targets.read_bytes()
            table = pq.read_table(targets)
            column = "target_rental_0_30"
            changed = table.set_column(
                table.schema.get_field_index(column),
                table.schema.field(column),
                pc.add(table[column], 1),
            )
            assert not changed[column].equals(table[column])
            try:
                pq.write_table(changed, targets)
                assert pq.read_schema(targets) == table.schema
                assert pq.read_metadata(targets).num_rows == table.num_rows
                with pytest.raises(
                    RuntimeError,
                    match="학습셋 체크섬 또는 행 수가 품질 기록과 다릅니다",
                ):
                    training_pipeline.execute_workflow(job)
            finally:
                targets.write_bytes(contents)
            assert job.read()["steps"]["quality:2024-06"]["status"] == "failed"
            assert len(published) == 2
            unreadable = {
                targets.with_name(name) for name in ("manifest.json", "quality.json")
            }
            read_text = Path.read_text

            def temporary_io_error(path: Path, *args, **kwargs) -> str:
                if path in unreadable:
                    unreadable.remove(path)
                    raise OSError(errno.EIO, "temporary offline Drive", str(path))
                return read_text(path, *args, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(Path, "read_text", temporary_io_error)
                output = Path(training_pipeline.execute_workflow(job))
            assert not unreadable
            completed = job.read()
            assert completed["status"] == "completed"
            assert completed["attempt"] == 3
            assert completed["steps"]["dataset:2024-05"]["status"] == "reused"
            assert completed["steps"]["dataset:2024-06"]["task_attempt"] == 2
            assert completed["steps"]["quality:2024-06"]["task_attempt"] == 2
            assert completed["steps"]["train"]["status"] == "reused"
            assert model.stat().st_mtime_ns == original_model
            assert list(Path(request.models).glob("run-*")) == [original]
            assert output.name == job.model_id
            shared_run = read_model_run(output, "테스트")
            assert len(shared_run.files) == 4
            settings = completed["request"]["settings"]
            assert settings == shared_run.manifest["training_settings"]
            assert settings["learning_rate"] == 0.03
            assert settings["seed"] == 17
            assert settings["rounds"] == 4
            report = saved_report(shared_run)
            assert report["monthly"].keys() == {"2024-06"}
            assert report["inventory_comparison"]["overall"]["samples"] == 1
            assert training_pipeline.execute_workflow(job) == str(output)
            assert len(published) == 3
            with get_client(sync_client=True) as client:
                states = [
                    client.read_flow_run(UUID(run_id)).state
                    for run_id in completed["prefect_runs"]
                ]
            assert len(states) == 3
            assert (
                states[0].is_failed()
                and states[1].is_failed()
                and states[2].is_completed()
            )


@pytest.mark.parametrize(
    ("algorithm", "thread_key", "restore"),
    [
        ("xgboost", "nthread", restore_xgboost),
        ("catboost", "thread_count", restore_catboost),
        ("random_forest", "n_jobs", restore_random_forest),
    ],
    ids=["xgboost", "catboost", "random_forest"],
)
def test_workflow_reuses_valid_bundle_and_publishes_to_drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    thread_key: str,
    restore,
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            drive=str(drive),
            datasets=str(tmp_path / "sets"),
            models=str(tmp_path / "모델"),
            tracking=str(tmp_path / "tracking"),
            training=("2024-05",),
            start="2024-06",
            end="2024-06",
            features=(),
            prepare_missing=True,
            rounds=2,
            algorithm=algorithm,
            settings={thread_key: 1},
        ),
        title="월별 비교",
        description="검증 기간 고정",
    )
    request = WorkflowRequest(**job.read()["request"])
    datasets = {}
    for month in ("2024-05", "2024-06"):
        training_pipeline.prepare_month.fn(job, request, month)
        training_pipeline.generate_month.fn(job, request, month)
        datasets[month] = training_pipeline.verify_month.fn(job, request, month)
    if algorithm in ("random_forest", "catboost"):
        from contextlib import contextmanager

        from ai_backend.local_job import WorkflowStopped
        from ai_backend.training.model_artifacts import ModelArtifacts

        stage = ModelArtifacts.stage

        @contextmanager
        def interrupt(self, target):
            with stage(self, target) as pending:
                yield pending
            raise WorkflowStopped()

        with monkeypatch.context() as patch:
            patch.setattr(ModelArtifacts, "stage", interrupt)
            with pytest.raises(WorkflowStopped):
                training_pipeline.train_workflow_model.fn(job, request, datasets)
        (previous,) = (Path(request.models) / ".partial").glob("*/progress.json")
        saved = json.loads(previous.read_bytes())["completed"]["rental_0_30"]
        if algorithm == "catboost":
            # Force the CatBoost-specific fallback for the first target.
            (previous.parent / "bundle" / saved["filename"]).write_bytes(b"broken")
    training_pipeline.train_workflow_model.fn(job, request, datasets)
    if algorithm in ("random_forest", "catboost"):
        final = json.loads(
            (Path(request.models) / job.model_id / "manifest.json").read_bytes()
        )
        assert final["resumed_targets"] == ["rental_0_30"]
        if algorithm == "random_forest":
            assert final["model_sha256"]["rental_0_30"] == saved["sha256"]
        assert not previous.parent.exists()
    with pytest.raises(ValueError, match="알고리즘"):
        training_pipeline.checked_model(
            job, replace(request, algorithm="lightgbm"), datasets
        )

    local = read_model_run(Path(request.models) / job.model_id, "로컬")
    manifest_file = local.files["rental_0_30"].with_name("manifest.json")
    original = manifest_file.read_bytes()
    published_dir = drive / "models" / algorithm / job.model_id
    for changed in (
        {"categorical": []},
        {"feature_columns": list(reversed(local.columns))},
    ):
        manifest_file.write_text(
            json.dumps({**local.manifest, **changed}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="범주|피처"):
            training_pipeline.validate_and_publish.fn(job, request, datasets)
        assert not published_dir.exists()
    manifest_file.write_bytes(original)
    training_pipeline.train_workflow_model.fn(job, request, datasets)
    assert job.read()["steps"]["train"]["status"] == "reused"
    assert (
        Path(training_pipeline.validate_and_publish.fn(job, request, datasets))
        == published_dir
    )
    shared = read_model_run(published_dir, "공유 Drive")
    assert shared.manifest["run_title"] == "월별 비교"
    assert shared.manifest["run_description"] == "검증 기간 고정"
    assert shared.algorithm == algorithm
    assert shared.manifest["training_settings"] == request.settings
    feature_file = (
        Path(request.datasets) / request.profile / request.start / "features.parquet"
    )
    with duckdb.connect() as db:
        if algorithm == "random_forest":
            with duckdb.connect() as local_db:
                local_scoring = restore(local_db, local, 1)
            shared_scoring = restore(db, shared, 1)
        else:
            local_scoring, shared_scoring = restore(local, 1), restore(shared, 1)
        assert local_scoring.fields == shared_scoring.fields
        batch = (
            db.sql(
                f"SELECT {shared_scoring.fields} FROM read_parquet(?) x {shared_scoring.joins} LIMIT 16",
                params=[str(feature_file)],
            )
            .to_arrow_reader()
            .read_next_batch()
        )
    before = local_scoring.predict(batch)
    after = shared_scoring.predict(batch)
    assert before.keys() == after.keys() == shared.files.keys()
    for target in shared.files:
        np.testing.assert_array_equal(before[target], after[target])


def _convert_to_v1_bundle(folder):
    # 실제 모델 네 개와 지표를 유지하면서 이전 버전의 저장 형식을 재현한다.
    for name in ("manifest.json", "metrics.json", "run.json"):
        path = folder / name
        raw = json.loads(path.read_text(encoding="utf-8"))
        if name == "run.json":
            params = raw["mlflow"]["params"]
            params.pop("max_minutes")
            params.pop("model_count")
        else:
            raw.pop("max_minutes")
            if name == "manifest.json":
                raw["scoring_version"] = "model-c-flow-v1"
            else:
                raw["comparison_context"]["scoring_version"] = "model-c-flow-v1"
        path.write_text(json.dumps(raw), encoding="utf-8")


@pytest.fixture
def prepared_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(drive),
            str(tmp_path / "sets"),
            str(tmp_path / "models"),
            str(tmp_path / "tracking"),
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
            rounds=2,
            settings={"num_threads": 1},
        ),
    )
    request = WorkflowRequest(**job.read()["request"])
    datasets = {}
    for month in ("2024-05", "2024-06"):
        training_pipeline.prepare_month.fn(job, request, month)
        training_pipeline.generate_month.fn(job, request, month)
        datasets[month] = training_pipeline.verify_month.fn(job, request, month)
    return job, request, datasets


def test_daejeon_workflow_passes_demand_drive_without_publishing_during_fit(
    tmp_path, monkeypatch
):
    (tmp_path / "drive").mkdir()
    request = WorkflowRequest(
        str(tmp_path / "drive"), str(tmp_path / "sets"), str(tmp_path / "models"),
        str(tmp_path / "tracking"), ("2025-06",), "2025-07", "2025-07", (), False,
        region="daejeon",
    )
    job = create_workflow(tmp_path / "jobs", request)
    calls = []

    def train(*args, **kwargs):
        calls.append(kwargs)
        return Path(request.models) / job.model_id

    monkeypatch.setattr(training_pipeline, "train_model_c", train)
    training_pipeline.train_workflow_model.fn(job, request, {})
    assert len(calls) == 1
    assert calls[0]["demand_drive"] == Path(request.drive)
    assert calls[0].get("share_drive") is None


def test_legacy_request_reuses_v2_after_final_progress_failure(
    prepared_workflow, monkeypatch
):
    job, request, datasets = prepared_workflow
    record = job.read()
    del record["scoring_version"]
    job.write(record)
    folder = Path(request.models) / job.model_id
    update_step = WorkflowRecord.update_step

    def fail_last_progress(self, key, **values):
        if key == "train" and "status" not in values and folder.is_dir():
            raise OSError("마지막 진행 기록 실패")
        update_step(self, key, **values)

    with monkeypatch.context() as patch:
        patch.setattr(WorkflowRecord, "update_step", fail_last_progress)
        with pytest.raises(OSError, match="마지막 진행 기록 실패"):
            training_pipeline.train_workflow_model.fn(job, request, datasets)
    assert job.read()["steps"]["train"]["status"] == "failed"
    assert (
        read_model_run(folder, "로컬").manifest["scoring_version"] == "model-c-flow-v2"
    )
    monkeypatch.setattr(
        training_pipeline, "train_model_c", lambda *a, **k: pytest.fail("재학습")
    )
    with pytest.raises(ValueError, match="데이터 버전"):
        training_pipeline.train_workflow_model.fn(
            job, request, {**datasets, "2024-05": "changed"}
        )
    assert job.read()["steps"]["train"]["status"] == "failed"
    training_pipeline.train_workflow_model.fn(job, request, datasets)
    step = job.read()["steps"]["train"]
    assert step["status"] == "reused"
    assert step["message"] == job.model_id
    result = training_pipeline.validate_and_publish.fn(job, request, datasets)
    assert Path(result).is_dir()
    assert job.read()["steps"]["train"] == step


def test_finished_v1_workflow_can_retry_publication_only(
    prepared_workflow, monkeypatch
):
    job, request, datasets = prepared_workflow
    drive = Path(request.drive)
    training_pipeline.train_workflow_model.fn(job, request, datasets)

    folder = Path(request.models) / job.model_id
    _convert_to_v1_bundle(folder)

    # 새 실행의 판본만 v1으로 바꿔서는 게시할 수 없다.
    with pytest.raises(ValueError, match="평가 기준"):
        training_pipeline.validate_and_publish.fn(job, request, datasets)
    record = job.read()
    del record["scoring_version"]
    job.write(record)
    monkeypatch.setattr(
        training_pipeline, "train_model_c", lambda *a, **k: pytest.fail("재학습")
    )
    for invalid in (
        {"status": "pending"},
        {"status": "failed"},
        {"message": "another-run"},
    ):
        job.update_step("train", **invalid)
        with pytest.raises(ValueError, match="평가 기준"):
            training_pipeline.train_workflow_model.fn(job, request, datasets)
        with pytest.raises(ValueError, match="평가 기준"):
            training_pipeline.validate_and_publish.fn(job, request, datasets)
        job.write(record)
    with pytest.raises(ValueError, match="데이터 버전"):
        training_pipeline.train_workflow_model.fn(
            job, request, {**datasets, "2024-05": "changed"}
        )
    assert job.read()["steps"]["train"] == record["steps"]["train"]

    # 동일 실행이라도 v2로 다시 계산한 지표를 v1 모델과 함께 게시하지 않는다.
    metrics = folder / "metrics.json"
    original = metrics.read_bytes()
    changed = json.loads(original)
    changed["comparison_context"]["scoring_version"] = (
        training_pipeline.FLOW_SCORING_VERSION
    )
    metrics.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="평가 기준"):
        training_pipeline.validate_and_publish.fn(job, request, datasets)
    assert not (drive / "models" / "lightgbm" / job.model_id).exists()
    metrics.write_bytes(original)

    training_pipeline.train_workflow_model.fn(job, request, datasets)
    result = Path(training_pipeline.validate_and_publish.fn(job, request, datasets))
    assert result == drive / "models" / "lightgbm" / job.model_id
    shared = read_model_run(result, "공유 Drive")
    assert shared.manifest["scoring_version"] == "model-c-flow-v1"
    assert "comparison_context" not in saved_report(shared)
    assert (result / "artifacts/metrics.json").read_bytes() == (
        folder / "metrics.json"
    ).read_bytes()


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_workflow_request_round_trip_preserves_legacy_default(tmp_path, minutes):
    request = WorkflowRequest(
        str(tmp_path),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        False,
        max_minutes=minutes,
    )
    job = create_workflow(tmp_path / "jobs", request)
    stored = job.read()["request"]
    assert {"region", "target_policy", "station_identity"}.isdisjoint(stored)
    if minutes == 60:
        assert "max_minutes" not in stored
    else:
        assert stored["max_minutes"] == minutes
    restored = WorkflowRequest(**stored)
    assert restored.max_minutes == minutes
    assert restored.to_record() == stored
    # 개발 중 명시적으로 60분을 저장한 기록도 다음 저장 시 호환 형식으로 쓴다.
    assert WorkflowRequest(**{**stored, "max_minutes": minutes}).to_record() == stored


def test_workflow_checks_resolved_settings_before_reusing_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = WorkflowRequest(
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        False,
        4,
    )
    job = create_workflow(tmp_path / "jobs", request)
    persisted = WorkflowRequest(**job.read()["request"])
    model_manifest = {
        "run_id": job.model_id,
        "rounds": 4,
        "training_settings": persisted.settings.copy(),
        "scoring_version": training_pipeline.FLOW_SCORING_VERSION,
        "datasets": [
            {
                "name": f"{request.profile}/2024-05",
                "context": "training",
                "sha256": "train",
            },
            {
                "name": f"{request.profile}/2024-06",
                "context": "validation",
                "sha256": "valid",
            },
        ],
    }
    run = SimpleNamespace(
        manifest=model_manifest,
        region=request.region,
        algorithm="lightgbm",
        profile=request.profile,
        training_months=("2024-05",),
        validation_months=("2024-06",),
    )
    monkeypatch.setattr(training_pipeline, "read_model_run", lambda *_: run)
    datasets = {"2024-05": "train", "2024-06": "valid"}
    assert (
        training_pipeline.checked_model(job, persisted, datasets).name == job.model_id
    )
    with pytest.raises(ValueError, match="요청 설정"):
        training_pipeline.checked_model(
            job, replace(persisted, selection_metric="mse"), datasets
        )
    changed = replace(
        persisted,
        settings={**persisted.settings, "seed": persisted.settings["seed"] + 1},
    )
    with pytest.raises(ValueError, match="요청 설정"):
        training_pipeline.checked_model(job, changed, datasets)
    model_manifest["scoring_version"] = "model-c-flow-v1"
    with pytest.raises(ValueError, match="평가 기준"):
        training_pipeline.checked_model(job, persisted, datasets)
    del model_manifest["scoring_version"]
    # Older workflows can resume with their original round-only manifest.
    del model_manifest["training_settings"]
    with pytest.raises(ValueError, match="요청 설정"):
        training_pipeline.checked_model(job, persisted, datasets)
    assert training_pipeline.checked_model(job, request, datasets).name == job.model_id
    run.region = "daejeon"
    with pytest.raises(ValueError, match="지역"):
        training_pipeline.checked_model(job, request, datasets)


def test_workflow_keeps_previous_record_and_cleans_up_on_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = WorkflowRecord(tmp_path, "workflow-20240501-123456-12345678")
    record.path.parent.mkdir()
    record.write({"status": "pending"})
    original = workflow_state.NamedTemporaryFile

    @contextmanager
    def fail_on_close(*args, **kwargs):
        with original(*args, **kwargs) as stream:
            yield stream
        raise OSError(errno.EIO, "temporary file close failed")

    monkeypatch.setattr(workflow_state, "NamedTemporaryFile", fail_on_close)
    with pytest.raises(OSError, match="close failed"):
        record.write({"status": "completed"})
    assert record.read() == {"status": "pending"}
    assert not list(record.path.parent.glob(".workflow-*"))


def test_workflow_rejects_non_ascii_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="워크플로우 ID"):
        WorkflowRecord(tmp_path, "workflow-２０２４０５０１-123456-12345678")


@pytest.mark.parametrize("tune", [False, True])
def test_workflow_screen_submits_random_forest(tmp_path, monkeypatch, tune):
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    # 4월에도 공개된 기준판이 있어야 두 학습 월 모두에 같은 피처를 만들 수 있다.
    with (drive / STATION_SNAPSHOTS).open("a", encoding="utf-8") as stream:
        stream.write("2024-03,2024-03-31,1,60,127\n")
    executions = []

    def execute(job):
        executions.append(job)
        return training_pipeline.WorkflowOutcome("out")

    monkeypatch.setattr(workflow_ui, "execute_workflow_result", execute)
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))

    def page():
        workflow_ui.workflow_workspace(
            tmp_path / "jobs",
            tmp_path / "unused/../sets",
            tmp_path / "unused/../models",
            lambda: drive,
            Operator(),
            lambda: None,
        )

    async def submit():
        async with user_simulation(page) as user:
            await user.open("/")
            for label, month in (
                ("학습 시작 월", "2024-04"),
                ("학습 종료 월", "2024-05"),
                ("검증 시작 월", "2024-06"),
                ("검증 종료 월", "2024-06"),
            ):
                user.find(kind=ui.input, content=label).type(month)
            user.find(marker="workflow-check").click()
            await user.should_see("학습 2개월 · 검증 1개월", retries=100)
            user.find(marker="workflow-feature-month").click()
            [algorithm] = user.find(marker="workflow-algorithm").elements
            [rounds] = user.find(marker="workflow-rounds").elements
            with user:
                user.find(marker="workflow-title").elements.pop().set_value("봄 비교")
                user.find(marker="workflow-description").elements.pop().set_value("월 피처만")
                algorithm.set_value("random_forest")
                assert rounds.value == 100
                rounds.set_value(7)
                algorithm.set_value("lightgbm")
                assert rounds.value == 120
                algorithm.set_value("random_forest")
                assert rounds.value == 7
            if tune:
                user.find(marker="workflow-tune").click()
                await user.should_not_see(marker="workflow-rounds")
                with user:
                    algorithm.set_value("lightgbm")
                    user.find(marker="workflow-preset").elements.pop().set_value("lightgbm-fast")
                await user.should_see("9,000회")
                user.find(marker="workflow-pruning").click()
                await user.should_see(marker="workflow-pruning-min-references")
                user.find(marker="workflow-early-stopping").click()
                await user.should_see(marker="workflow-min_rounds")
                with user:
                    algorithm.set_value("random_forest")
                    user.find(marker="workflow-trials").elements.pop().set_value(2)
                    user.find(marker="workflow-startup").elements.pop().set_value("1")
            user.find(kind=ui.button, content="워크플로우 실행").click()
            await user.should_see("Random Forest ·", retries=50)
            for _ in range(50):
                if executions:
                    break
                await asyncio.sleep(0.05)

    asyncio.run(submit())
    [job] = executions
    assert job.experiment().title == "봄 비교"
    assert job.experiment().description == "월 피처만"
    request = job.read()["request"]
    assert request["training"] == ["2024-04", "2024-05"]
    assert request["features"] == ["month"]
    assert request["datasets"] == str((tmp_path / "sets").resolve())
    assert request["models"] == str((tmp_path / "models").resolve())
    assert request["max_minutes"] == 120
    assert request["algorithm"] == "random_forest"
    if tune:
        assert request["tuning_trials"] == 2
        assert request["tuning_options"]["preset"] == "standard"
        assert request["tuning_options"]["early_stopping"] is None
        assert request["tuning_options"]["pruning"] is None
        assert request["tuning_options"]["tpe_startup_trials"] == 1
        assert "max_samples" in request["tuning_space"]["ranges"]
        assert request["rounds"] == 100
    else:
        assert request["rounds"] == 7
        assert request["tuning_trials"] is None


@pytest.mark.parametrize("accepted", [True, False, None])
@pytest.mark.parametrize(
    "scenario", ["already_seen", "first_read_error", "resume_failed", "external"]
)
def test_delayed_stop_after_new_attempt_and_read_error(
    tmp_path, monkeypatch, accepted, scenario
):
    root = tmp_path / "jobs"
    datasets, models = tmp_path / "sets", tmp_path / "models"
    request = WorkflowRequest(
        str(tmp_path),
        str(datasets),
        str(models),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        False,
        1,
    )
    job = create_workflow(root, request)
    job.update(status="running", attempt=1)

    def page():
        workflow_ui.workflow_workspace(
            root, datasets, models, lambda: tmp_path, Operator(), lambda: None
        )

    async def check_screen():
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        resumed, finish_run = asyncio.Event(), asyncio.Event()
        worker_ready, advance, reread = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        offline = False
        read_activity = type(job).read_activity

        def read(self):
            if offline:
                raise OSError("offline")
            activity = read_activity(self)
            if worker_ready.is_set() and activity and activity[0]["attempt"] == 1:
                reread.set()
            return activity

        io_bound = workflow_ui.run.io_bound

        async def worker(fn, *args, **kwargs):
            nonlocal offline
            if fn is workflow_ui.execute_workflow_result:
                worker_ready.set()
                await advance.wait()
                resumed.set()
                if scenario == "resume_failed":
                    raise RuntimeError("재개 오류")
                job.update(status="running", attempt=2)
                offline = True
                await finish_run.wait()
                job.finish_stop()
                return training_pipeline.WorkflowOutcome(None, 2)
            if "attempt" not in kwargs:
                return await io_bound(fn, *args, **kwargs)
            attempt = kwargs["attempt"]
            if attempt == 2:
                return fn(attempt=attempt)
            assert attempt == 1
            started.set()
            await release.wait()
            finished.set()
            if accepted is None:
                raise OSError("offline")
            return accepted

        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("실행 중 · 실행 1회")
            monkeypatch.setattr(workflow_ui.run, "io_bound", worker)
            monkeypatch.setattr(type(job), "read_activity", read)
            user.find(kind=ui.button, content="작업 중지 예약").click()
            await asyncio.wait_for(started.wait(), 3)
            refresh = user.find(kind=ui.button, content="실행 기록 새로고침")
            if scenario == "already_seen":
                job.update(status="running", attempt=2)
                refresh.click()
                await user.should_see("실행 중 · 실행 2회")
                offline = True
            elif scenario == "external":
                job.update(status="stopped")
                refresh.click()
                await user.should_see("정지 완료 · 실행 1회")
                offline = True
                job.update(status="running", attempt=2)
            else:
                job.update(status="stopped")
                refresh.click()
                await user.should_see("정지 완료 · 실행 1회")
                user.find(kind=ui.button, content="이어 실행").click()
                await asyncio.wait_for(worker_ready.wait(), 3)
                refresh.click()
                await asyncio.wait_for(reread.wait(), 3)
                await user.should_see("이어 실행 준비 중")
                await user.should_not_see("정지 완료")
                advance.set()
                await asyncio.wait_for(resumed.wait(), 3)
            if offline:
                refresh.click()
                await user.should_see("선택한 실행 기록을 읽을 수 없습니다.")
            release.set()
            await asyncio.wait_for(finished.wait(), 3)
            if scenario == "external":
                await user.should_see("1회차 정지 완료 · 최신 상태 확인 불가")
            elif offline:
                await user.should_not_see("정지 완료")
                await user.should_not_see("1회차 중지 예약 접수")
            await user.should_not_see("작업 중지 예약 완료")
            await user.should_not_see("중지 요청이 적용되지 않았습니다.")
            await user.should_not_see("중지 예약 결과를 확인할 수 없습니다.")
            if scenario == "resume_failed":
                await user.should_see("워크플로우 실패 · 재개 오류")
                await user.should_see("정지 완료 · 실행 1회")
                assert (
                    user.find(kind=ui.button, content="이어 실행")
                    .elements.pop()
                    .enabled
                )
                return
            assert job.read()["status"] == "running" and job.read()["attempt"] == 2
            offline = False
            refresh.click()
            await user.should_see("실행 중 · 실행 2회")
            await user.should_not_see("최신 상태 확인 불가")
            assert (
                user.find(kind=ui.button, content="작업 중지 예약")
                .elements.pop()
                .enabled
            )
            if scenario == "first_read_error":
                user.find(kind=ui.button, content="작업 중지 예약").click()
                await user.should_see("작업 중지 예약 완료")
                assert job.stopping()
                finish_run.set()
                await user.should_see("정지 완료 · 실행 2회")

    with job.execution_lock():
        asyncio.run(check_screen())


def test_workflow_screen_disables_resume_for_incomplete_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = tmp_path / "drive"
    drive.mkdir()
    workflow_dir, datasets, models = (
        tmp_path / name for name in ("workflows", "datasets", "models")
    )
    request = WorkflowRequest(
        str(drive),
        str(datasets),
        str(models),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        False,
        1,
    )
    job = create_workflow(workflow_dir, request)
    job.update(status="failed", attempt=1)
    job.update_step("prepare:2024-05", status="failed", message="이전 단계 메시지")
    original = job.read()
    executions = []
    monkeypatch.setattr(workflow_ui, "execute_workflow_result", executions.append)

    def page() -> None:
        workflow_ui.workflow_workspace(
            workflow_dir, datasets, models, lambda: drive, Operator(), lambda: None
        )

    async def check_screen() -> None:
        async with user_simulation(page) as user:
            await user.open("/")
            resume = user.find(kind=ui.button, content="이어 실행")
            [button] = resume.elements
            refresh = user.find(kind=ui.button, content="실행 기록 새로고침")
            for key in ("attempt", "prefect_runs", "steps"):
                await user.should_see("이전 단계 메시지")
                await user.should_see("학습 2024-05")
                assert button.enabled

                job.write(
                    {name: value for name, value in original.items() if name != key}
                )
                # 화면이 자동 갱신되기 전에 들어온 클릭도 최신 기록을 확인합니다.
                resume.trigger("click")
                await user.should_see("선택한 실행 기록을 읽을 수 없습니다.")
                await user.should_not_see("이전 단계 메시지")
                await user.should_not_see("학습 2024-05")
                assert not button.enabled
                assert not executions

                job.write(original)
                refresh.click()

            await user.should_see("이전 단계 메시지")
            assert button.enabled

            with job.execution_lock():
                job.update(status="running")
                refresh.click()
                await user.should_see("실행 중 · 실행 1회")
                assert not button.enabled
                with job.state_lock():
                    refresh.click()
                    await asyncio.sleep(0.05)
                    await user.should_see("실행 중 · 실행 1회")
                    await user.should_not_see("선택한 실행 기록을 읽을 수 없습니다.")

                def unavailable(self):
                    raise OSError("offline")

                with monkeypatch.context() as scoped:
                    scoped.setattr(type(job), "read_activity", unavailable)
                    user.find(kind=ui.button, content="작업 중지 예약").click()
                    await user.should_see("1회차 중지 예약 접수 · 최신 상태 확인 불가")
                    await user.should_see("선택한 실행 기록을 읽을 수 없습니다.")
                    await user.should_not_see("중지 예약 실패")
                refresh.click()
                await user.should_see("중지 예약 중")
                assert job.stopping() and not button.enabled
                await user.should_see("작업 중지 예약 완료")
                await user.open("/")
                await user.should_see("중지 예약 중")
                assert not executions
                [button] = user.find(kind=ui.button, content="이어 실행").elements
                refresh = user.find(kind=ui.button, content="실행 기록 새로고침")

                # 화면이 실행 1회를 보고 있는 사이 서버가 실행 2회로 바뀐 경우
                job.update(status="running", attempt=1)
                refresh.click()
                await user.should_see("실행 중 · 실행 1회")
                stop_btn = user.find(kind=ui.button, content="작업 중지 예약")
                job.update(status="running", attempt=2)
                stop_btn.click()
                await user.should_see("실행 중 · 실행 2회")
                await user.should_see(
                    "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다."
                )
                assert job.read()["status"] == "running"
                assert stop_btn.elements.pop().enabled
                refresh.click()
                await user.should_see(
                    "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다."
                )

                # 최신 실행(2회)이 서버에 이미 반영된 뒤에도 브라우저의 이전 시도(1회) 클릭은 거부된다.
                [stop_el] = user.find(kind=ui.button, content="작업 중지 예약").elements
                assert stop_el.props.get("data-workflow-id") == job.id
                assert stop_el.props.get("data-attempt") == "2"
                user.find(kind=ui.button, content="작업 중지 예약").trigger(
                    "click", args={"job_id": job.id, "attempt": "1"}
                )
                await asyncio.sleep(0.05)
                for _ in range(20):
                    if stop_el.enabled:
                        break
                    await asyncio.sleep(0.02)
                await user.should_see("실행 중 · 실행 2회")
                await user.should_see(
                    "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다."
                )
                assert job.read()["status"] == "running"
                assert stop_el.enabled

                # 다른 워크플로우 ID로 들어온 지연 클릭도 현재 실행을 정지하지 않는다.
                user.find(kind=ui.button, content="작업 중지 예약").trigger(
                    "click",
                    args={
                        "job_id": "workflow-20240101-000000-00000000",
                        "attempt": "2",
                    },
                )
                await asyncio.sleep(0.05)
                assert job.read()["status"] == "running"

                # 최신 실행(2회)에 대한 정지 요청은 정상 수락된다.
                user.find(kind=ui.button, content="작업 중지 예약").click()
                await user.should_see("중지 예약 중 · 실행 2회")
                await user.should_see("작업 중지 예약 완료")
                assert job.stopping()
                assert "data-attempt" not in stop_el.props

                # 이후 새 실행(3회)이 시작되면 이전 안내 문구는 지워진다.
                job.update(status="running", attempt=3, publishing=False)
                refresh.click()
                await user.should_see("실행 중 · 실행 3회")
                await user.should_not_see("작업 중지 예약 완료")
                await user.should_not_see(
                    "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다."
                )

                # 요청을 기다리는 동안 갱신해도 중복 요청을 보내지 않는다.
                started, release, finished = (
                    asyncio.Event(),
                    asyncio.Event(),
                    asyncio.Event(),
                )
                attempts = []

                io_bound = workflow_ui.run.io_bound

                async def delayed_stop(fn, *args, attempt=None, **kwargs):
                    if attempt is None:
                        return await io_bound(fn, *args, **kwargs)
                    attempts.append(attempt)
                    started.set()
                    await release.wait()
                    finished.set()
                    raise OSError("offline")

                with monkeypatch.context() as scoped:
                    scoped.setattr(workflow_ui.run, "io_bound", delayed_stop)
                    stop_button = user.find(kind=ui.button, content="작업 중지 예약")
                    stop_button.click()
                    await asyncio.wait_for(started.wait(), 3)
                    refresh.click()
                    await asyncio.sleep(0.05)
                    assert not stop_el.enabled
                    stop_button.trigger(
                        "click", args={"job_id": job.id, "attempt": "3"}
                    )
                    await asyncio.sleep(0.05)
                    assert attempts == [3]
                    job.update(status="running", attempt=4)
                    refresh.click()
                    await user.should_see("실행 중 · 실행 4회")
                    assert stop_el.enabled
                    release.set()
                    await asyncio.wait_for(finished.wait(), 3)
                    await user.should_not_see("중지 예약 실패")
                    assert stop_el.enabled

                # 최종 게시가 시작된 뒤 도착한 정지 클릭은 거부되고 버튼이 비활성화된다.
                job.update(status="running", attempt=4, publishing=True)
                user.find(kind=ui.button, content="작업 중지 예약").click()
                await user.should_see("최종 게시가 시작되어 정지할 수 없습니다.")
                assert not stop_el.enabled
                assert "data-attempt" not in stop_el.props
                assert job.read()["status"] == "running"
            refresh.click()
            await user.should_see("실행 중단 · 이어 실행 가능")
            assert button.enabled

            # 정지 결과가 워커에서 돌아온 후에만 화면 갱신을 검사한다.
            # 부하가 큰 CI에서 파일 쓰기 시간이 NiceGUI의 기본 확인 시간을 넘을 수 있다.
            stopped_ready = asyncio.Event()
            loop = asyncio.get_running_loop()

            def stopped(record):
                record.update(attempt=5, status="stopped", publishing=False)
                monkeypatch.setattr(type(job), "read_activity", unavailable)
                loop.call_soon_threadsafe(stopped_ready.set)
                return training_pipeline.WorkflowOutcome(None, 5)

            monkeypatch.setattr(workflow_ui, "execute_workflow_result", stopped)
            user.find(kind=ui.button, content="이어 실행").click()
            await asyncio.wait_for(stopped_ready.wait(), 5)
            await user.should_see("5회차 정지 완료 · 최신 상태 확인 불가", retries=30)
            await user.should_see("선택한 실행 기록을 읽을 수 없습니다.")
            await user.should_not_see("워크플로우 실패")

    asyncio.run(check_screen())


@pytest.mark.parametrize(
    ("accepted", "status", "active", "stale_attempt", "publishing", "message"),
    [
        (True, "stopping", True, False, False, "작업 중지 예약 완료"),
        (False, "stopping", True, False, False, "이미 중지가 예약되었습니다."),
        (True, "stopped", False, False, False, "정지 완료"),
        (False, "completed", False, False, False, "이미 실행이 완료되었습니다."),
        (False, "running", False, False, False, "현재 정지할 수 없는 실행입니다."),
        (None, "running", True, False, False, "중지 예약 결과를 확인할 수 없습니다."),
        (
            False,
            "running",
            True,
            False,
            True,
            "최종 게시가 시작되어 정지할 수 없습니다.",
        ),
        (None, "running", True, False, True, "중지 예약 결과를 확인할 수 없습니다."),
        (
            False,
            "running",
            True,
            True,
            False,
            "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다.",
        ),
        (
            False,
            "completed",
            False,
            True,
            False,
            "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다.",
        ),
    ],
)
def test_stop_feedback_uses_latest_status(
    accepted, status, active, stale_attempt, publishing, message
):
    if stale_attempt or publishing:
        assert (
            workflow_ui.stop_feedback(
                accepted,
                status,
                active,
                stale_attempt=stale_attempt,
                publishing=publishing,
            )
            == message
        )
    else:
        assert workflow_ui.stop_feedback(accepted, status, active) == message


@pytest.fixture
def weather_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    weather = drive / WEATHER_FILES.format(year=2024)
    weather.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(weather, "wt", encoding="utf-8") as stream:
        stream.write(
            "observed_at_kst,nx,ny,temperature_c,precipitation_1h_mm,relative_humidity_pct,wind_speed_ms\n"
            "2024-05-06T06:00:00+09:00,60,127,8.5,0,62,1.2\n"
            "2024-06-06T06:00:00+09:00,60,127,9.5,0,62,1.2\n"
        )
    with monkeypatch.context() as old:
        old.setattr("ai_backend.features.dataset_catalog.policy_suffix", lambda _: "")
        job = create_workflow(
            tmp_path / "jobs",
            WorkflowRequest(
                str(drive),
                str(tmp_path / "sets"),
                str(tmp_path / "models"),
                str(tmp_path / "tracking"),
                ("2024-05",),
                "2024-06",
                "2024-06",
                ("weather",),
                True,
                rounds=2,
                settings={"num_threads": 1},
            ),
        )
        request = WorkflowRequest(**job.read()["request"])
        original_profile = request.profile
        datasets = {}
        for month in ("2024-05", "2024-06"):
            training_pipeline.prepare_month.fn(job, request, month)
            training_pipeline.generate_month.fn(job, request, month)
            datasets[month] = training_pipeline.verify_month.fn(job, request, month)
            training_pipeline.share_month.fn(job, request, month, datasets[month])
        training_pipeline.train_workflow_model.fn(job, request, datasets)

    assert request.profile != original_profile
    monkeypatch.setattr(training_pipeline, "flow_run", SimpleNamespace(id="retry"))
    monkeypatch.setattr(
        training_pipeline,
        "validate_and_publish",
        training_pipeline.validate_and_publish.fn,
    )
    for name in (
        "prepare_month",
        "generate_month",
        "share_month",
        "train_workflow_model",
    ):
        monkeypatch.setattr(
            training_pipeline, name, lambda *a: pytest.fail("게시 외 단계 실행")
        )

    def retry():
        return training_pipeline.training_workflow.fn(str(job.root), job.id)

    return job, request, datasets, retry


def test_weather_profile_change_retries_publication_only(weather_publication):
    job, request, _, retry = weather_publication
    saved = job.read()
    drive = Path(request.drive)
    published = drive / "models" / "lightgbm" / job.model_id
    job.update_step("train", message="another-run")
    with pytest.raises(ValueError, match="학습을 완료한 기록"):
        retry()
    job.write(saved)
    job.update_step("quality:2024-05", message="different")
    with pytest.raises(ValueError, match="품질 확인 기록"):
        retry()
    assert not published.exists()
    job.write(saved)
    retry()
    assert published.is_dir()
    assert job.read()["steps"]["train"] == saved["steps"]["train"]
    assert not (request.dataset_root / request.profile).exists()
    assert not (drive / "training_sets" / request.profile).exists()


def test_weather_publication_allows_only_matching_tuning_history(weather_publication):
    job, request, datasets, retry = weather_publication
    published = Path(request.drive) / "models" / "lightgbm" / job.model_id
    path = Path(request.models) / job.model_id / "manifest.json"
    original = path.read_bytes()
    manifest = json.loads(original)
    job.update(request=replace(request, tuning_trials=2).to_record())
    job.update_step(
        "tune",
        status="completed",
        best_trial=0,
        datasets=datasets,
        training_settings=manifest["training_settings"],
    )
    legacy = job.read()
    # 출처가 한쪽에만 남거나 양쪽이 서로 다른 경우는 게시하지 않는다.
    first = {"trial_number": 0}
    for step_origin, model_origin in (
        (first, None),
        (None, first),
        (first, {"trial_number": 1}),
    ):
        job.write(legacy)
        if step_origin is not None:
            job.update_step("tune", tuning_origin=step_origin)
        if model_origin is not None:
            path.write_text(
                json.dumps({**manifest, "tuning_origin": model_origin}),
                encoding="utf-8",
            )
        with pytest.raises(ValueError, match="이전 튜닝 결과"):
            retry()
        path.write_bytes(original)
    assert not published.exists()

    # 구형 기록도 선택된 설정이 저장된 모델과 일치해야 한다.
    job.write(legacy)
    job.update_step(
        "tune", training_settings={**manifest["training_settings"], "rounds": 3}
    )
    with pytest.raises(ValueError, match="요청 설정"):
        retry()
    assert not published.exists()
    job.write(legacy)
    retry()
    assert published.is_dir()
    assert job.read()["steps"]["tune"] == legacy["steps"]["tune"]


def test_old_estimated_zero_publication_requires_new_dataset(weather_publication):
    job, request, _, retry = weather_publication
    job.update(request=replace(request, include_estimated_zeros=True).to_record())
    path = Path(request.models) / job.model_id / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["profile"] += "-estimated_zero_v1"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="추정 0건 v1.*v2"):
        retry()
    assert not (Path(request.drive) / "models" / "lightgbm" / job.model_id).exists()


@pytest.mark.parametrize(
    "legacy,interruption", [(False, "running"), (False, "failed"), (True, "running")]
)
def test_weather_publication_after_interrupted_train_checkpoint(
    weather_publication, legacy, interruption
):
    job, request, _, retry = weather_publication
    folder = Path(request.models) / job.model_id
    if legacy:
        _convert_to_v1_bundle(folder)
        record = job.read()
        del record["scoring_version"]
        job.write(record)
    published = Path(request.drive) / "models" / "lightgbm" / job.model_id
    for status in ("pending", "failed") if legacy else ("pending",):
        job.update_step("train", status=status, message="")
        with pytest.raises(ValueError, match="학습을 완료한 기록"):
            retry()

    # 마지막 진행률을 기록한 뒤 run_stage가 완료를 기록하기 직전에 중단됐다.
    job.update_step("train", status=interruption, message="4/4 모델 저장", seconds=None)
    interrupted = job.read()["steps"]["train"]
    for filename, field, expected in (
        ("manifest.json", "run_id", "요청 설정"),
        ("manifest.json", "datasets", "데이터 버전"),
        ("run.json", "status", "MLflow"),
    ):
        path = folder / filename
        original = path.read_bytes()
        record = json.loads(original)
        if field == "run_id":
            record["run_id"] = "another-run"
        elif field == "datasets":
            record["datasets"][0]["sha256"] = "changed"
        else:
            record["mlflow"]["info"]["status"] = "RUNNING"
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match=expected):
            retry()
        assert job.read()["steps"]["train"] == interrupted
        assert not published.exists()
        path.write_bytes(original)

    retry()
    assert published.is_dir()
    assert job.read()["steps"]["train"] == {
        **interrupted,
        "status": "reused",
        "message": job.model_id,
    }
    assert not (request.dataset_root / request.profile).exists()
