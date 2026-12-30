"""기본 60분 폴더와 분리된 장기 예측의 생성·탐색·학습·게시 계약."""

import json
from datetime import datetime
from pathlib import Path

import pytest
from mlflow import MlflowClient
from test_model_c_period_evidence import fit_copy_in_process
from test_training_workflow import write_workflow_inputs

from ai_backend.flows import training_pipeline as flow
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training import train_model_c as model_training
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.period_evidence import KST
from ai_backend.training.run_history import (
    FAILURE_STAGE_TAG,
    FAILURE_SUMMARY_TAG,
    read_run_export,
    tracking_client,
    write_run_export,
)
from ai_backend.training.study_sharing import publish_study, read_shared_study
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tune_model_c import study_summary, tune_model_c
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space


@pytest.fixture
def early():
    return False


@pytest.fixture
def extended_workflow(tmp_path, monkeypatch, early):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    if early:
        # Make rental and return validation trends diverge in the synthetic month.
        import pyarrow as pa
        import pyarrow.parquet as pq
        from test_training_workflow import RENTAL_COUNTS

        path = drive / RENTAL_COUNTS / "2024-06.parquet"
        counts = pq.read_table(path).to_pydict()
        counts["return_count"] = [0] * len(counts["return_count"])
        pq.write_table(pa.table(counts), path)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "data"),
        str(tmp_path / "models"),
        str(tmp_path / "mlflow"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        rounds=2,
        settings={"num_threads": 1},
        max_minutes=120,
    ).with_resolved_settings()
    job = create_workflow(tmp_path / "jobs", req)
    datasets = {}
    for month in ("2024-05", "2024-06"):
        flow.prepare_month.fn(job, req, month)
        flow.generate_month.fn(job, req, month)
        datasets[month] = flow.verify_month.fn(job, req, month)
        flow.share_month.fn(job, req, month, datasets[month])
        assert (
            drive
            / "training_sets"
            / "horizon-120m-v2"
            / req.profile
            / month
            / "targets.parquet"
        ).is_file()
    return job, req, datasets


def test_extended_training_and_publishing(tmp_path, extended_workflow):
    job, req, datasets = extended_workflow
    drive = Path(req.drive)
    study = tune_model_c(
        req.dataset_root,
        Selection(req.profile, req.training, req.start, req.end, 120),
        build_tuning_space(
            "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
        n_trials=1,
        sampler="random",
    )
    report = study_summary(study)
    assert report["planned_trial_fits"] == 6
    digest = publish_study(drive, report)
    assert (
        trial_origin(read_shared_study(drive, report["study_uuid"], digest), 0)[
            "max_minutes"
        ]
        == 120
    )
    flow.train_workflow_model.fn(job, req, datasets)
    folder = Path(flow.validate_and_publish.fn(job, req, datasets))
    from ai_backend.training.model_catalog import list_model_runs

    assert folder.parent == drive / "models/horizon-120m-v2/lightgbm"
    shared, unavailable = list_model_runs(tmp_path / "empty", drive)
    assert not unavailable and [run.folder for run in shared] == [folder]
    model = read_model_run(folder, "공유 Drive")
    assert model.horizon.max_minutes == 120 and len(model.files) == 6
    export = read_run_export(folder)
    assert export["params"]["model_count"] == "6"
    assert "validation/six_target_mean/mae" in export["metrics"]
    assert "validation/four_target_mean/mae" not in export["metrics"]
    assert "validation/rental_0_120/mae" in export["metrics"]
    assert "validation/rental_0_90/mae" not in export["metrics"]
    assert set(model.files) == {
        "rental_0_30",
        "return_0_30",
        "rental_30_60",
        "return_30_60",
        "rental_60_120",
        "return_60_120",
    }


@pytest.mark.parametrize("failure", ["timestamp", "upload"])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("prune", [False, True])
def test_resume_after_publication_failure(extended_workflow, monkeypatch, failure, early, prune):
    job, req, datasets = extended_workflow
    if early or prune:
        from dataclasses import replace as changed

        from ai_backend.flows import tuning_pipeline

        space = build_tuning_space(
            "lightgbm", objectives=["regression"], ranges={},
            fixed_settings={"rounds": 5, "num_threads": 1, "min_data_in_leaf": 1}
        )
        req = changed(
            req, rounds=None, settings=None, tuning_trials=1, tuning_space=space.to_dict(),
            tuning_options={
                "early_stopping": {"min_rounds": 2, "patience": 1, "min_delta": 0.0} if early else None,
                "pruning": {} if prune else None,
            },
        )
        job = create_workflow(job.path.parent, req)
        original_request = job.experiment().request

        def search(*args, workflow_job, tracking_dir, operator, **kwargs):
            return study_summary(tune_model_c(*args, **kwargs))

        monkeypatch.setattr(tuning_pipeline, "run_tuning_flow", search)
        req = flow.tune_workflow_settings(job, original_request, datasets)
        pinned = job.read()["steps"]["tune"]
        assert pinned["best_trial"] == 0
        if early:
            assert set(pinned["best_rounds_by_target"].values()) == {1, 5}
        else:
            assert "best_rounds_by_target" not in pinned
        assert "monitor_metadata" not in original_request.to_record()
        monkeypatch.setattr(tuning_pipeline, "run_tuning_flow", lambda *a, **kw: pytest.fail("재탐색"))
        if early:
            job.update_step("tune", best_rounds_by_target={})
            with pytest.raises(ValueError, match="최적 반복"):
                flow.tune_workflow_settings(job, original_request, datasets)
            job.update_step("tune", best_rounds_by_target=pinned["best_rounds_by_target"])
        assert flow.tune_workflow_settings(job, original_request, datasets) == req
    folder = req.model_root / job.model_id
    path = folder / "manifest.json"
    drive = Path(req.drive)
    monkeypatch.setattr(model_training, "_fit_in_worker", fit_copy_in_process)
    replace = Path.replace
    upload = MlflowClient.log_artifact

    def deny_replace(source, target):
        if target == path:
            raise PermissionError("게시 시각 쓰기 실패")
        return replace(source, target)

    def deny_upload(client, run_id, local_path, *args, **kwargs):
        if Path(local_path) == path:
            raise PermissionError("최종 명세 업로드 실패")
        return upload(client, run_id, local_path, *args, **kwargs)

    with monkeypatch.context() as blocked:
        if failure == "timestamp":
            blocked.setattr(Path, "replace", deny_replace)
        else:
            blocked.setattr(MlflowClient, "log_artifact", deny_upload)
        with pytest.raises(PermissionError, match="실패"):
            flow.train_workflow_model.fn(job, req, datasets)
        assert job.read()["steps"]["train"]["status"] == "failed"
        assert not (folder / "run.json").exists()
        manifest = json.loads(path.read_bytes())
        stamp = manifest["period_evidence"].get("artifact_available_at")
        assert (stamp is None) == (failure == "timestamp")
        run_id = manifest["mlflow_run_id"]
        client = tracking_client(Path(req.tracking))
        assert client.get_run(run_id).info.status == "FAILED"
        if failure == "upload":
            # 구판은 실제 실행 실패 후에도 먼저 내보낸 FINISHED 사본이 남았다.
            client.set_terminated(run_id, status="FINISHED")
            write_run_export(client, run_id, folder / "run.json")
            client.set_terminated(run_id, status="FAILED")
            client.set_tag(run_id, FAILURE_STAGE_TAG, "tracking")
        with pytest.raises(ValueError, match="게시"):
            flow.validate_and_publish.fn(job, req, datasets)
        monkeypatch.setattr(flow, "train_model_c", lambda *a, **kw: pytest.fail("재학습"))
        with pytest.raises(PermissionError, match="실패"):
            flow.train_workflow_model.fn(job, req, datasets)
        assert job.read()["steps"]["train"]["status"] == "failed"
        assert client.get_run(run_id).info.status == "FAILED"
        assert not (folder / "run.json").exists()
        assert not (drive / "models").exists()

    # 같은 실행이라도 다른 명세를 덮어쓰지 않는다.
    original = path.read_bytes()
    if early:
        assert manifest["best_rounds_by_target"] == pinned["best_rounds_by_target"]
        assert manifest["rounds"] == 5
        changed_map = {**manifest["best_rounds_by_target"], "rental_0_30": 2}
        path.write_text(json.dumps({**manifest, "best_rounds_by_target": changed_map}), encoding="utf-8")
        with pytest.raises(ValueError, match="최적 반복"):
            flow.train_workflow_model.fn(job, req, datasets)
        assert json.loads(path.read_bytes())["best_rounds_by_target"] == changed_map
        assert client.get_run(run_id).info.status == "FAILED"
    path.write_text(json.dumps({**manifest, "run_title": "다른 판본"}), encoding="utf-8")
    with pytest.raises(ValueError, match="게시 명세"):
        flow.train_workflow_model.fn(job, req, datasets)
    assert client.get_run(run_id).info.status == "FAILED"
    path.write_bytes(original)
    resumed = datetime.now(KST)
    flow.train_workflow_model.fn(job, req, datasets)
    assert job.read()["steps"]["train"]["status"] == "reused"
    final = json.loads(path.read_bytes())
    assert final["period_evidence"]["artifact_available_at"]
    if stamp:
        assert final["period_evidence"]["artifact_available_at"] == stamp
    else:
        assert datetime.fromisoformat(final["period_evidence"]["artifact_available_at"]) >= resumed
    actual = client.get_run(run_id)
    assert actual.info.status == "FINISHED"
    assert FAILURE_STAGE_TAG not in actual.data.tags
    assert FAILURE_SUMMARY_TAG not in actual.data.tags
    assert len(client.get_metric_history(run_id, "duration_seconds")) == 1
    assert Path(client.download_artifacts(run_id, "manifest.json")).read_bytes() == path.read_bytes()
    shared = Path(flow.validate_and_publish.fn(job, req, datasets))
    assert read_run_export(shared)["info"]["status"] == "FINISHED"
    assert read_run_export(shared)["info"]["run_id"] == run_id
    assert read_model_run(shared, "공유 Drive").manifest["period_evidence"] == final["period_evidence"]


def test_interrupted_six_model_bundle_resumes_then_scores_independent_month(
    tmp_path, monkeypatch
):
    """실제 워커를 중단한 뒤 새 실행에서 완료 모델만 복구하고 다음 달을 평가한다."""
    from test_prediction_horizons import make_month

    from ai_backend.training.evaluate_model_c import evaluate_saved_model
    from ai_backend.training.prediction_horizons import PredictionHorizon
    from ai_backend.training.train_model_c import train_model_c

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    horizon = PredictionHorizon(120)
    datasets = horizon.dataset_root(tmp_path / "sets")
    for month, day in ((1, 31), (2, 29), (3, 31)):
        make_month(datasets, datetime(2024, month, day, 21), horizon.targets)
    models = tmp_path / "중단 테스트"
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02", 120)
    options = {
        "settings": {"rounds": 2, "num_threads": 1, "min_data_in_leaf": 2},
        "tracking_dir": tmp_path / "tracking",
    }

    def stop_after_five(progress):
        if progress.stage == "fit" and progress.fitted == 5:
            raise RuntimeError("여섯 번째 모델 직전 중단")

    with pytest.raises(RuntimeError, match="여섯 번째"):
        train_model_c(datasets, models, selection, **options, progress=stop_after_five)
    assert not list(models.glob("run-*"))
    updates = []
    folder = train_model_c(
        datasets, models, selection, **options, resume=True, progress=updates.append
    )
    assert updates[-1].fitted == 6 and updates[-1].max_minutes == 120
    assert sum("완료 모델 복원" in event.message for event in updates) == 5
    model = read_model_run(folder, "로컬")
    assert model.manifest["resumed_targets"] == list(horizon.targets[:5])
    assert len(model.files) == 6
    assert model.manifest["prediction_intervals"] == [[0, 30], [30, 60], [60, 120]]
    drive = tmp_path / "drive"
    drive.mkdir()
    result = evaluate_saved_model(
        model,
        datasets,
        "2024-03",
        "2024-03",
        evaluation_kind="independent_test",
        tracking_dir=tmp_path / "tracking",
        record_to=models,
        share_drive=drive,
    )
    from ai_backend.training.model_catalog import evaluation_reports

    assert not result["record_warning"]
    shared = (
        drive
        / "models/horizon-120m-v2/evaluations"
        / model.identity
        / result["evaluation_id"]
    )
    assert (shared / "artifacts/metrics.json").is_file()
    assert not (drive / "models/evaluations").exists()
    assert evaluation_reports(model, tmp_path / "empty", drive)
    assert result["max_minutes"] == 120
    assert result["overall"]["rental_0_120"]["samples"] == 7
    assert result["overall"]["return_0_30"]["samples"] == 16


def test_shared_model_roots_are_disjoint(tmp_path):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    assert PredictionHorizon(30).model_root(tmp_path) == tmp_path / "models/horizon-30m"
    assert PredictionHorizon(60).model_root(tmp_path) == tmp_path / "models"
    assert (
        PredictionHorizon(120).model_root(tmp_path)
        == tmp_path / "models/horizon-120m-v2"
    )
