"""기본 60분 폴더와 분리된 장기 예측의 생성·탐색·학습·게시 계약."""

from pathlib import Path

from test_training_workflow import write_workflow_inputs

from ai_backend.flows import training_pipeline as flow
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import read_run_export
from ai_backend.training.study_sharing import publish_study, read_shared_study
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tune_model_c import study_summary, tune_model_c
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space


def test_extended_training_and_publishing(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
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


def test_interrupted_six_model_bundle_resumes_then_scores_independent_month(
    tmp_path, monkeypatch
):
    """실제 워커를 중단한 뒤 새 실행에서 완료 모델만 복구하고 다음 달을 평가한다."""
    from datetime import datetime

    import pytest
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
