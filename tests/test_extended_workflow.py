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
            / "horizon-120m"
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
    assert report["planned_trial_fits"] == 8
    digest = publish_study(drive, report)
    assert (
        trial_origin(read_shared_study(drive, report["study_uuid"], digest), 0)[
            "max_minutes"
        ]
        == 120
    )
    flow.train_workflow_model.fn(job, req, datasets)
    folder = Path(flow.validate_and_publish.fn(job, req, datasets))
    model = read_model_run(folder, "공유 Drive")
    assert model.horizon.max_minutes == 120 and len(model.files) == 8
    assert read_run_export(folder)["params"]["model_count"] == "8"
