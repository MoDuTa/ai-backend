"""공통 월별 파일에서 일반 학습, Prefect, Optuna가 동일한 열을 사용하는지 검증한다."""

from dataclasses import replace
from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_regional_workflow import request_for
from test_unified import with_weather

from ai_backend.flows.training_pipeline import execute_workflow
from ai_backend.flows.workflow_state import create_workflow
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tuning_context import TuningContext


def test_unified_tune_resume(monthly, tmp_path, monkeypatch):
    import ai_backend.flows.training_pipeline as pipeline

    plan = with_weather(monthly)
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    selection = Selection(plan.profile, ("2025-06",), "2025-07", "2025-07")
    groups = ("month", "weather")
    model = read_model_run(
        train_model_c(
            plan.datasets,
            tmp_path / "reference",
            selection,
            region="daejeon",
            settings={"rounds": 2, "num_threads": 1},
            training_features=groups,
        ),
        "로컬",
    )
    request = replace(
        request_for(tmp_path),
        unified_revision=1,
        training_features=groups,
        rounds=None,
        settings=None,
        tuning_trials=1,
        tuning_space={
            "ranges": {"rounds": [1, 2]},
            "fixed_settings": {"num_threads": 1},
        },
    )
    job = create_workflow(tmp_path / "jobs", request)
    assert job.read()["request"]["pinned_datasets"]
    with prefect_test_harness():
        with monkeypatch.context() as patch:

            def interrupted(*args):
                raise ValueError("게시 중단")

            patch.setattr(pipeline, "publish_study", interrupted)
            with pytest.raises(RuntimeError, match="게시 중단"):
                execute_workflow(job)
        output = Path(execute_workflow(job))
    run = read_model_run(output, "공유")
    study = TuningContext("daejeon").local(
        job.path.parent / "studies", job.read()["steps"]["tune"]["study_id"]
    )
    assert run.training_features == model.training_features == groups
    assert run.columns == model.columns == tuple(study.user_attrs["feature_columns"])
    assert job.read()["steps"]["tune"]["status"] == "reused"
    assert len(study.trials) == 1


def test_first_workflow_pins_after_quality(monthly, tmp_path):
    plan = with_weather(monthly)
    request = replace(request_for(tmp_path), unified_revision=1)
    job = create_workflow(tmp_path / "jobs", request)
    assert "training_features" not in job.read()["request"]
    with prefect_test_harness():
        result = Path(execute_workflow(job))
    stored = job.experiment().request
    run = read_model_run(result, "공유")
    report = stored.coverage()
    assert stored.profile == plan.profile
    assert stored.pinned_datasets == report.datasets
    assert (
        run.training_features
        == stored.training_features
        == tuple(sorted(report.automatic))
    )
    assert "weather" not in run.training_features and "month" in run.training_features
    with pytest.raises(ValueError, match="판본"):
        replace(stored, pinned_datasets={"2025-06": "다른 ID"}).coverage()
