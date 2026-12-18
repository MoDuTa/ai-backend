"""지역별 Prefect 실행과 재개를 임시 Drive에서 검증한다."""

from dataclasses import replace
from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import monthly as monthly  # noqa: PLC0414

from ai_backend.flows.training_pipeline import execute_workflow
from ai_backend.flows.workflow_state import (
    WorkflowRequest,
    create_workflow,
    list_workflows,
)
from ai_backend.training.model_catalog import read_model_run


def request_for(root):
    return WorkflowRequest(
        drive=str(root / "drive"),
        datasets=str(root / "sets"),
        models=str(root / "models"),
        tracking=str(root / "tracking"),
        training=("2025-06",),
        start="2025-07",
        end="2025-07",
        features=(),
        prepare_missing=False,
        rounds=2,
        settings={"num_threads": 1},
        region="daejeon",
    )


def test_daejeon_workflow_resumes_and_publishes(monthly, tmp_path, monkeypatch):
    import ai_backend.flows.training_pipeline as pipeline

    # 이력 복구 시에는 방금 생성한 두 달의 학습셋을 다시 확인하고 재사용해야 한다.
    request = replace(request_for(tmp_path), datasets=str(tmp_path / "new_sets"))
    jobs = tmp_path / "jobs"
    job = create_workflow(jobs, request)
    assert job.root == jobs / "regions/daejeon"
    assert not list_workflows(jobs)
    assert job.id in list_workflows(job.root)
    assert job.read()["request"]["region"] == "daejeon"
    model = request.model_root / job.model_id
    with prefect_test_harness():
        with monkeypatch.context() as patch:

            def stop(*args):
                raise ValueError("게시 중단")

            patch.setattr(pipeline, "publish_run", stop)
            with pytest.raises(RuntimeError, match="게시 중단"):
                execute_workflow(job)
        assert job.read()["steps"]["validate"]["status"] == "failed"
        assert job.read()["steps"]["dataset:2025-06"]["status"] == "completed"
        assert read_model_run(model, "로컬").region == "daejeon"

        def refuse(*args, **kwargs):
            pytest.fail("이미 저장한 모델을 재학습했습니다.")

        monkeypatch.setattr(pipeline, "train_model_c", refuse)
        result = execute_workflow(job)
    assert job.read()["steps"]["train"]["status"] == "reused"
    assert job.read()["steps"]["dataset:2025-06"]["status"] == "reused"
    assert job.read()["attempt"] == 2
    assert job.read()["status"] == "completed"
    shared = monthly.drive / "regions/daejeon"
    assert Path(result) == shared / "models/lightgbm" / job.model_id
    assert (shared / "training_sets/features-base/2025-07/manifest.json").is_file()
    assert not (monthly.drive / "models").exists()
    assert not (monthly.drive / "training_sets").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"training": ("2025-07",), "start": "2025-08", "end": "2025-08"},
        {"end": "2026-01"},
        {"features": ("bus",)},
        {"prepare_missing": True},
        {"include_estimated_zeros": True},
        {"tuning_trials": 0},
    ],
)
def test_wrong_regional_request_is_rejected_before_creation(tmp_path, changes):
    (tmp_path / "drive").mkdir()
    with pytest.raises(ValueError, match="대전|Trial 횟수"):
        create_workflow(tmp_path / "jobs", replace(request_for(tmp_path), **changes))
    assert not (tmp_path / "jobs").exists()


def test_daejeon_cli_resume_uses_the_same_job(tmp_path, monkeypatch):
    import sys

    from ai_backend.flows import training_pipeline

    drive = tmp_path / "drive"
    drive.mkdir()
    jobs = tmp_path / "jobs"
    called = []
    monkeypatch.setattr(training_pipeline, "execute_workflow", called.append)
    args = ["training_pipeline", "--region", "daejeon", "--workflow-dir", str(jobs)]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--drive-root",
            str(drive),
            "--train-months",
            "2025-06",
            "--validation-start",
            "2025-07",
            "--validation-end",
            "2025-07",
            "--features",
            "sd",
            "srtm_elevation",
        ],
    )
    training_pipeline.main()
    [job] = called
    assert job.read()["request"]["features"] == ["sd", "srtm_elevation"]
    monkeypatch.setattr(sys, "argv", [*args, "--resume", job.id])
    training_pipeline.main()
    assert called == [job, job]


def test_daejeon_workflow_tunes_and_reuses_pinned_trial(monthly, tmp_path, monkeypatch):
    import ai_backend.flows.training_pipeline as pipeline
    from ai_backend.training.run_history import read_run_export
    from ai_backend.training.tuning_context import TuningContext

    request = replace(
        request_for(tmp_path),
        rounds=None,
        settings=None,
        tuning_trials=2,
        selection_metric="rmse",
        tuning_space={
            "ranges": {"rounds": [2, 3]},
            "fixed_settings": {"num_threads": 1},
        },
    )
    job = create_workflow(tmp_path / "jobs", request)
    with prefect_test_harness():
        with monkeypatch.context() as patch:

            def offline(*args):
                raise ValueError("탐색 결과 게시 중단")

            patch.setattr(pipeline, "publish_study", offline)
            with pytest.raises(RuntimeError, match="탐색 결과 게시 중단"):
                execute_workflow(job)

        def no_retry(*args, **kwargs):
            pytest.fail("이미 끝난 탐색을 재실행했습니다.")

        monkeypatch.setattr(
            "ai_backend.flows.tuning_pipeline.run_tuning_flow", no_retry
        )
        output = Path(execute_workflow(job))
    context = TuningContext("daejeon")
    saved = job.read()["steps"]["tune"]
    assert saved["status"] == "reused"
    origin = saved["tuning_origin"]
    study = context.local(job.path.parent / "studies", origin["study_id"])
    assert len(study.trials) == 2 and study.best_trial.number == origin["trial_number"]
    assert study.user_attrs["region"] == origin["region"] == "daejeon"
    shared = context.shared(monthly.drive, origin["study_uuid"], origin["share_digest"])
    assert shared["region"] == "daejeon"
    assert not (monthly.drive / "tuning_studies").exists()
    run = read_model_run(output, "공유")
    assert run.region == "daejeon" and run.manifest["tuning_origin"] == origin
    assert run.manifest["training_settings"] == origin["training_settings"]
    assert (
        read_run_export(request.model_root / job.model_id)["params"]["region"]
        == "daejeon"
    )
    assert run.tuning_validation_months == ("2025-07",)


def test_daejeon_request_keeps_explicit_regional_keys(tmp_path):
    request = replace(request_for(tmp_path), target_policy="C", station_identity=True)
    record = request.to_record()
    assert record["region"] == "daejeon"
    assert record["target_policy"] == "C" and record["station_identity"] is True
    assert WorkflowRequest(**record) == request
