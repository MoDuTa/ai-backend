"""V3 실험 명세의 저장, 구버전 호환, 그룹 구분과 재개 조건."""

import sys
from dataclasses import replace

import pytest

from ai_backend.flows import training_pipeline
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow


@pytest.fixture
def inputs(tmp_path):
    return WorkflowRequest(
        drive=str(tmp_path),
        datasets=str(tmp_path / "datasets"),
        models=str(tmp_path / "models"),
        tracking=str(tmp_path / "tracking"),
        training=("2025-06", "2025-05", "2025-06"),
        start="2025-07",
        end="2025-08",
        features=("month",),
        prepare_missing=False,
        operator_id="tester",
        operator_name="실험 담당자",
        algorithm="random_forest",
        settings={"rounds": 7},
        max_minutes=120,
    )


def test_group_members_keep_independent_inputs_and_progress(tmp_path, inputs):
    root = tmp_path / "jobs"
    job = create_workflow(
        root, inputs, title="  서울 비교  ", description="  기본값\r\n재현 "
    )
    spec = job.experiment()
    inputs.settings["rounds"] = 11
    other = create_workflow(root, inputs, group_id=spec.group_id, title=spec.title)
    assert job.id != other.id
    assert spec.experiment_id != other.experiment().experiment_id
    assert spec.group_id == other.experiment().group_id
    assert spec.title == "서울 비교"
    assert spec.description == "기본값\n재현"
    assert spec.request.operator.id == "tester"
    assert spec.request.operator.name == "실험 담당자"
    assert spec.request.months() == (("2025-05", "2025-06"), ("2025-07", "2025-08"))
    assert spec.request.training == ["2025-05", "2025-06"]
    assert spec.request.features == ["month"]
    assert spec.request.algorithm == "random_forest"
    assert spec.request.max_minutes == 120
    assert spec.request.settings["rounds"] == 7
    assert other.experiment().request.settings["rounds"] == 11
    job.update(status="stopped", attempt=2)
    assert job.experiment() == spec
    assert other.read()["status"] == "pending"


def test_daejeon_tuning_spec_retains_policy_and_search_space(tmp_path, inputs):
    req = replace(
        inputs,
        region="daejeon",
        target_policy="B",
        features=(),
        settings=None,
        tuning_trials=3,
    )
    job = create_workflow(tmp_path / "jobs", req)
    spec = job.experiment()
    assert spec.title == job.read()["created_at"][:10]
    assert spec.request.region == "daejeon"
    assert spec.request.target_policy == "B"
    assert spec.request.tuning_trials == 3
    assert "max_samples" in spec.request.tuning_space["ranges"]


def test_legacy_spec_is_stable_and_needs_no_migration(tmp_path, inputs):
    job = create_workflow(tmp_path / "jobs", replace(inputs, max_minutes=60))
    data = job.read()
    del data["experiment"]
    job.write(data)
    original = job.path.read_bytes()
    first = job.experiment()
    assert first == job.experiment()
    assert first.request.max_minutes == 60
    assert first.experiment_id == first.group_id == job.experiment_id
    assert first.title == first.description == ""
    assert job.path.read_bytes() == original


@pytest.mark.parametrize(
    "kwargs",
    [
        {"title": "한\n줄"},
        {"description": "가" * 501},
        {"description": "\x00"},
        {"group_id": "../그룹"},
        {"group_id": ""},
    ],
)
def test_invalid_experiment_rejected_before_creating_files(tmp_path, inputs, kwargs):
    root = tmp_path / "jobs"
    with pytest.raises(ValueError):
        create_workflow(root, inputs, **kwargs)
    assert not root.exists()


@pytest.mark.parametrize("change", [{"schema_version": 2}, {"experiment_id": "other"}])
def test_unknown_or_mismatched_spec_rejected(tmp_path, inputs, change):
    job = create_workflow(tmp_path / "jobs", inputs)
    data = job.read()
    data["experiment"].update(change)
    job.write(data)
    with pytest.raises(ValueError, match="명세"):
        job.experiment()


def test_cli_metadata_cannot_be_replaced_on_resume(tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(
        training_pipeline, "execute_workflow", lambda job: jobs.append(job) or "done"
    )
    base = ["workflow", "--workflow-dir", str(tmp_path / "jobs")]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base,
            "--drive-root",
            str(tmp_path),
            "--train-months",
            "2025-05",
            "--validation-start",
            "2025-06",
            "--validation-end",
            "2025-06",
            "--run-title",
            "서울 실험",
            "--run-description",
            "설명",
            "--group-id",
            "group-1",
        ],
    )
    training_pipeline.main()
    [job] = jobs
    spec = job.experiment()
    assert (spec.group_id, spec.title, spec.description) == (
        "group-1",
        "서울 실험",
        "설명",
    )
    monkeypatch.setattr(
        sys, "argv", [*base, "--resume", job.id, "--group-id", "group-2"]
    )
    with pytest.raises(SystemExit) as error:
        training_pipeline.main()
    assert error.value.code == 2
    assert jobs == [job]
    assert job.experiment() == spec
