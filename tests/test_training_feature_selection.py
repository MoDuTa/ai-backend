"""같은 월별 원본에 여러 실험을 연결할 때의 선택·호환 규칙."""

import json
import sys
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_daejeon_target_policies import sample
from test_training_workflow import write_workflow_inputs

from ai_backend.flows import training_pipeline as pipeline
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training.feature_selection import training_columns, training_groups
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.queue_staging import queue_staging


@pytest.fixture
def request_args(tmp_path):
    return WorkflowRequest(
        drive=str(tmp_path / "drive"),
        datasets=str(tmp_path / "sets"),
        models=str(tmp_path / "models"),
        tracking=str(tmp_path / "tracking"),
        training=("2024-05",),
        start="2024-06",
        end="2024-06",
        features=("month", "season", "weekend"),
        prepare_missing=True,
        rounds=2,
        settings={"num_threads": 1},
    )


def test_existing_requests_and_explicit_base_are_distinct(request_args):
    assert "training_features" not in request_args.to_record()
    base = replace(request_args, training_features=())
    assert base.to_record()["training_features"] == []
    assert WorkflowRequest(**base.to_record()).training_features == ()
    assert base.profile == request_args.profile
    assert base.monthly == request_args.monthly
    assert training_columns(
        ("station_no", "weekday", "month_of_year", "season", "slot_10min"),
        {"feature_groups": ["month", "season"]},
        (),
        "2024-05",
    ) == ("station_no", "weekday", "slot_10min")


@pytest.mark.parametrize(
    "groups", ["month", ["month", "month"], ["holidays"], ["target_rental_0_30"], [1]]
)
def test_invalid_selection_fails_before_enqueue(request_args, groups):
    with pytest.raises(ValueError, match="학습"):
        replace(request_args, training_features=groups)


def test_group_validation_uses_region_and_complete_manifest(request_args):
    with pytest.raises(ValueError, match="지원하지 않는"):
        training_groups(("profile_avg",), "seoul")
    with pytest.raises(ValueError, match="Optuna"):
        replace(request_args, training_features=(), tuning_trials=2)
    manifest = {"feature_groups": ["weather"]}
    with pytest.raises(ValueError, match="2024-05.*누락"):
        training_columns(
            ("station_no", "temperature_c"), manifest, ("weather",), "2024-05"
        )
    manifest["missing_optional_groups"] = ["weather"]
    with pytest.raises(ValueError, match="사용할 수 없는"):
        training_columns(("station_no",), manifest, ("weather",), "2024-05")


def test_custom_outputs_cannot_pull_another_groups_columns():
    key = "custom_1234567890abcdef"
    field = key + "_1_value"
    recipe = {"output_columns": [field]}
    manifest = {"feature_groups": [key], "custom_features": {key: recipe}}
    cols = ("station_no", "season", field)
    assert training_columns(cols, manifest, (key,), "2024-05") == ("station_no", field)
    recipe["output_columns"] = ["season"]
    with pytest.raises(ValueError, match="사용자 피처"):
        training_columns(cols, manifest, (key,), "2024-05")


def test_cli_records_subset_and_resume_cannot_override_it(tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(
        pipeline, "execute_workflow", lambda job: jobs.append(job) or "ok"
    )
    args = ["workflow", "--workflow-dir", str(tmp_path / "jobs")]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--drive-root",
            str(tmp_path),
            "--train-months",
            "2024-05",
            "--validation-start",
            "2024-06",
            "--validation-end",
            "2024-06",
            "--features",
            "month",
            "season",
            "weekend",
            "--training-features",
            "weekend",
            "month",
        ],
    )
    pipeline.main()
    (job,) = jobs
    req = job.experiment().request
    assert req.features == ["month", "season", "weekend"]
    assert req.training_features == ("month", "weekend")
    monkeypatch.setattr(sys, "argv", [*args, "--resume", job.id, "--training-features"])
    with pytest.raises(SystemExit, match="2"):
        pipeline.main()


def test_same_months_train_two_different_inputs(tmp_path, request_args, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    write_workflow_inputs(tmp_path / "drive")
    months = ("2024-05", "2024-06")
    root = tmp_path / "jobs"
    full = create_workflow(root, request_args)
    req = full.experiment().request
    subset = create_workflow(
        root,
        replace(req, training_features=("month", "weekend")),
        group_id=full.experiment().group_id,
    )
    datasets = {}
    for month in months:
        pipeline.prepare_month.fn(full, req, month)
        pipeline.generate_month.fn(full, req, month)
        datasets[month] = pipeline.verify_month.fn(full, req, month)

    runs = []
    with queue_staging():
        for job in (full, subset):
            current = job.experiment().request
            pipeline.train_workflow_model.fn(job, current, datasets)
            folder = pipeline.checked_model(job, current, datasets)
            runs.append(read_model_run(folder, "local"))
    a, b = runs
    assert a.manifest["datasets"] == b.manifest["datasets"]
    assert a.manifest["training_rows"] == b.manifest["training_rows"]
    reports = [saved_report(run)["overall"] for run in runs]
    samples = [
        {target: scores["samples"] for target, scores in report.items()}
        for report in reports
    ]
    assert samples[0] == samples[1] and sum(samples[0].values()) > 0
    assert "season" in a.columns
    assert b.columns == tuple(c for c in a.columns if c != "season")
    assert "season" not in b.manifest["categorical"]
    assert b.manifest["training_features"] == ["month", "weekend"]
    with pytest.raises(ValueError, match="요청 설정"):
        pipeline.checked_model(subset, req, datasets)


def test_daejeon_identity_weights_and_validation_month_check(tmp_path):
    sources = {m: sample(tmp_path, m, "C") for m in ("2025-03", "2025-07")}
    for month, (path, _) in sources.items():
        table = pq.read_table(path)
        table = table.append_column(
            "month_of_year", pa.array([int(month[-2:])] * len(table))
        )
        pq.write_table(table, path)
        file = path.with_name("manifest.json")
        info = json.loads(file.read_bytes())
        info["feature_groups"] = ["month"]
        file.write_text(json.dumps(info), "utf8")

    def prepare():
        return prepare_model_c_data(
            tmp_path,
            sources["2025-03"][0].parent.parent.name,
            sources,
            ("2025-03",),
            ("2025-07",),
            threads=1,
            region="daejeon",
            training_features=("month",),
        )

    with prepare() as data:
        assert data.columns == ("model_station_id", "month_of_year")
        staged = pq.read_table(data.staged["2025-03"])
        assert "station_no" in staged.column_names
        assert 0.5 in staged["weight_0_30"].to_pylist()
    validation = sources["2025-07"][0].with_name("manifest.json")
    bad = json.loads(validation.read_bytes())
    bad["feature_groups"] = []
    validation.write_text(json.dumps(bad), "utf8")
    with pytest.raises(ValueError, match="2025-07.*month"), prepare():
        pytest.fail("검증 월에 없는 피처로 학습을 시작했습니다.")


def test_planned_columns_stop_at_mismatched_or_modified_request(tmp_path, request_args):
    from ai_backend.flows.workflow_queue import WorkflowQueue

    drive = tmp_path / "drive"
    drive.mkdir()
    queue = WorkflowQueue(tmp_path / "jobs")
    jobs = [
        create_workflow(
            queue.root,
            replace(request_args, training_features=groups, max_minutes=horizon),
        )
        for groups, horizon in (
            (("month",), 60),
            (("season",), 60),
            (("weekend",), 60),
            (None, 120),
        )
    ]
    rows = queue.enqueue_many(jobs)
    assert queue.cancel(rows[2].id)
    assert queue.planned_features() == ()
    with queue.claim_next() as current:
        assert current == jobs[0]
        assert queue.planned_features() == ("month", "season")
        jobs[1].update(request={})
        assert queue.planned_features() == ("month",)
        jobs[1].path.write_text("[]", encoding="utf-8")
        assert queue.planned_features() == ("month",)
        assert queue.entries()[1].status == "queued"
        assert current.complete("ok")
