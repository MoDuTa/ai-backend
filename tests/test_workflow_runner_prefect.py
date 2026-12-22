"""임시 Drive에서 두 실험의 실제 Prefect 학습·검증·게시 순서를 확인한다."""

from dataclasses import replace

from prefect.testing.utilities import prefect_test_harness
from test_training_workflow import write_workflow_inputs

from ai_backend.flows.workflow_comparison import group_results
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_runner import QueueResult, run_queue
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training import model_c_preparation
from ai_backend.training.model_catalog import read_model_run


def test_two_prefect_runs_publish_separate_models(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    queue = WorkflowQueue(tmp_path / "jobs")
    request = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        ("month", "season", "weekend"),
        True,
        rounds=1,
        max_minutes=30,
        settings={"num_threads": 1},
    )
    jobs = [
        create_workflow(
            queue.root,
            replace(
                request, rounds=n, training_features=("month" if n == 1 else "season",)
            ),
            group_id="compare",
            title=f"실험 {n}",
        )
        for n in (1, 2)
    ]
    queue.enqueue_many(jobs)
    joins = []
    stage_month = model_c_preparation.stage_month

    def record_join(db, source, output, month, cutoff, columns, **kwargs):
        # 월과 계절은 한 번에 결합하고 두 실험이 모두 제외한 주말은 건너뛴다.
        assert {"month_of_year", "season"}.issubset(columns)
        assert "is_weekend" not in columns
        joins.append(month)
        return stage_month(db, source, output, month, cutoff, columns, **kwargs)

    monkeypatch.setattr(model_c_preparation, "stage_month", record_join)
    with prefect_test_harness():
        assert run_queue(queue) == QueueResult(completed=2, failed=0, stopped=False)
    rows = queue.entries()
    assert [row.status for row in rows] == ["completed", "completed"]
    assert rows[0].finished_at <= rows[1].started_at
    runs = set()
    for n, job in enumerate(jobs, start=1):
        record = job.read()
        [flow_id] = record["prefect_runs"]
        runs.add(flow_id)
        assert record["status"] == "completed"
        for root in (
            request.model_root,
            request.horizon.model_root(drive, request.region) / "v3" / request.algorithm,
        ):
            model = read_model_run(root / job.model_id, "대기열")
            assert model.manifest["run_title"] == f"실험 {n}"
            assert model.manifest["training_settings"]["rounds"] == n
            assert ("month_of_year" in model.columns) == (n == 1)
            assert ("season" in model.columns) == (n == 2)
            assert "is_weekend" not in model.columns
    assert len(runs) == 2
    results = group_results(queue, request.model_root, "seoul", "compare")
    assert len(results) == 2
    assert [row.groups for row in results] == [("month",), ("season",)]
    for row in results:
        assert not row.issue and row.report["comparison_context"]["region"] == "seoul"
        assert row.columns and row.seconds is not None
    assert results[0].versions == results[1].versions
    assert joins == ["2024-05", "2024-06"]
