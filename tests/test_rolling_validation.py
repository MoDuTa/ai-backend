from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_workflow_comparison import group

from ai_backend.flows.rolling_validation import enqueue_rolling, plan_rolling
from ai_backend.flows.workflow_comparison import group_results
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_state import WorkflowRequest
from ai_backend.ui.workflow_comparison import comparison_rows


@pytest.fixture
def common(tmp_path, monkeypatch):
    versions = {}

    def coverage(folder, train, validation, policy):
        return SimpleNamespace(
            datasets={m: versions.get(m, m) for m in (*train, *validation)},
            automatic=("month",),
            check=lambda groups: None,
        )

    monkeypatch.setattr("ai_backend.training.feature_coverage.period_report", coverage)
    req = WorkflowRequest(
        str(tmp_path),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-09", "2024-10"),
        "2024-11",
        "2024-12",
        (),
        False,
        unified_revision=1,
        rounds=1,
    )
    return req, versions


def test_windows_and_registration(common, tmp_path):
    req, versions = common
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_rolling(queue.root, req, 3)
    assert [p.spec.request.months() for p in plans] == [
        (("2024-09", "2024-10"), ("2024-11", "2024-12")),
        (("2024-11", "2024-12"), ("2025-01", "2025-02")),
        (("2025-01", "2025-02"), ("2025-03", "2025-04")),
    ]
    assert all(p.spec.request.training_features == ("month",) for p in plans)
    with pytest.raises(ValueError):
        enqueue_rolling(queue, plans[:2])
    with pytest.raises(ValueError):
        enqueue_rolling(queue, (plans[0], plans[2], plans[1]))
    versions["2025-04"] = "changed"
    with pytest.raises(ValueError, match="판본"):
        enqueue_rolling(queue, plans)
    assert not queue.entries()
    versions.clear()
    entries = enqueue_rolling(queue, plans)
    assert [e.workflow_id for e in entries] == [p.job.id for p in plans]


def test_policy_and_missing_features(common, tmp_path):
    req, _ = common
    with pytest.raises(ValueError, match="튜닝"):
        plan_rolling(tmp_path, replace(req, tuning_trials=1), 2)
    with pytest.raises(ValueError, match="공통 피처 부족"):
        plan_rolling(tmp_path, replace(req, training_features=("season",)), 2)
    daejeon = replace(
        req,
        region="daejeon",
        features=(),
        unified_profile=None,
        pinned_policy=None,
        training=("2025-06",),
        start="2025-07",
        end="2025-08",
    )
    folds = plan_rolling(tmp_path, daejeon, 3)
    assert all(p.spec.request.training == ("2025-06",) for p in folds)
    assert folds[-1].spec.request.end == "2025-12"
    with pytest.raises(ValueError, match="4회차"):
        plan_rolling(tmp_path, daejeon, 4)


@pytest.mark.parametrize(("region", "moved"), [("seoul", 1), ("daejeon", 3)])
def test_group_recovers_after_process_exit(common, tmp_path, region, moved):
    import sqlite3
    import subprocess
    import sys
    from contextlib import closing

    from ai_backend.flows.workflow_queue import check_execution_order

    request, _ = common
    if region == "daejeon":
        request = replace(
            request, region=region, features=(), unified_profile=None, pinned_policy=None,
            training=("2025-06",), start="2025-07", end="2025-08",
        )
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_rolling(queue.root, request, 3)
    jobs = [plan.job for plan in plans]
    staging = jobs[0].root / ".group-test"
    for plan in plans:
        replace(plan, job=replace(plan.job, root=staging)).save()

    # 자식 프로세스만 종료해 ExitStack의 정상 예외 롤백을 거치지 않는다.
    child = """
import os
import sys
from pathlib import Path
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_state import WorkflowRecord
queue = WorkflowQueue(Path(sys.argv[1]))
stage = Path(sys.argv[2])
jobs = [WorkflowRecord(stage.parent, key) for key in sys.argv[4:]]
rename = Path.rename
def interrupt(source, target):
    result = rename(source, target)
    if source.name == jobs[int(sys.argv[3])-1].id:
        os._exit(82)
    return result
Path.rename = interrupt
queue.enqueue_many(jobs, staging=stage)
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(queue.root), str(staging), str(moved),
         *(job.id for job in jobs)],
        timeout=90, check=False,
    )
    assert result.returncode == 82
    assert sum(j.path.exists() for j in jobs) == moved
    assert not queue.entries()
    with pytest.raises(ValueError, match="등록이 중단"):
        check_execution_order(jobs[0], region)
    # 구버전은 버전 검사 없이 이 쿼리를 실행한다. 빈 결과를 주면 단독 실행된다.
    with (
        closing(sqlite3.connect(queue.path.as_uri() + "?mode=ro", uri=True)) as db,
        pytest.raises(sqlite3.OperationalError, match="no such table"),
    ):
        db.execute(
            "SELECT id, status FROM queue WHERE experiment_id=? "
            "AND status IN ('queued', 'running')", (jobs[0].experiment_id,)
        )
    assert jobs[0].read()["attempt"] == 0
    original = jobs[0].path.read_bytes()
    jobs[0].path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="명세가 변경"):
        queue.recover()
    assert not queue.entries()
    jobs[0].path.write_bytes(original)
    # 단순 조회는 미완료 그룹을 공개하지 않고, 명시한 복구만 전체 그룹을 등록한다.
    assert not WorkflowQueue(queue.root).entries()
    restarted = WorkflowQueue(queue.root, recover_groups=True)
    restarted.recover()
    entries = restarted.entries()
    assert [e.workflow_id for e in entries] == [j.id for j in jobs]
    assert all(e.group_id == plans[0].spec.group_id and e.status == "queued" for e in entries)
    assert all(j.path.is_file() for j in jobs)
    assert not staging.exists()
    with pytest.raises(FileExistsError):
        enqueue_rolling(restarted, plans)
    assert WorkflowQueue(queue.root).entries() == entries


def test_fold_mean_requires_complete_group(tmp_path):
    name = "cv03-" + "a" * 32
    queue, jobs = group(tmp_path, name=name)
    results = group_results(queue, tmp_path / "models", "seoul", name)
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert "1.3333" in note and "2.0000" in note
    assert all(r["rank"] == r["gain"] == "—" for r in rows)
    results[-1].report["period_issue"] = "incomplete"
    assert "2/3" in comparison_rows(results, "mae", jobs[0].id)[1]


def test_cached_panel_refresh_recovers_interrupted_group_without_running_row(
    common, tmp_path, monkeypatch
):
    from ai_backend.flows import workflow_state
    from ai_backend.ui.workflow_queue_panel import QueuePanel

    queue = WorkflowQueue(tmp_path / "jobs")
    panel = SimpleNamespace(root=queue.root, store=queue, job=SimpleNamespace(occupied=False))
    assert QueuePanel.read(panel) == ((), False, "")
    plans = plan_rolling(queue.root, common[0], 3)

    def interrupt(jobs):
        # 등록 잠금을 가진 CLI가 살아 있는 동안 화면은 대기하거나 개입하지 않는다.
        assert QueuePanel.read(panel) == ((), False, "")
        raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(workflow_state, "sleep", lambda _: pytest.fail("등록 잠금 대기"))
        patch.setattr(queue, "_register", interrupt)
        with pytest.raises(SystemExit):
            enqueue_rolling(queue, plans)

    assert not queue.entries()
    rows, pending, warning = QueuePanel.read(panel)
    assert not warning
    assert not pending
    assert [row.workflow_id for row in rows] == [plan.job.id for plan in plans]
    assert QueuePanel.read(panel) == (rows, False, "")
    assert not list(queue.root.glob(".group-*"))
