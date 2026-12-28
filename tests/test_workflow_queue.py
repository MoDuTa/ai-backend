"""실제 Drive와 학습 서버 없이 로컬 대기열의 수명·동시성·재개를 확인한다."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from ai_backend.flows.workflow_queue import (
    RecoveredOutcome,
    WorkflowQueue,
    check_execution_order,
)
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.preprocessing.output_lock import output_lock


@pytest.fixture
def root(tmp_path):
    return tmp_path / "로컬 워크플로우"


@pytest.fixture
def make_job(root, tmp_path):
    def make(region="seoul", group="group-1", *, directory=root):
        return create_workflow(
            directory,
            WorkflowRequest(
                str(tmp_path),
                "sets",
                "models",
                "tracking",
                ("2025-06",),
                "2025-07",
                "2025-07",
                (),
                False,
                rounds=1,
                region=region,
                operator_id="test-user",
                max_minutes=120,
            ),
            title="실험 비교",
            group_id=group,
        )

    return make


def test_dashboard_keeps_all_active_and_only_recent_finished(root, make_job):
    queue = WorkflowQueue(root)
    rows = queue.enqueue_many([make_job() for _ in range(12)])
    for row in rows[2:]:
        assert queue.cancel(row.id)
    with queue.claim_next() as job:
        shown = queue.dashboard_entries()
        assert [r.status for r in shown] == ["running", "queued"] + ["cancelled"] * 8
        assert [r.id for r in shown] == [1, 2, *range(12, 4, -1)]
        assert job.complete("ok")


def test_persistent_fifo_across_regions_and_filters(root, make_job):
    first, second, third = make_job(), make_job("daejeon"), make_job(group="other")
    saved = WorkflowQueue(root).enqueue_many([first, second, third])
    queue = WorkflowQueue(root)
    assert queue.entries() == saved
    assert queue.entries(region="daejeon") == saved[1:2]
    assert queue.entries(region="seoul", group_id="group-1") == saved[:1]
    assert saved[1].title == "실험 비교"
    assert saved[1].operator_id == "test-user"
    assert saved[1].experiment_id == second.experiment_id
    assert queue.cancel(saved[-1].id)
    assert not queue.cancel(saved[-1].id)
    for job in (first, second):
        with WorkflowQueue(root).claim_next() as selected:
            assert selected == job
            assert job.complete("result")
    with queue.claim_next() as empty:
        assert empty is None
    rows = queue.entries()
    assert [r.status for r in rows] == ["completed", "completed", "cancelled"]
    assert all(r.finished_at for r in rows)
    assert rows[0].started_at and not rows[-1].started_at
    with pytest.raises(ValueError, match="완료"):
        queue.enqueue(first)


def test_batch_duplicate_rolls_back_and_parent_must_match(root, make_job, tmp_path):
    queue = WorkflowQueue(root)
    first, other = make_job(), make_job()
    original = queue.enqueue(first)
    with pytest.raises(ValueError, match="이미"):
        queue.enqueue_many([other, first])
    assert queue.entries() == [original]
    with pytest.raises(ValueError, match="저장 경로"):
        queue.enqueue(make_job(directory=tmp_path / "other"))
    assert queue.entries() == [original]


def test_concurrent_submit_only_once(root, make_job):
    job = make_job()
    ready = Barrier(2)

    def submit():
        ready.wait(timeout=5)
        try:
            return WorkflowQueue(root).enqueue(job).status
        except ValueError as exc:
            assert "이미" in str(exc)
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: submit(), range(2)))
    assert sorted(results) == ["duplicate", "queued"]
    assert len(WorkflowQueue(root).entries()) == 1


def test_single_consumer_without_holding_sqlite_during_training(root, make_job):
    queue = WorkflowQueue(root)
    first, second = make_job(), make_job("daejeon")
    entry = queue.enqueue(first)

    def another_client():
        client = WorkflowQueue(root)
        assert client.entries()[0].status == "running"
        assert not client.cancel(entry.id)
        with pytest.raises(FileExistsError):
            client.recover()
        with pytest.raises(FileExistsError), client.claim_next():
            pytest.fail("두 번째 실행권이 발급됐습니다.")
        with pytest.raises(ValueError, match="이미"):
            client.enqueue(first)
        return client.enqueue(second)

    with queue.claim_next() as selected:
        assert selected == first
        with ThreadPoolExecutor() as pool:
            next_entry = pool.submit(another_client).result(timeout=10)
        first.update(status="stopped", attempt=1)
    assert queue.entries(status="queued") == [next_entry]
    retry = queue.enqueue(first)
    assert retry.id > next_entry.id and retry.experiment_id == entry.experiment_id
    assert queue.entries()[0].status == "stopped"
    assert queue.cancel(next_entry.id)
    queue.acknowledge((entry.id,))
    with queue.claim_next() as selected:
        assert selected == first
        selected.complete("result")
    assert [r.status for r in queue.entries()] == ["stopped", "cancelled", "completed"]


def test_execution_error_preserves_next_job_and_original_exception(root, make_job):
    queue = WorkflowQueue(root)
    failed, next_job = make_job(), make_job()
    queue.enqueue_many([failed, next_job])
    with pytest.raises(RuntimeError, match="학습 오류"), queue.claim_next() as job:
        assert job == failed
        raise RuntimeError("학습 오류")
    assert queue.entries()[0].message == "학습 오류"
    assert queue.entries()[0].status == "failed"
    with queue.claim_next() as job:
        assert job == next_job
        job.complete("ok")


@pytest.mark.parametrize(
    ("workflow_status", "expected"),
    [
        ("pending", "interrupted"),
        ("running", "interrupted"),
        ("stopping", "interrupted"),
        ("completed", "completed"),
        ("failed", "failed"),
        ("stopped", "stopped"),
    ],
)
def test_recover_after_consumer_disappears(root, make_job, workflow_status, expected):
    queue = WorkflowQueue(root)
    job, second = make_job(), make_job()
    queue.enqueue_many([job, second])
    # 최종 DB 갱신 전에 프로세스가 종료된 시점의 파일 상태를 재현한다.
    with pytest.raises(SystemExit), queue.claim_next() as selected:
        assert selected == job
        job.update(status=workflow_status, attempt=int(workflow_status != "pending"))
        raise SystemExit
    restarted = WorkflowQueue(root)
    restarted.recover()
    restarted.recover()
    assert [r.status for r in restarted.entries()] == [expected, "queued"]
    assert job.read()["status"] == workflow_status
    if workflow_status in ("stopping", "stopped"):
        with pytest.raises(RecoveredOutcome) as held, restarted.claim_next():
            pytest.fail("정지 미확인 상태에서 다음 실험을 시작했습니다.")
        assert held.value.stop_confirmed == (workflow_status == "stopped")
        assert restarted.entries()[1].status == "queued"
        restarted.acknowledge((held.value.entry_id,))
    with restarted.claim_next() as selected:
        assert selected == second
        selected.complete("done")


def test_direct_claim_cannot_skip_stop_behind_nonblocking_failure(root, make_job):
    queue = WorkflowQueue(root)
    failed, stopped, following = queue.enqueue_many([make_job(), make_job(), make_job()])
    with queue.claim_next() as job:
        job.update(status="failed", attempt=1)
    with queue.claim_next() as job:
        job.update(status="stopped", attempt=1)
    assert queue.pending_outcome().entry_id == stopped.id
    with pytest.raises(RecoveredOutcome) as held, queue.claim_next(after=following.id):
        pytest.fail("정지를 건너뛰었습니다.")
    assert held.value.entry_id == stopped.id
    assert queue.entries(status="queued") == [following]
    queue.acknowledge((stopped.id,))
    assert queue.pending_outcome().entry_id == failed.id


def test_recover_does_not_interrupt_an_active_workflow(root, make_job):
    queue = WorkflowQueue(root)
    job = make_job()
    queue.enqueue(job)
    with pytest.raises(SystemExit), queue.claim_next():
        raise SystemExit
    with job.execution_lock():
        job.update(status="running", attempt=1)
        with pytest.raises(BlockingIOError):
            queue.recover()
        assert queue.entries()[0].status == "running"
    queue.recover()
    assert queue.entries()[0].status == "interrupted"


def test_corrupt_missing_and_modified_requests_do_not_block_next(root, make_job):
    queue = WorkflowQueue(root)
    missing, bad, changed, finished, valid = [make_job() for _ in range(5)]
    queue.enqueue_many([missing, bad, changed, finished, valid])
    missing.path.unlink()
    bad.path.write_text("{", encoding="utf-8")
    changed.update(request={**changed.read()["request"], "algorithm": "catboost"})
    finished.complete("already trained")
    with queue.claim_next() as selected:
        assert selected == valid
        selected.complete("ok")
    rows = queue.entries()
    assert [r.status for r in rows] == ["failed"] * 3 + ["completed"] * 2
    assert "명세" in rows[2].message


def test_unknown_database_version_remains_untouched(root, make_job):
    queue = WorkflowQueue(root)
    saved = queue.enqueue(make_job())
    db = sqlite3.connect(queue.path)
    try:
        db.execute("PRAGMA user_version=42")
        with pytest.raises(ValueError, match="버전"):
            WorkflowQueue(root)
        assert db.execute("PRAGMA user_version").fetchone()[0] == 42
        assert db.execute("SELECT id FROM queue_entries").fetchone()[0] == saved.id
    finally:
        db.close()


def test_manual_attempt_after_enqueue_is_not_automatically_retried(root, make_job):
    queue = WorkflowQueue(root)
    manual, second = make_job(), make_job()
    queue.enqueue_many([manual, second])
    with manual.execution_lock():
        manual.update(status="running", attempt=1)
        with pytest.raises(BlockingIOError), queue.claim_next():
            pytest.fail("수동 학습과 겹쳐 실행됐습니다.")
    manual.update(status="failed", error="수동 실행 실패")
    with queue.claim_next() as selected:
        assert selected == second
        selected.complete("result")
    assert queue.entries()[0].message == "수동 실행 실패"
    queue.enqueue(manual)
    with pytest.raises(SystemExit), queue.claim_next() as selected:
        assert selected == manual
        raise SystemExit
    queue.recover()
    assert queue.entries()[-1].status == "interrupted"


def test_queue_reflects_workflow_stop_and_resume(root, make_job, monkeypatch):
    from ai_backend.flows import training_pipeline as pipeline

    queue = WorkflowQueue(root)
    job = make_job()
    monkeypatch.setattr(pipeline, "use_configured_api", lambda: True)

    def flow(workflow_root, workflow_id):
        assert workflow_id == job.id
        if job.read()["attempt"] == 1:
            assert job.request_stop(attempt=1)
            job.boundary()
        return "model"

    monkeypatch.setattr(pipeline, "training_workflow", flow)
    for status in ("stopped", "completed"):
        entry = queue.enqueue(job)
        with queue.claim_next() as selected:
            pipeline.execute_workflow(selected)
        assert queue.entries()[-1].status == job.read()["status"] == status
        if status == "stopped":
            queue.acknowledge((entry.id,))
    assert job.read()["attempt"] == 2


def test_upgrade_preserves_fifo_and_stop_records_and_rejects_old_clients(root, make_job):
    queue = WorkflowQueue(root)
    first, second = make_job(), make_job("daejeon")
    saved = queue.enqueue_many([first, second])
    with closing(sqlite3.connect(queue.path)) as db, db:
        db.execute("ALTER TABLE queue_entries RENAME TO queue")
        db.execute("PRAGMA user_version = 1")
        db.execute("DROP TABLE pending_groups")
        db.execute("INSERT INTO recovered_stops VALUES (?)", (saved[0].id,))

    with pytest.raises(ValueError, match="대기열에 등록"):
        check_execution_order(first, "seoul")
    with output_lock(queue._lock), pytest.raises(BlockingIOError, match="기존 대기열"):
        WorkflowQueue(root)
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM queue").fetchone() == (2,)

    upgraded = WorkflowQueue(root)
    assert upgraded.entries() == saved
    assert upgraded.pending_outcome().entry_id == saved[0].id
    assert upgraded.enqueue(make_job()).id == saved[-1].id + 1
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            db.execute("SELECT id, status FROM queue WHERE experiment_id=?", (first.experiment_id,))
