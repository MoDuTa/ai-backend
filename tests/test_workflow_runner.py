"""Prefect 진입부만 대체해 대기열 제어와 실제 워크플로우 상태 갱신을 검증한다."""

import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from ai_backend.flows import training_pipeline, workflow_queue, workflow_runner
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_runner import QueueResult, run_queue
from ai_backend.flows.workflow_state import (
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
)
from ai_backend.local_job import local_job


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME", str(tmp_path)
    )
    monkeypatch.setattr(training_pipeline, "use_configured_api", lambda: True)
    monkeypatch.setattr(
        training_pipeline, "training_workflow", lambda root, job_id: job_id
    )
    return WorkflowQueue(tmp_path / "jobs")


def make_job(queue, region="seoul"):
    request = WorkflowRequest(
        str(queue.root.parent),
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
    )
    return create_workflow(queue.root, request)


@pytest.mark.parametrize(("region", "attempt"), [("seoul", 0), ("daejeon", 1)])
def test_registration_timeout_after_claim_preserves_fifo(queue, monkeypatch, region, attempt):
    from ai_backend.flows import workflow_state

    first, second = make_job(queue, region), make_job(queue, region)
    if attempt:
        first.update(status="failed", attempt=attempt, error="이전 실패")
    original = queue.enqueue(first)
    registered, release = Event(), Event()
    register = queue._register

    def hold_registration(jobs):
        entries = register(jobs)
        registered.set()
        assert release.wait(10)
        return entries

    monkeypatch.setattr(queue, "_register", hold_registration)
    monkeypatch.setattr(workflow_state, "sleep", lambda _: None)
    def register_after_claim(_):
        nonlocal future
        assert queue.entries(status="running")[0].id == original.id
        future = pool.submit(queue.enqueue, second)
        assert registered.wait(5)

    future = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with pytest.raises(FileExistsError):
                run_queue(queue, stop_on_error=True, progress=register_after_claim)
        finally:
            release.set()
        waiting = future.result()

    assert queue.entries() == [original, waiting]
    assert first.read()["attempt"] == attempt
    assert queue.pending_outcome() is None
    with queue._transaction(write=False) as db:
        assert not db.execute("SELECT id FROM fail_fast").fetchall()
    executed = []

    def execute(root, job_id):
        executed.append(job_id)
        return job_id

    monkeypatch.setattr(training_pipeline, "training_workflow", execute)
    assert run_queue(queue) == QueueResult(2, 0, False)
    assert executed == [first.id, second.id]
    assert first.read()["attempt"] == attempt + 1


def test_unrelated_file_exists_before_start_is_still_a_failure(queue):
    queue.enqueue(make_job(queue))

    def fail(_):
        raise FileExistsError("다른 파일 오류")

    with pytest.raises(FileExistsError, match="다른 파일 오류"):
        run_queue(queue, progress=fail)
    assert queue.entries()[0].status == "failed"
    assert queue.pending_outcome().failed


def test_registration_timeout_keeps_job_queued_with_warning_callback(queue, monkeypatch):
    from ai_backend.flows import workflow_state

    job = make_job(queue)
    entry = queue.enqueue(job)
    warnings = []
    monkeypatch.setattr(workflow_state, "sleep", lambda _: None)
    with workflow_state.registration_lock(queue.root):
        with queue._transaction() as db:
            db.execute("INSERT INTO pending_groups VALUES ('seoul', '.group-busy', '{}')")
        assert queue.dashboard_entries(on_group_error=warnings.append) == (entry,)
        with pytest.raises(FileExistsError):
            run_queue(queue, on_group_error=warnings.append)
    assert not warnings
    assert queue.entries()[0].status == "queued"
    assert job.read()["attempt"] == 0
    assert queue.pending_outcome() is None
    # 잠금이 풀린 뒤에는 손상된 명세만 경고하고 정상 대기 작업을 실행한다.
    assert run_queue(queue, on_group_error=warnings.append).completed == 1
    assert len(warnings) == 1 and "서울 실험 그룹 복구 보류" in warnings[0]


@pytest.mark.parametrize("region, other", [("seoul", "daejeon"), ("daejeon", "seoul")])
def test_cli_acknowledges_and_runs_while_other_registration_is_busy(
    queue, monkeypatch, region, other
):
    from ai_backend.flows import workflow_state

    stopped, waiting = make_job(queue, region), make_job(queue, region)
    entry, _ = queue.enqueue_many([stopped, waiting])
    with queue.claim_next() as job:
        job.update(status="stopped", attempt=1)
    busy = make_job(queue, other)
    monkeypatch.setattr(workflow_state, "sleep", lambda _: pytest.fail("다른 지역 잠금 대기"))
    with workflow_state.registration_lock(busy.root):
        with queue._transaction() as db:
            db.execute("INSERT INTO pending_groups VALUES (?, '.group-busy', '{}')", (other,))
        monkeypatch.setattr(
            sys, "argv", ["runner", "--workflow-dir", str(queue.root), "--acknowledge", str(entry.id)]
        )
        workflow_runner.main()
    assert queue.pending_outcome() is None
    assert [row.status for row in queue.entries()] == ["stopped", "completed"]
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == other


def test_cancel_during_registration_wait_rechecks_next_region(queue, monkeypatch):
    from ai_backend.flows import workflow_state

    first, second = make_job(queue), make_job(queue, "daejeon")
    entry, waiting = queue.enqueue_many([first, second])
    original = workflow_queue.registration_lock
    roots = []

    def lock(root, *, wait=True):
        roots.append(root)
        if root == first.root:
            assert queue.cancel(entry.id)
        return original(root, wait=wait)

    monkeypatch.setattr(workflow_queue, "registration_lock", lock)
    monkeypatch.setattr(workflow_state, "sleep", lambda _: None)
    with (
        workflow_state.registration_lock(second.root),
        pytest.raises(FileExistsError),
        queue.claim_next(stop_on_error=True),
    ):
        pytest.fail("잠긴 지역의 작업 실행")
    assert roots == [first.root, second.root]
    assert queue.entries(status="queued") == [waiting]
    assert second.read()["attempt"] == 0
    with queue._transaction(write=False) as db:
        assert not db.execute("SELECT id FROM fail_fast").fetchall()


def test_registration_file_access_error_is_a_regional_warning(queue, monkeypatch):
    entry = queue.enqueue(make_job(queue))
    other = make_job(queue, "daejeon")
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES ('daejeon', '.group-denied', '{}')")
    original = Path.open

    def deny_registration(path, *args, **kwargs):
        if path == other.root / ".registration.lock":
            raise PermissionError("잠금 파일 접근 거부")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_registration)
    warnings = []
    assert queue.dashboard_entries(on_group_error=warnings.append) == (entry,)
    assert len(warnings) == 1 and "대전 실험 그룹 복구 보류" in warnings[0]
    assert "잠금 파일 접근 거부" in warnings[0]
    with pytest.raises(PermissionError, match="잠금 파일 접근 거부"):
        queue.recover()
    warnings.clear()
    assert run_queue(queue, on_group_error=warnings.append).completed == 1
    assert len(warnings) == 1 and "대전 실험 그룹 복구 보류" in warnings[0]
    assert queue.entries()[0].status == "completed"
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == "daejeon"


@pytest.mark.parametrize("region, other", [("seoul", "daejeon"), ("daejeon", "seoul")])
def test_default_queue_opens_for_local_operations_despite_other_damage(queue, region, other):
    entry = queue.enqueue(make_job(queue, region))
    damaged = make_job(queue, other)
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES (?, '.group-broken', '{}')", (other,))

    client = WorkflowQueue(queue.root)
    assert client.entries() == [entry]
    assert client.cancel(entry.id)
    new = client.enqueue(make_job(client, region))
    assert client.entries(status="queued") == [new]
    with pytest.raises(ValueError, match="등록 목록"):
        client.enqueue(damaged)
    with pytest.raises(ValueError, match="등록 목록"):
        client.recover()
    with client._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == other


def test_missing_group_root_warns_without_blocking_other_region(queue):
    queue.enqueue(make_job(queue))
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES ('daejeon', '.group-missing', '{}')")
    warnings = []
    assert run_queue(queue, on_group_error=warnings.append).completed == 1
    assert len(warnings) == 1 and "대전 실험 그룹 복구 보류" in warnings[0]


def test_fifo_includes_new_jobs_but_not_cancelled_jobs(queue, monkeypatch):
    first, second, late = make_job(queue), make_job(queue), make_job(queue, "daejeon")
    _, waiting = queue.enqueue_many([first, second])
    calls = []

    def flow(root, job_id):
        job = WorkflowRecord(Path(root), job_id)
        calls.append(job)
        assert job.active()
        assert [row.workflow_id for row in queue.entries(status="running")] == [job_id]
        if job == first:
            assert queue.cancel(waiting.id)
            queue.enqueue(late)
        else:
            assert not first.active()
            assert first.read()["status"] == "completed"
        return job_id

    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    assert run_queue(queue) == QueueResult(2, 0, False)
    assert calls == [first, late]
    assert run_queue(queue) == QueueResult(0, 0, False)
    assert [row.status for row in queue.entries()] == [
        "completed",
        "cancelled",
        "completed",
    ]


@pytest.mark.parametrize("stop_on_error", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_failure_policy_preserves_following_entry(
    queue, monkeypatch, stop_on_error, invalid
):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    if invalid:
        first.path.unlink()

    def flow(root, job_id):
        if job_id == first.id:
            raise ValueError("실험 오류")
        return job_id

    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    messages = []
    result = run_queue(queue, stop_on_error=stop_on_error, progress=messages.append)
    assert result == QueueResult(0 if stop_on_error else 1, 1, False)
    failed, other = queue.entries()
    assert failed.status == "failed" and failed.message
    assert any(first.id in msg and "실행 실패" in msg for msg in messages)
    assert other.status == ("queued" if stop_on_error else "completed")
    assert result.pending == (failed.id,)
    queue.acknowledge(result.pending)
    if stop_on_error:
        assert run_queue(queue) == QueueResult(1, 0, False)


def test_delayed_cli_stop_cannot_target_requeued_same_attempt(queue, monkeypatch):
    job = make_job(queue)
    old = queue.enqueue(job)
    # 등록 건만 실행 중으로 바뀌고 워크플로우 차수 증가 전에 소비자가 종료됐다.
    with pytest.raises(SystemExit), queue.claim_next():
        raise SystemExit
    original = WorkflowRecord.request_stop

    def delayed(record, *args, **kwargs):
        # CLI가 실행 중인 행을 읽은 뒤 상태 잠금을 기다리는 동안 재등록한다.
        restarted = WorkflowQueue(queue.root)
        restarted.recover()
        new = restarted.enqueue(job)
        assert new.id != old.id and new.queued_attempt == old.queued_attempt
        with restarted.claim_next() as active, active.execution_lock():
            active.update(status="running", attempt=new.queued_attempt + 1)
            accepted = original(record, *args, **kwargs)
            assert active.read()["status"] == "running"
            assert active.complete("ok")
            return accepted

    monkeypatch.setattr(WorkflowRecord, "request_stop", delayed)
    monkeypatch.setattr(sys, "argv", ["runner", "--workflow-dir", str(queue.root), "--stop-current"])
    with pytest.raises(SystemExit) as rejected:
        workflow_runner.main()
    assert rejected.value.code == 1
    assert [row.status for row in queue.entries()] == ["interrupted", "completed"]


def test_safe_stop_does_not_advance_or_retry_without_request(queue, monkeypatch):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    assert not queue.request_stop()

    def flow(root, job_id):
        if job_id == first.id and first.read()["attempt"] == 1:
            assert WorkflowQueue(queue.root).request_stop()
            first.boundary()
        return job_id

    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    result = run_queue(queue)
    assert result == QueueResult(0, 0, True)
    queue.acknowledge(result.pending)
    assert [row.status for row in queue.entries()] == ["stopped", "queued"]
    assert second.read()["attempt"] == 0
    assert not queue.request_stop()
    queue.enqueue(first)
    assert run_queue(queue) == QueueResult(2, 0, False)
    assert first.read()["attempt"] == 2


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("source", ["web", "cli"])
def test_stop_is_durable_before_json_update(queue, monkeypatch, region, source):
    job = make_job(queue, region)
    entry = queue.enqueue(job)
    write = WorkflowRecord.write

    def check_before_write(record, data):
        if data["status"] == "stopping":
            assert record.read()["status"] == "running"
            with queue._transaction(write=False) as db:
                assert db.execute("SELECT id FROM stop_requests").fetchone()[0] == entry.id
            assert queue.pending_outcome() is None
        write(record, data)

    def flow(root, job_id):
        assert job.read()["queue_entry_id"] == entry.id
        if source == "cli":
            assert queue.request_stop()
        else:
            assert WorkflowRecord(Path(root), job_id).request_stop(attempt=1)
        job.boundary()

    monkeypatch.setattr(WorkflowRecord, "write", check_before_write)
    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    result = run_queue(queue)
    assert result.stop_confirmed and result.pending == (entry.id,)


def test_busy_pc_rejects_before_claim(queue):
    row = queue.enqueue(make_job(queue))
    with local_job(), ThreadPoolExecutor() as pool, pytest.raises(FileExistsError):
        pool.submit(run_queue, queue).result(timeout=5)
    assert queue.entries() == [row]


def test_hard_interrupt_requires_explicit_recovery(queue, monkeypatch):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])

    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(training_pipeline, "training_workflow", crash)
    with pytest.raises(KeyboardInterrupt):
        run_queue(queue)
    queue.recover()
    assert [row.status for row in queue.entries()] == ["interrupted", "queued"]


def test_storage_error_does_not_start_next_job(queue, monkeypatch):
    queue.enqueue_many([make_job(queue), make_job(queue)])

    def unavailable(*args, **kwargs):
        raise OSError("상태 저장 불가")

    monkeypatch.setattr(queue, "_finish", unavailable)
    with pytest.raises(OSError, match="상태 저장 불가"):
        run_queue(queue)
    assert [row.status for row in queue.entries()] == ["running", "queued"]
    WorkflowQueue(queue.root).recover()
    assert [row.status for row in queue.entries()] == ["completed", "queued"]


@pytest.mark.parametrize("stop_on_error", [True, False])
@pytest.mark.parametrize("ui_first", [True, False])
def test_recovered_failure_is_counted_once_before_next_claim(queue, stop_on_error, ui_first):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status="failed", attempt=1, error="실험 실패")
        raise SystemExit
    if ui_first:
        WorkflowQueue(queue.root).recover()
    messages = []
    result = run_queue(WorkflowQueue(queue.root), stop_on_error=stop_on_error, progress=messages.append)
    assert result == QueueResult(0 if stop_on_error else 1, 1, False)
    assert first.id in messages[0] and "실험 실패" in messages[0]
    assert queue.entries()[1].status == ("queued" if stop_on_error else "completed")
    queue.acknowledge(result.pending)
    assert run_queue(queue, stop_on_error=True) == QueueResult(int(stop_on_error), 0, False)


@pytest.mark.parametrize("status", ["failed", "stopping", "stopped", "failed_after_stop"])
def test_second_crash_preserves_recovery_until_reported(queue, status):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    with pytest.raises(SystemExit), queue.claim_next() as job, job.execution_lock():
        job.update(status="running", attempt=1)
        if status != "failed":
            assert job.request_stop()
        if status == "stopped":
            job.finish_stop()
        elif status.startswith("failed"):
            job.update(status="failed", stop_requested=status == "failed_after_stop")
        raise SystemExit
    queue.recover()  # 화면이 먼저 복구한 뒤 실행기에서 결과를 읽는다.

    def interrupt(message):
        assert first.id in message
        raise KeyboardInterrupt

    fail_fast = status == "failed"
    with pytest.raises(KeyboardInterrupt):
        run_queue(WorkflowQueue(queue.root), stop_on_error=fail_fast, progress=interrupt)
    assert second.read()["attempt"] == 0
    result = run_queue(WorkflowQueue(queue.root), stop_on_error=fail_fast)
    assert result == QueueResult(0, int(status.startswith("failed")), not fail_fast)
    assert queue.entries()[1].status == "queued"
    queue.acknowledge(result.pending)
    assert run_queue(WorkflowQueue(queue.root), stop_on_error=True) == QueueResult(1, 0, False)


@pytest.mark.parametrize("status", ["stopping", "stopped"])
def test_cli_reports_stop_before_earlier_failure(queue, monkeypatch, capsys, status):
    failed, stopped, following = queue.enqueue_many([make_job(queue) for _ in range(3)])
    with queue.claim_next() as job:
        job.update(status="failed", attempt=1, error="이전 오류")
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status=status, attempt=1)
        raise SystemExit

    args = ["runner", "--workflow-dir", str(queue.root), "--stop-on-error"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as result:
        workflow_runner.main()
    assert result.value.code == 3
    report = capsys.readouterr().out
    assert ("정지 완료" if status == "stopped" else "종료 미확인") in report
    assert f"--acknowledge {stopped.id}" in report
    assert queue.entries(status="queued") == [following]

    # 정지 한 건을 확인해도 그 전에 발생한 일반 실패를 지우지 않는다.
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge", str(stopped.id)])
    with pytest.raises(SystemExit) as result:
        workflow_runner.main()
    assert result.value.code == 1
    assert f"--acknowledge {failed.id}" in capsys.readouterr().out
    assert queue.entries(status="queued") == [following]
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge", str(failed.id)])
    workflow_runner.main()
    assert queue.entries()[-1].status == "completed"


@pytest.mark.parametrize("boundary", [True, False])
def test_failed_stop_write_preserves_hold_on_restart(queue, monkeypatch, boundary):
    first, second = make_job(queue), make_job(queue)
    stopped, following = queue.enqueue_many([first, second])

    def stop(root, job_id):
        assert queue.request_stop()
        if boundary:
            first.boundary()
        return job_id

    def fail_write(self):
        raise OSError("정지 저장 오류")

    with monkeypatch.context() as patch:
        patch.setattr(training_pipeline, "training_workflow", stop)
        patch.setattr(WorkflowRecord, "finish_stop", fail_write)
        with pytest.raises(OSError, match="정지 저장 오류"):
            run_queue(queue)

    assert first.read()["status"] == "stopping"
    assert queue.entries()[0].message == "정지 저장 오류"
    for _ in range(2):
        result = run_queue(WorkflowQueue(queue.root))
        assert result == QueueResult(0, 1, True)
        assert result.halted and not result.stop_confirmed
        assert result.pending == (stopped.id,)
        assert queue.entries(status="queued") == [following]
    queue.acknowledge(result.pending)
    assert run_queue(queue) == QueueResult(1, 0, False)


@pytest.mark.parametrize("source", ["cli", "web", "no_stop"])
def test_reconcile_read_error_preserves_only_requested_stops(queue, monkeypatch, source):
    first, second = make_job(queue, "daejeon"), make_job(queue)
    entry, following = queue.enqueue_many([first, second])
    read = workflow_queue._inactive_record

    def unreadable(job):
        if job == first and first.read()["status"] in ("stopped", "failed"):
            raise OSError("종료 파일 읽기 오류")
        return read(job)

    def flow(root, job_id):
        if job_id == first.id:
            if source == "no_stop":
                raise ValueError("일반 실패")
            if source == "cli":
                assert queue.request_stop()
            else:
                assert first.request_stop(attempt=1)
            first.boundary()
        return job_id

    monkeypatch.setattr(workflow_queue, "_inactive_record", unreadable)
    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    result = run_queue(queue, stop_on_error=False)
    assert result.failed == 1 and not result.stop_confirmed
    assert queue.entries()[0].message == "종료 파일 읽기 오류"
    if source == "no_stop":
        assert not result.stopped and result.completed == 1
        return
    assert result.stopped and result.halted and result.pending == (entry.id,)
    assert run_queue(WorkflowQueue(queue.root)).stopped
    assert queue.entries(status="queued") == [following]
    assert second.read()["attempt"] == 0
    queue.acknowledge(result.pending)
    assert run_queue(queue) == QueueResult(1, 0, False)


@pytest.mark.parametrize("failure", ["crash", "publish", "complete"])
def test_stop_survives_interruption_between_database_and_json(queue, monkeypatch, failure):
    first, second = make_job(queue), make_job(queue)
    entry, following = queue.enqueue_many([first, second])
    write = WorkflowRecord.write

    def fail_json(record, data):
        if data["status"] == "stopping":
            if failure == "crash":
                raise KeyboardInterrupt
            raise OSError("정지 JSON 쓰기 오류")
        write(record, data)

    def flow(root, job_id):
        if failure == "crash":
            queue.request_stop()
            pytest.fail("정지 기록 도중 실행기가 종료돼야 합니다.")
        with pytest.raises(OSError, match="정지 JSON"):
            queue.request_stop()
        assert first.read()["status"] == "running" and first.stopping()
        if failure == "publish":
            first.begin_publish()
            pytest.fail("정지한 실험의 게시를 시작했습니다.")
        return job_id

    with monkeypatch.context() as patch:
        patch.setattr(WorkflowRecord, "write", fail_json)
        patch.setattr(training_pipeline, "training_workflow", flow)
        if failure == "crash":
            with pytest.raises(KeyboardInterrupt):
                run_queue(queue)
        else:
            assert run_queue(queue).stop_confirmed
    result = run_queue(WorkflowQueue(queue.root))
    assert result.stopped and result.stop_confirmed == (failure != "crash")
    assert result.pending == (entry.id,)
    assert queue.entries(status="queued") == [following]
    queue.acknowledge(result.pending)
    assert run_queue(queue) == QueueResult(1, 0, False)


def test_stop_notification_failure_rolls_back_request_deletion(queue, monkeypatch):
    first, second = make_job(queue), make_job(queue)
    entry, following = queue.enqueue_many([first, second])

    def flow(root, job_id):
        assert first.request_stop()
        first.boundary()

    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    with queue._transaction() as db:
        db.execute(
            "CREATE TRIGGER reject_stop BEFORE INSERT ON recovered_stops "
            "BEGIN SELECT RAISE(ABORT, 'test rollback'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="test rollback"):
        run_queue(queue)
    with queue._transaction() as db:
        assert db.execute("SELECT id FROM stop_requests").fetchone()[0] == entry.id
        db.execute("DROP TRIGGER reject_stop")
    assert run_queue(WorkflowQueue(queue.root)).stop_confirmed
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT id FROM stop_requests").fetchone() is None
    assert queue.entries(status="queued") == [following]


def test_cli_stops_after_recovering_an_accepted_stop(queue, monkeypatch, capsys):
    queue.enqueue_many([make_job(queue), make_job(queue)])
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status="stopping", attempt=1)
        raise SystemExit
    monkeypatch.setattr(sys, "argv", ["runner", "--workflow-dir", str(queue.root)])
    with pytest.raises(SystemExit) as stopped:
        workflow_runner.main()
    assert stopped.value.code == 3
    assert "정지 요청 · 종료 미확인" in capsys.readouterr().out
    assert [r.status for r in queue.entries()] == ["interrupted", "queued"]


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_cli_cannot_jump_queue_but_can_resume_after_cancellation(
    queue, monkeypatch, capsys, region
):
    first, second = make_job(queue), make_job(queue, region)
    rows = queue.enqueue_many([first, second])
    monkeypatch.setattr(
        sys, "argv",
        ["workflow", "--workflow-dir", str(queue.root), "--region", region, "--resume", second.id],
    )
    with pytest.raises(SystemExit) as blocked:
        training_pipeline.main()
    assert blocked.value.code == 1 and "대기열에 등록" in capsys.readouterr().err
    assert second.read()["attempt"] == 0 and queue.entries() == rows
    # 이미 열린 웹 화면이 등록 전의 선택을 갖고 있어도 같은 검사로 막는다.
    with pytest.raises(ValueError, match="대기열에 등록"):
        training_pipeline.execute_workflow(second)
    assert queue.cancel(rows[1].id)
    training_pipeline.main()
    assert second.read()["status"] == "completed"
    assert first.read()["attempt"] == 0
    assert run_queue(queue) == QueueResult(1, 0, False)


def test_claim_only_authorizes_its_own_execution(queue):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    with queue.claim_next() as selected:
        assert first == selected
        with pytest.raises(ValueError, match="대기열에 등록"):
            training_pipeline.execute_workflow(first)
        with pytest.raises(ValueError, match="대기열에 등록"):
            training_pipeline.execute_workflow(second)
        assert training_pipeline.execute_workflow(selected) == first.id
    assert run_queue(queue) == QueueResult(1, 0, False)


def test_unreadable_queue_cannot_be_bypassed(tmp_path, monkeypatch, capsys):
    root = tmp_path / "jobs"
    job = make_job(WorkflowQueue(root))
    (root / "queue.sqlite3").write_bytes(b"broken test database")
    with pytest.raises(ValueError, match="대기열 상태") as error:
        training_pipeline.execute_workflow(job)
    assert "queue.sqlite3를 삭제하지 마세요" in str(error.value)
    assert job.read()["attempt"] == 0
    monkeypatch.setattr(sys, "argv", ["runner", "--workflow-dir", str(root)])
    with pytest.raises(SystemExit) as rejected:
        workflow_runner.main()
    assert rejected.value.code == 1
    assert "대기열 DB 복구" in capsys.readouterr().err
    assert (root / "queue.sqlite3").read_bytes() == b"broken test database"


def test_recovered_db_preserves_queue_ownership_and_single_resume(queue):
    registered, direct = make_job(queue), make_job(queue)
    entry = queue.enqueue(registered)
    direct.update(status="interrupted", attempt=1)
    backup = queue.path.read_bytes()
    queue.path.write_bytes(b"broken test database")
    with pytest.raises(ValueError, match="대기열 DB 복구"):
        training_pipeline.execute_workflow(direct)
    assert direct.read()["attempt"] == 1

    queue.path.write_bytes(backup)
    with pytest.raises(ValueError, match="대기열에 등록"):
        training_pipeline.execute_workflow(registered)
    assert training_pipeline.execute_workflow(direct) == direct.id
    assert direct.read()["attempt"] == 2
    assert queue.entries() == [entry]


def test_cli_enqueue_drain_and_resume(queue, monkeypatch, capsys):
    args = ["workflow", "--workflow-dir", str(queue.root)]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--enqueue",
            "--drive-root",
            str(queue.root.parent),
            "--train-months",
            "2025-05",
            "--validation-start",
            "2025-06",
            "--validation-end",
            "2025-06",
            "--run-title",
            "실험",
        ],
    )
    training_pipeline.main()
    [row] = queue.entries()
    assert row.status == "queued"
    assert "대기열 등록" in capsys.readouterr().out

    def stop(root, job_id):
        monkeypatch.setattr(sys, "argv", [*args, "--stop-current"])
        workflow_runner.main()
        WorkflowRecord(Path(root), job_id).boundary()

    monkeypatch.setattr(sys, "argv", args)
    with monkeypatch.context() as patch:
        patch.setattr(training_pipeline, "training_workflow", stop)
        with pytest.raises(SystemExit) as stopped:
            workflow_runner.main()
        assert stopped.value.code == 3
    monkeypatch.setattr(sys, "argv", [*args, "--resume", row.workflow_id, "--enqueue"])
    training_pipeline.main()
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge", str(row.id)])
    workflow_runner.main()
    assert [row.status for row in queue.entries()] == ["stopped", "completed"]
    assert "완료 1건" in capsys.readouterr().out


@pytest.mark.parametrize("stop", [False, True])
def test_crash_after_normal_finish_preserves_halt(queue, monkeypatch, stop):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    finish = queue._finish

    def after_commit(*args, **kwargs):
        finish(*args, **kwargs)
        raise KeyboardInterrupt

    def flow(*args):
        if stop:
            assert queue.request_stop()
            first.boundary()
        raise ValueError("실패")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "_finish", after_commit)
        patch.setattr(training_pipeline, "training_workflow", flow)
        with pytest.raises(KeyboardInterrupt):
            run_queue(queue, stop_on_error=True)
    # Python 호출자가 결과를 전달하기 전에 종료해도 다음 소비자는 같은 중단을 받는다.
    result = run_queue(WorkflowQueue(queue.root))
    assert result == QueueResult(0, int(not stop), stop)
    repeated = run_queue(WorkflowQueue(queue.root))
    assert repeated == result
    assert repeated.pending == result.pending == (queue.entries()[0].id,)
    queue.acknowledge(repeated.pending)
    assert second.read()["attempt"] == 0
    assert run_queue(queue) == QueueResult(1, 0, False)


def test_python_pending_failure_survives_return_until_confirmed(queue):
    job = make_job(queue)
    row = queue.enqueue(job)
    job.path.unlink()
    result = run_queue(queue)
    assert result.pending == (row.id,) and not result.halted
    restarted = WorkflowQueue(queue.root)
    assert run_queue(restarted).pending == result.pending
    restarted.acknowledge(result.pending)
    assert run_queue(restarted) == QueueResult(0, 0, False)


def test_cli_halt_requires_the_reported_id_even_after_restart(queue, monkeypatch, capsys):
    first, second = make_job(queue), make_job(queue)
    row, _ = queue.enqueue_many([first, second])
    first.path.unlink()
    args = ["runner", "--workflow-dir", str(queue.root)]
    for extra in (["--stop-on-error"], [], ["--acknowledge", str(row.id + 1)]):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit) as exc:
            workflow_runner.main()
        assert exc.value.code == 1 and second.read()["attempt"] == 0
    assert f"--acknowledge {row.id}" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge", str(row.id)])
    workflow_runner.main()
    assert second.read()["attempt"] == 1


def test_cli_exit_code_on_failure(queue, monkeypatch):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])
    first.path.unlink()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--workflow-dir",
            str(queue.root),
            "--stop-on-error",
        ],
    )
    with pytest.raises(SystemExit) as error:
        workflow_runner.main()
    assert error.value.code == 1
    assert queue.entries()[1].status == "queued"


def test_failure_after_accepted_stop_keeps_error_without_advancing(queue, monkeypatch):
    first, second = make_job(queue), make_job(queue)
    queue.enqueue_many([first, second])

    def fail_during_stop(root, job_id):
        assert queue.request_stop()
        raise PermissionError("게시 권한 없음")

    monkeypatch.setattr(training_pipeline, "training_workflow", fail_during_stop)
    assert run_queue(queue) == QueueResult(0, 1, True)
    assert first.read()["error"] == "게시 권한 없음"
    assert [entry.status for entry in queue.entries()] == ["failed", "queued"]
    assert second.read()["attempt"] == 0


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_cli_stop_ignores_damaged_unrelated_group(queue, monkeypatch, region):
    job = make_job(queue, region)
    entry = queue.enqueue(job)
    other = "daejeon" if region == "seoul" else "seoul"
    make_job(queue, other)  # 다른 지역의 등록 잠금 경로도 실제로 존재한다.

    def flow(root, job_id):
        with queue._transaction() as db:
            db.execute("INSERT INTO pending_groups VALUES (?, '.group-broken', '{}')", (other,))
        with pytest.raises(ValueError, match="등록 목록"):
            WorkflowQueue(queue.root, recover_groups=True)
        monkeypatch.setattr(
            sys, "argv", ["runner", "--workflow-dir", str(queue.root), "--stop-current"]
        )
        workflow_runner.main()
        job.boundary()

    monkeypatch.setattr(training_pipeline, "training_workflow", flow)
    result = run_queue(queue)
    assert result.stop_confirmed and result.pending == (entry.id,)
    assert queue.entries()[0].status == "stopped"
    assert queue.pending_outcome().entry_id == entry.id
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == other


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_cli_reports_and_acknowledges_stop_despite_other_broken_group(
    queue, monkeypatch, capsys, region
):
    first, next_job = make_job(queue, region), make_job(queue, region)
    entry, _ = queue.enqueue_many([first, next_job])
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status="stopped", attempt=1)
        raise SystemExit
    other = "daejeon" if region == "seoul" else "seoul"
    make_job(queue, other)
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES (?, '.group-broken', '{}')", (other,))

    args = ["runner", "--workflow-dir", str(queue.root)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as stopped:
        workflow_runner.main()
    assert stopped.value.code == 3
    assert f"--acknowledge {entry.id}" in capsys.readouterr().out
    assert queue.pending_outcome().entry_id == entry.id
    assert next_job.read()["attempt"] == 0

    monkeypatch.setattr(sys, "argv", [*args, "--acknowledge", str(entry.id)])
    workflow_runner.main()
    assert capsys.readouterr().out.count("실험 그룹 복구 보류") == 1
    assert queue.pending_outcome() is None
    assert [row.status for row in queue.entries()] == ["stopped", "completed"]
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == other
