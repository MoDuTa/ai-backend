"""Contract tests for execution ownership and stop serialization."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Barrier, Lock

import pytest

from ai_backend.training.tuning_control import TuningControl, read_stop, request_stop


@dataclass(frozen=True)
class Key:
    region: str = "seoul"
    study_id: str = "demo"
    execution_id: str = "first"
    attempt: int = 1
    study_uuid: str | None = None


class RuntimeStub:
    """Only test code supplies lifecycle changes. Use real SQLite locking."""

    def __init__(self, path=None):
        self.path = path
        self.lock = Lock()
        self.memory = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if path is None
            else None
        )
        self.current = Key()
        self.rollback = False

    @contextmanager
    def transaction(self, *, write=True):
        assert self.lock.acquire(timeout=3), "nested runtime transaction"
        try:
            db = self.memory or sqlite3.connect(self.path, timeout=0.1)
            try:
                db.row_factory = sqlite3.Row
                with db:
                    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    yield db
                    if self.rollback:
                        raise OSError("rollback")
            finally:
                if not self.memory:
                    db.close()
        finally:
            self.lock.release()

    def active(self, db=None):
        return self.current

    def ready(self, key, study_uuid):
        assert key == self.current
        self.current = replace(key, study_uuid=study_uuid)
        return self.current


@pytest.mark.parametrize("memory", [True, False])
def test_request_survives_ready_and_retry_but_not_resume(tmp_path, memory):
    runtime = RuntimeStub(None if memory else tmp_path / "runtime.sqlite3")
    key = runtime.current
    assert read_stop(runtime, key) is None
    with pytest.raises(ValueError):
        request_stop(runtime, key)  # no opt-in, e.g. a workflow
    control = TuningControl(runtime, key)
    with pytest.raises(ValueError):
        control.boundary(None)
    first = request_stop(runtime, key)
    assert first == request_stop(runtime, key)
    ready = runtime.ready(key, "persistent")
    with pytest.raises(ValueError):
        request_stop(runtime, key)
    assert request_stop(runtime, ready).requested_at == first.requested_at
    control.bind("demo", "persistent")
    with runtime.transaction() as db:
        db.execute("CREATE TABLE progress(seq INTEGER)")
        db.execute("INSERT INTO progress VALUES(42)")
    assert read_stop(runtime, ready).study_uuid == "persistent"
    runtime.current = replace(key, attempt=2)
    retry = TuningControl(runtime, runtime.current)
    with pytest.raises(ValueError):
        control.close()
    with pytest.raises(ValueError):
        request_stop(runtime, ready)
    runtime.ready(runtime.current, "persistent")
    retry.bind("demo", "persistent")
    assert not retry.boundary(None)
    state = request_stop(runtime, runtime.current)
    assert state == retry.state
    assert state.requested_attempt == 1 and state.acknowledged_attempt == 2
    retry.close()
    with pytest.raises(ValueError):
        request_stop(runtime, runtime.current)
    runtime.current = replace(key, attempt=3)
    third = TuningControl(runtime, runtime.current)
    runtime.ready(runtime.current, "persistent")
    third.bind("demo", "persistent")
    assert not third.boundary(None)
    assert third.state.acknowledged_at == state.acknowledged_at
    third.close()
    runtime.current = replace(key, execution_id="resume")
    resumed = TuningControl(runtime, runtime.current)
    runtime.ready(runtime.current, "persistent")
    resumed.bind("demo", "persistent")
    assert resumed.boundary(None)
    assert resumed.state.requested_at is None


def test_uuid_cannot_be_reassigned():
    runtime = RuntimeStub()
    TuningControl(runtime, runtime.current)
    request_stop(runtime, runtime.ready(runtime.current, "old"))
    runtime.current = Key(attempt=2)
    control = TuningControl(runtime, runtime.current)
    runtime.ready(runtime.current, "other")
    with pytest.raises(ValueError):
        control.bind("demo", "other")
    with pytest.raises(ValueError):
        request_stop(runtime, runtime.current)


def test_only_current_local_key_can_request():
    runtime = RuntimeStub()
    key = runtime.current
    TuningControl(runtime, key)
    for stale in (
        replace(key, region="daejeon"),
        replace(key, study_id="another"),
        replace(key, execution_id="old"),
        replace(key, attempt=2),
        replace(key, study_uuid="old"),
    ):
        with pytest.raises(ValueError):
            request_stop(runtime, stale)
    runtime.current = None  # inactive or PID verification failed
    with pytest.raises(ValueError):
        request_stop(runtime, key)
    assert read_stop(runtime, key).requested_at is None


def test_lock_failure_and_rollback_are_not_success(tmp_path):
    path = tmp_path / "runtime.sqlite3"
    runtime, other = RuntimeStub(path), RuntimeStub(path)
    key = runtime.current = other.current = Key(study_uuid="id")
    control = TuningControl(runtime, key)
    with other.transaction():
        with pytest.raises(sqlite3.OperationalError):
            request_stop(runtime, key)
        with pytest.raises(sqlite3.OperationalError):
            control.boundary(None)
    runtime.rollback = True
    with pytest.raises(OSError):
        request_stop(runtime, key)
    runtime.rollback = False
    assert read_stop(runtime, key).requested_at is None
    request_stop(other, key)
    runtime.rollback = True
    with pytest.raises(OSError):
        control.close()
    assert not control.state.closed and not read_stop(other, key).stop_acknowledged
    runtime.rollback = False
    control.close()
    assert control.state.stop_acknowledged


@pytest.mark.parametrize("close", [True, False])
def test_two_browsers_race_with_writer(tmp_path, close):
    path = tmp_path / "runtime.sqlite3"
    runtime = RuntimeStub(path)
    key = runtime.current = Key(study_uuid="id")
    control = TuningControl(runtime, key)
    barrier = Barrier(3, timeout=5)

    def click():
        browser = RuntimeStub(path)
        browser.current = key
        barrier.wait()
        try:
            return request_stop(browser, key)
        except ValueError:
            assert close
            return None

    with ThreadPoolExecutor(2) as pool:
        clicks = [pool.submit(click) for _ in range(2)]
        barrier.wait()
        granted = control.boundary(5, close=close)
        accepted = [state for f in clicks if (state := f.result())]
    assert len({s.requested_at for s in accepted}) <= 1
    if close:
        assert not granted
        assert control.state.stop_acknowledged == bool(accepted)
    else:
        assert len(accepted) == 2
        assert granted != control.state.stop_acknowledged
        if granted:
            assert not control.boundary(6)
        control.close()
        assert control.state.stop_acknowledged
    assert control.state.last_trial == (6 if granted else 5)


def test_recheck_after_lost_commit_response_preserves_first_request():
    class LostResponse(RuntimeStub):
        lost = False

        @contextmanager
        def transaction(self, *, write=True):
            with super().transaction(write=write) as db:
                yield db
            if write and self.lost:
                self.lost = False
                raise OSError("commit result lost")

    runtime = LostResponse()
    key = runtime.current
    TuningControl(runtime, key)
    runtime.lost = True
    first = request_stop(runtime, key)
    assert first.requested_at is not None
    assert request_stop(runtime, key) == first == read_stop(runtime, key)


@pytest.mark.parametrize("close", [True, False])
def test_busy_writer_rechecks_stop_before_grant_or_close(tmp_path, close):
    from threading import Event

    busy, released = Event(), Event()

    class Contended(RuntimeStub):
        @contextmanager
        def transaction(self, *, write=True):
            try:
                with super().transaction(write=write) as db:
                    yield db
            except sqlite3.OperationalError as error:
                assert error.sqlite_errorcode == sqlite3.SQLITE_BUSY
                busy.set()
                assert released.wait(5)
                raise

    path = tmp_path / "runtime.sqlite3"
    runtime, other = Contended(path), RuntimeStub(path)
    key = runtime.current = other.current = Key(study_uuid="id")
    control = TuningControl(runtime, key)
    with ThreadPoolExecutor(1) as pool:
        try:
            with other.transaction():
                future = pool.submit(control.boundary, 5, close=close)
                assert busy.wait(5)
            request_stop(other, key)
        finally:
            released.set()
        assert not future.result()
    assert control.state.stop_acknowledged and control.state.closed == close
    assert control.state.last_trial == 5


def test_non_lock_error_is_never_retried(monkeypatch):
    from unittest.mock import Mock

    runtime = RuntimeStub()
    runtime.current = Key(study_uuid="id")
    control = TuningControl(runtime, runtime.current)
    fault = Mock(side_effect=sqlite3.OperationalError("disk I/O error"))
    monkeypatch.setattr(runtime, "transaction", fault)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        control.boundary(1)
    fault.assert_called_once()
