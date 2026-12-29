"""Cooperative stop requests in the active local tuning runtime."""

import sqlite3
from contextlib import AbstractContextManager
from dataclasses import dataclass, fields
from enum import StrEnum
from functools import wraps
from time import monotonic, time
from typing import Protocol


class StopMode(StrEnum):
    AFTER_TRIAL = "AFTER_TRIAL"
    IMMEDIATE = "IMMEDIATE"


class TuningStopRequested(Exception):
    """Cooperative interruption, distinct from model failures and pruning."""


class StopCheck(Protocol):
    def __call__(self, *, force: bool = False, final: bool = False) -> None: ...


class ExecutionKey(Protocol):
    @property
    def region(self) -> str: ...
    @property
    def study_id(self) -> str: ...
    @property
    def execution_id(self) -> str: ...
    @property
    def attempt(self) -> int: ...
    @property
    def study_uuid(self) -> str | None: ...


class ProgressSnapshot(Protocol):
    @property
    def key(self) -> ExecutionKey: ...
    @property
    def stage(self) -> str: ...


class Runtime(Protocol):
    def read(self) -> ProgressSnapshot | None: ...
    def transaction(
        self, *, write: bool = True
    ) -> AbstractContextManager[sqlite3.Connection]: ...
    def active(self, db: sqlite3.Connection | None = None) -> ExecutionKey | None: ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS stop_requests (
    region TEXT NOT NULL, study_id TEXT NOT NULL, execution_id TEXT NOT NULL,
    study_uuid TEXT, attempt INTEGER NOT NULL, last_trial INTEGER,
    requested_at REAL, requested_attempt INTEGER,
    acknowledged_at REAL, acknowledged_attempt INTEGER,
    closed INTEGER NOT NULL DEFAULT 0 CHECK(closed IN (0,1)),
    PRIMARY KEY(region,study_id,execution_id),
    CHECK((requested_at IS NULL) = (requested_attempt IS NULL)),
    CHECK((acknowledged_at IS NULL) = (acknowledged_attempt IS NULL)),
    CHECK(acknowledged_at IS NULL OR requested_at IS NOT NULL)
)"""
_WHERE = " WHERE region=? AND study_id=? AND execution_id=?"


@dataclass(frozen=True)
class StopState:
    study_uuid: str | None
    attempt: int
    last_trial: int | None
    requested_at: float | None
    requested_attempt: int | None
    acknowledged_at: float | None
    acknowledged_attempt: int | None
    closed: bool
    immediate_at: float | None = None

    @property
    def mode(self) -> StopMode:
        return (
            StopMode.IMMEDIATE
            if self.immediate_at is not None
            else StopMode.AFTER_TRIAL
        )

    @property
    def stop_acknowledged(self) -> bool:
        return self.acknowledged_at is not None


def _ensure_schema(db):
    # Serialized by the runtime's write transaction. NULL also represents
    # legacy AFTER_TRIAL requests, so no existing row needs a rewrite.
    db.execute(_SCHEMA)
    if "immediate_at" not in {
        r["name"] for r in db.execute("PRAGMA table_info(stop_requests)")
    }:
        db.execute("ALTER TABLE stop_requests ADD COLUMN immediate_at REAL")


def _identity(key: ExecutionKey):
    return key.region, key.study_id, key.execution_id


def _state(db, key) -> StopState | None:
    row = db.execute(
        "SELECT * FROM stop_requests" + _WHERE,
        _identity(key),
    ).fetchone()
    if row is None or row["attempt"] != key.attempt:
        return None
    if row["study_uuid"] and key.study_uuid and row["study_uuid"] != key.study_uuid:
        raise ValueError("중지 예약과 Study UUID가 다릅니다.")
    columns = dict(row)
    values = {
        field.name: columns[field.name]
        for field in fields(StopState)
        if field.name in columns
    }
    values["closed"] = bool(values["closed"])
    return StopState(**values)


def _require_active(runtime, db, key):
    if runtime.active(db) != key:
        raise ValueError("활성 로컬 튜닝 실행이 변경되었거나 종료되었습니다.")


def read_stop(runtime: Runtime, key: ExecutionKey) -> StopState | None:
    """Read a current or terminal snapshot. Absence never authorizes a new Trial."""
    with runtime.transaction(write=False) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stop_requests'"
        ).fetchone():
            return None
        return _state(db, key)


def request_stop(
    runtime: Runtime, key: ExecutionKey, *, mode: StopMode = StopMode.AFTER_TRIAL
) -> StopState:
    """Use the exact key captured by the local view, including its ready state."""
    mode = StopMode(mode)
    try:
        return _store_request(runtime, key, mode)
    except (sqlite3.Error, OSError):
        # The connection may fail after COMMIT. Confirm using a fresh snapshot
        # and the original click key. Never redirect a retry to the newest run.
        with runtime.transaction(write=False) as db:
            _require_active(runtime, db, key)
            state = _state(db, key)
            if (
                state is not None
                and state.requested_at is not None
                and (mode == StopMode.AFTER_TRIAL or state.mode == mode)
            ):
                return state
        raise


def _store_request(runtime: Runtime, key: ExecutionKey, mode: StopMode) -> StopState:
    with runtime.transaction() as db:
        _require_active(runtime, db, key)
        _ensure_schema(db)
        state = _state(db, key)
        if state is None or state.closed:
            raise ValueError("이 실행은 중지 예약을 받지 않습니다.")
        if state.requested_at is not None:
            if mode == StopMode.AFTER_TRIAL or state.mode == StopMode.IMMEDIATE:
                return state
            if state.stop_acknowledged:
                raise ValueError("이미 승인된 중지 방식은 변경할 수 없습니다.")
        now = time()
        db.execute(
            """UPDATE stop_requests SET study_uuid=coalesce(study_uuid,?),
               requested_at=coalesce(requested_at,?),
               requested_attempt=coalesce(requested_attempt,?),
               immediate_at=coalesce(immediate_at,?)"""
            + _WHERE,
            (
                key.study_uuid,
                now,
                key.attempt,
                now if mode == StopMode.IMMEDIATE else None,
                *_identity(key),
            ),
        )
        return _state(db, key)


def _retry_busy(action):
    """Retry a writer decision once, outside the failed runtime transaction."""

    @wraps(action)
    def wrapped(*args, **kwargs):
        try:
            return action(*args, **kwargs)
        except sqlite3.OperationalError as exc:
            if (getattr(exc, "sqlite_errorcode", 0) & 0xFF) not in {
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            }:
                raise
        return action(*args, **kwargs)

    return wrapped


class TuningControl:
    """Only the standalone writer enables control, after runtime.register."""

    def __init__(self, runtime: Runtime, key: ExecutionKey):
        self.runtime = runtime
        self.key = key
        self._next_poll = 0.0
        with runtime.transaction() as db:
            _require_active(runtime, db, key)
            _ensure_schema(db)
            db.execute(
                """INSERT INTO stop_requests(region,study_id,execution_id,attempt,study_uuid)
                   VALUES(?,?,?,?,?) ON CONFLICT(region,study_id,execution_id)
                   DO UPDATE SET attempt=excluded.attempt, closed=0
                   WHERE excluded.attempt > stop_requests.attempt""",
                (*_identity(key), key.attempt, key.study_uuid),
            )
            self.state = self._checked(db)

    def _checked(self, db) -> StopState:
        state = _state(db, self.key)
        if state is None or state.closed:
            raise ValueError("이미 종료된 튜닝 제어 회차입니다.")
        return state

    @_retry_busy
    def bind(self, study_id: str, study_uuid: str) -> None:
        """Verify the transition already performed by runtime.ready, never write attempts."""
        with self.runtime.transaction() as db:
            current = self.runtime.active(db)
            if (
                not current
                or _identity(current) != _identity(self.key)
                or current.attempt != self.key.attempt
                or current.study_id != study_id
                or not study_uuid
                or current.study_uuid != study_uuid
            ):
                raise ValueError("활성 튜닝 실행과 Study를 확인하세요.")
            self._checked(db)
            db.execute(
                "UPDATE stop_requests SET study_uuid=coalesce(study_uuid,?)" + _WHERE,
                (study_uuid, *_identity(current)),
            )
            state = _state(db, current)
        self.key, self.state = current, state

    def check_stop(self, *, force: bool = False, final: bool = False) -> None:
        """Poll independently of UI progress. Only an immediate stop interrupts a fit."""
        if self.state.mode == StopMode.IMMEDIATE and self.state.stop_acknowledged:
            raise TuningStopRequested()
        if not (force or final) and monotonic() < self._next_poll:
            return
        try:
            self._poll(final)
        except ValueError as exc:
            # Do not let a lost owner become a budgeted model error.
            raise RuntimeError(str(exc)) from exc
        self._next_poll = monotonic() + 0.5

    @_retry_busy
    def _poll(self, final: bool) -> None:
        # Only the final result decision needs serialization against competing requests.
        with self.runtime.transaction(write=final) as db:
            _require_active(self.runtime, db, self.key)
            state = self._checked(db)
        if state.mode == StopMode.IMMEDIATE:
            self._acknowledge_immediate()
            raise TuningStopRequested()

    def _acknowledge_immediate(self) -> None:
        with self.runtime.transaction() as db:
            _require_active(self.runtime, db, self.key)
            state = self._checked(db)
            if state.mode != StopMode.IMMEDIATE:
                raise RuntimeError("즉시 중지 요청을 다시 확인할 수 없습니다.")
            if not state.stop_acknowledged:
                db.execute(
                    """UPDATE stop_requests SET acknowledged_at=?, acknowledged_attempt=?"""
                    + _WHERE,
                    (time(), self.key.attempt, *_identity(self.key)),
                )
            state = self._checked(db)
        self.state = state

    @_retry_busy
    def boundary(self, last_trial: int | None, *, close: bool = False) -> bool:
        """Commit grants the next start unless stopped. Close seals intake atomically."""
        key = self.key
        with self.runtime.transaction() as db:
            _require_active(self.runtime, db, key)
            if not close and not key.study_uuid:
                raise ValueError("Study 준비 전에는 Trial을 시작할 수 없습니다.")
            previous = self._checked(db)
            acknowledge = (
                previous.requested_at is not None and not previous.stop_acknowledged
            )
            db.execute(
                """UPDATE stop_requests SET last_trial=coalesce(?,last_trial), closed=?,
                   acknowledged_at=coalesce(acknowledged_at,?),
                   acknowledged_attempt=coalesce(acknowledged_attempt,?)"""
                + _WHERE,
                (
                    last_trial,
                    close,
                    time() if acknowledge else None,
                    key.attempt if acknowledge else None,
                    *_identity(key),
                ),
            )
            state = _state(db, key)
        self.state = state
        return not close and not state.stop_acknowledged

    def close(self) -> None:
        """Run before the terminal progress event, including on preparation failure."""
        if not self.state.closed:
            self.boundary(self.state.last_trial, close=True)
