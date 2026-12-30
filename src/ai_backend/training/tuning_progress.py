"""Local Optuna execution identity and snapshots. Never exported with a Study."""

import json
import logging
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import sleep
from uuid import uuid4

import psutil

from ai_backend.features.regions import artifact_path, training_region
from ai_backend.training.tuning_storage import local_study_database

logger = logging.getLogger(__name__)


def valid_stage_seconds(values) -> bool:
    """A malformed local sample must not affect other Trials or the ETA."""
    return (
        isinstance(values, dict)
        and bool(values)
        and all(
            type(value) in (int, float) and 0 <= value <= sys.maxsize
            for value in values.values()
        )
    )


def is_sqlite_busy(error: sqlite3.Error) -> bool:
    # Extended SQLite codes keep the primary result in the low byte.
    return (getattr(error, "sqlite_errorcode", 0) & 0xFF) in {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
    }


@dataclass(frozen=True)
class Execution:
    region: str
    study_id: str
    execution_id: str = field(default_factory=lambda: uuid4().hex)
    attempt: int = 1
    study_uuid: str | None = None


@dataclass(frozen=True, kw_only=True)
class TuningProgress(Execution):
    seq: int
    stage: str
    total: int
    model_count: int
    updated_at_utc: str
    trial_number: int | None = None
    ordinal: int | None = None
    target: str | None = None
    target_index: int | None = None
    iteration: int | None = None
    max_iterations: int | None = None
    validation_month: str | None = None
    processed: int = 0
    succeeded: int = 0
    remaining: int
    counts: dict[str, int] = field(default_factory=dict)
    stop_requested: bool = False
    status: str = "RUNNING"
    elapsed_s: float = 0
    stage_elapsed_s: float = 0
    eta_low_s: float | None = None
    eta_high_s: float | None = None
    peak_rss_bytes: int | None = None
    min_free_bytes: int | None = None
    version: int = 1

    @property
    def key(self) -> Execution:
        return Execution(
            self.region, self.study_id, self.execution_id, self.attempt, self.study_uuid
        )


_ATTEMPTS = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, region TEXT NOT NULL, study_id TEXT NOT NULL,
    execution_id TEXT NOT NULL, attempt INTEGER NOT NULL, study_uuid TEXT,
    pid INTEGER NOT NULL, created REAL NOT NULL, active INTEGER NOT NULL,
    seq INTEGER NOT NULL DEFAULT 0, event TEXT, summary TEXT,
    UNIQUE(execution_id, attempt)
)"""
_TRIALS = """
CREATE TABLE IF NOT EXISTS trial_timings (
    execution_id TEXT NOT NULL, attempt INTEGER NOT NULL, trial_number INTEGER NOT NULL,
    summary TEXT NOT NULL, PRIMARY KEY(execution_id, attempt, trial_number)
)"""


class TuningRuntime:
    """One Study per file. In-memory callers share the same instance across threads."""

    def __init__(self, storage_dir: Path | None, study_id: str, *, region: str):
        self.region = training_region(region)
        self.study_id = study_id
        self.path = None
        self._pending = None
        self._memory = None
        self._lock = Lock()
        if storage_dir is None:
            self._memory = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            folder = local_study_database(storage_dir, study_id, region=region).parent
            self.path = artifact_path(folder, "runtime.sqlite3")
            self._pending = artifact_path(folder, "runtime-pending")

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        """Do not nest. Pass this connection to active() to check and act atomically."""
        with self._lock:
            if self.path is None:
                db = self._memory
            elif write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(self.path, timeout=2)
            else:
                db = sqlite3.connect(
                    self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2
                )
            try:
                db.row_factory = sqlite3.Row
                pending = []
                invalid = set()
                with db:
                    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    if write:
                        db.execute(_ATTEMPTS)
                        db.execute(_TRIALS)
                        pending = self._files()
                        if pending:
                            for event, summary, trial in self._checkpoints(
                                self._latest(db), pending, invalid
                            ):
                                self._write(db, event, summary, trial)
                    yield db
                # Keep the journal on rollback. A crash after commit is harmless
                # because the already committed sequence numbers are ignored.
                for path in pending:
                    try:
                        if path in invalid:
                            target = path.with_suffix(f".{uuid4().hex}.invalid")
                            path.rename(target)
                            logger.warning(
                                "손상된 튜닝 임시 기록 격리 · %s · 해당 Trial 시간은 복구되지 않을 수 있습니다.",
                                target.name,
                            )
                        else:
                            path.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("튜닝 진행 임시 기록 정리 지연 · %s", path)
            finally:
                if self.path is not None:
                    db.close()

    def _latest(self, db):
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'"
        ).fetchone():
            return None
        return db.execute("SELECT * FROM attempts ORDER BY id DESC LIMIT 1").fetchone()

    def _files(self):
        if self._pending is None or not self._pending.is_dir():
            return []
        return sorted(self._pending.glob("progress-*.json"))

    def _defer(self, event, summary, trial):
        # The reader may be a different process. Publish only closed files
        # and never replace a checkpoint another transaction is cleaning up.
        self._pending.mkdir(exist_ok=True)
        with NamedTemporaryFile(
            dir=self._pending, delete=False, mode="w", encoding="utf8"
        ) as tmp:
            json.dump([asdict(event), summary, trial], tmp)
        path = Path(tmp.name)
        path.rename(path.with_name(f"progress-{event.seq:020d}-{path.name}.json"))

    def _checkpoints(self, row, paths, invalid=None):
        key = None
        if row and row["active"]:
            key = Execution(
                row["region"],
                row["study_id"],
                row["execution_id"],
                row["attempt"],
                row["study_uuid"],
            )
            seq = row["seq"]
        for path in paths:
            # Writers also check stale files before removing them after commit.
            if key is None and invalid is None:
                break
            source = artifact_path(self._pending, path.name)
            try:
                data, summary, trial = json.loads(source.read_text(encoding="utf8"))
                event = TuningProgress(**data)
                if (
                    type(event.seq) is not int
                    or not 0 < event.seq <= sys.maxsize
                    or not isinstance(event.stage, str)
                    or (summary is not None and not isinstance(summary, dict))
                ):
                    raise ValueError("잘못된 튜닝 임시 기록")
                if trial is not None and (
                    not isinstance(trial, dict)
                    or type(event.trial_number) is not int
                    or not 0 <= event.trial_number <= sys.maxsize
                ):
                    raise ValueError("잘못된 Trial 임시 기록")
            except FileNotFoundError:
                continue
            except (ValueError, TypeError) as exc:
                # Readers skip bad files. Only a committed writer may move them.
                if invalid is not None:
                    invalid.add(path)
                else:
                    logger.warning("손상된 튜닝 임시 기록 제외 · %s · %s", path.name, exc)
                continue
            if key is None or event.key != key or event.seq <= seq:
                continue
            yield event, summary, trial
            seq = event.seq
            if event.stage in {"done", "error"}:
                key = None

    def _snapshot(self, db):
        """Overlay uncommitted checkpoints without taking a writer lock in the UI."""
        row = self._latest(db)
        trials = {}
        for event, summary, trial in self._checkpoints(row, self._files()):
            row = dict(row)
            row.update(
                seq=event.seq,
                event=json.dumps(asdict(event)),
                active=event.stage not in {"done", "error"},
            )
            if summary is not None:
                row["summary"] = json.dumps(summary)
            if trial is not None:
                trials[event.trial_number] = trial
        return row, trials

    def _active(self, row) -> Execution | None:
        if (
            not row
            or not row["active"]
            or (row["region"], row["study_id"]) != (self.region, self.study_id)
        ):
            return None
        try:
            process = psutil.Process(row["pid"])
            if (
                process.create_time() != row["created"]
                or process.status() == psutil.STATUS_ZOMBIE
            ):
                return None
        except (psutil.Error, OSError):
            return None
        return Execution(
            self.region,
            self.study_id,
            row["execution_id"],
            row["attempt"],
            row["study_uuid"],
        )

    def active(self, db: sqlite3.Connection | None = None) -> Execution | None:
        if db is not None:
            return self._active(self._snapshot(db)[0])
        if self.path is not None and not self.path.is_file():
            return None
        with self.transaction(write=False) as reader:
            return self.active(reader)

    def register(self, key: Execution) -> None:
        if (
            (key.region, key.study_id) != (self.region, self.study_id)
            or key.attempt < 1
            or key.study_uuid is not None
        ):
            raise ValueError("잘못된 튜닝 실행 키입니다.")
        owner = psutil.Process()
        with self.transaction() as db:
            last = self._latest(db)
            if last:
                same = last["execution_id"] == key.execution_id
                if same and key.attempt <= last["attempt"]:
                    raise ValueError("이미 등록한 튜닝 시도입니다.")
                if (
                    not same
                    and db.execute(
                        "SELECT 1 FROM attempts WHERE execution_id=?",
                        (key.execution_id,),
                    ).fetchone()
                ):
                    raise ValueError("이전 튜닝 실행입니다.")
                if self._active(last) and not same:
                    raise FileExistsError("다른 실행에서 이 Study를 사용 중입니다.")
                db.execute("UPDATE attempts SET active=0 WHERE id=?", (last["id"],))
            db.execute(
                """INSERT INTO attempts(region,study_id,execution_id,attempt,pid,created,active)
                   VALUES(?,?,?,?,?,?,1)""",
                (
                    key.region,
                    key.study_id,
                    key.execution_id,
                    key.attempt,
                    owner.pid,
                    owner.create_time(),
                ),
            )

    def ready(self, key: Execution, study_uuid: str) -> Execution:
        # A reader can block COMMIT even after BEGIN IMMEDIATE succeeded.
        # Recheck ownership in a fresh transaction on every attempt.
        for attempt in range(3):
            try:
                with self.transaction() as db:
                    if (
                        not study_uuid
                        or key.study_uuid is not None
                        or self.active(db) != key
                    ):
                        raise ValueError("활성 튜닝 실행과 Study를 확인하세요.")
                    db.execute(
                        "UPDATE attempts SET study_uuid=? WHERE active=1", (study_uuid,)
                    )
                return replace(key, study_uuid=study_uuid)
            except sqlite3.OperationalError as exc:
                if not is_sqlite_busy(exc) or attempt == 2:
                    raise
                sleep(0.05 * (attempt + 1))

    def save(
        self,
        event: TuningProgress,
        *,
        summary: dict | None = None,
        trial: dict | None = None,
    ) -> bool:
        """Persist the snapshot and timings together, deferring critical writes on contention."""
        try:
            with self.transaction() as db:
                row = self._latest(db)
                if self._active(row) != event.key or event.seq <= row["seq"]:
                    return False
                self._write(db, event, summary, trial)
        except sqlite3.OperationalError as exc:
            if (
                self._pending is None
                or (trial is None and event.stage not in {"done", "error"})
                or not is_sqlite_busy(exc)
            ):
                raise
            # A reserved writer still allows reads. An exclusive lock postpones
            # validation until replay, which always checks identity and sequence.
            try:
                with self.transaction(write=False) as db:
                    row, _ = self._snapshot(db)
                    if self._active(row) != event.key or event.seq <= row["seq"]:
                        return False
            except sqlite3.OperationalError as read_error:
                if not is_sqlite_busy(read_error):
                    raise
            self._defer(event, summary, trial)
            logger.warning("튜닝 진행 기록 임시 보관 · %s", exc)
        return True

    @staticmethod
    def _write(db, event, summary, trial):
        db.execute(
            """UPDATE attempts SET seq=?,event=?,summary=coalesce(?,summary),active=?
               WHERE execution_id=? AND attempt=?""",
            (
                event.seq,
                json.dumps(asdict(event)),
                json.dumps(summary) if summary is not None else None,
                event.stage not in {"done", "error"},
                event.execution_id,
                event.attempt,
            ),
        )
        if trial is not None:
            db.execute(
                "INSERT INTO trial_timings VALUES(?,?,?,?)",
                (
                    event.execution_id,
                    event.attempt,
                    event.trial_number,
                    json.dumps(trial),
                ),
            )

    def finish(self, key: Execution) -> bool:
        """Idempotent fallback if emitting the terminal snapshot itself failed."""
        if self.active() != key:
            return False
        with self.transaction() as db:
            if self.active(db) != key:
                return False
            db.execute("UPDATE attempts SET active=0 WHERE active=1")
            return True

    def read(self) -> TuningProgress | None:
        return self.read_snapshot()[0]

    def read_snapshot(
        self, study_uuid: str | None = None
    ) -> tuple[TuningProgress | None, dict]:
        """Read the event and optional Study timings from one DB and journal snapshot."""
        if self.path is not None and not self.path.is_file():
            return None, {"attempts": [], "trials": {}} if study_uuid else {}
        with self.transaction(write=False) as db:
            row, pending = self._snapshot(db)
            event = self._event(row)
            timings = self._timings(db, row, pending, study_uuid) if study_uuid else {}
            # Registration and the first event are separate writes.
            if (
                event is None
                and (owner := self._active(row)) is not None
                and owner.study_uuid in (None, study_uuid)
            ):
                timings["preparing_attempt"] = owner.attempt
            return event, timings

    def _event(self, row):
        if not row or not row["event"]:
            return None
        event = TuningProgress(**json.loads(row["event"]))
        if (event.region, event.study_id) != (self.region, self.study_id):
            return None
        if event.stage not in {"done", "error"} and not self._active(row):
            return replace(event, status="INTERRUPTED")
        return event

    def timings(self, study_uuid: str) -> dict:
        """Local attempt and trial summaries for this persistent Study only."""
        if self.path is not None and not self.path.is_file():
            return {"attempts": [], "trials": {}}
        with self.transaction(write=False) as db:
            latest, pending = self._snapshot(db)
            return self._timings(db, latest, pending, study_uuid)

    def _timings(self, db, latest, pending, study_uuid):
        result = {"attempts": [], "trials": {}}
        if not latest:
            return result
        params = (self.region, self.study_id, study_uuid)
        for row in db.execute(
            """SELECT execution_id,attempt,summary,id FROM attempts
               WHERE region=? AND study_id=? AND study_uuid=? ORDER BY id""",
            params,
        ):
            summary = latest["summary"] if row["id"] == latest["id"] else row["summary"]
            if summary is None:
                continue
            result["attempts"].append(
                {"execution_id": row[0], "attempt": row[1], **json.loads(summary)}
            )
        # Only a verified, explicit resume may link an unbound failure to a Study.
        if (
            latest["study_uuid"] is None
            and latest["summary"]
            and (latest["region"], latest["study_id"]) == params[:2]
            and study_uuid
        ):
            summary = json.loads(latest["summary"])
            if summary.get("resume_uuid") == study_uuid:
                result["attempts"].append(
                    {
                        "execution_id": latest["execution_id"],
                        "attempt": latest["attempt"],
                        **summary,
                    }
                )
        for row in db.execute(
            """SELECT trial_number,t.summary FROM trial_timings t JOIN attempts a USING(execution_id,attempt)
               WHERE region=? AND study_id=? AND study_uuid=? ORDER BY a.id,trial_number""",
            params,
        ):
            try:
                result["trials"][row[0]] = json.loads(row[1])
            except json.JSONDecodeError:
                logger.warning("손상된 Trial 계측 기록 제외 · %s", row[0])
        if (latest["region"], latest["study_id"], latest["study_uuid"]) == params:
            result["trials"].update(pending)
        return result
