"""Local Optuna execution identity and snapshots. Never exported with a Study."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from threading import Lock
from uuid import uuid4

import psutil

from ai_backend.features.regions import artifact_path, training_region
from ai_backend.training.tuning_storage import local_study_database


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
        self._memory = None
        self._lock = Lock()
        if storage_dir is None:
            self._memory = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            folder = local_study_database(storage_dir, study_id, region=region).parent
            self.path = artifact_path(folder, "runtime.sqlite3")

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
                with db:
                    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    if write:
                        db.execute(_ATTEMPTS)
                        db.execute(_TRIALS)
                    yield db
            finally:
                if self.path is not None:
                    db.close()

    def _latest(self, db):
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'"
        ).fetchone():
            return None
        return db.execute("SELECT * FROM attempts ORDER BY id DESC LIMIT 1").fetchone()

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
            return self._active(self._latest(db))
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
        with self.transaction() as db:
            if not study_uuid or key.study_uuid is not None or self.active(db) != key:
                raise ValueError("활성 튜닝 실행과 Study를 확인하세요.")
            db.execute("UPDATE attempts SET study_uuid=? WHERE active=1", (study_uuid,))
            return replace(key, study_uuid=study_uuid)

    def save(
        self,
        event: TuningProgress,
        *,
        summary: dict | None = None,
        trial: dict | None = None,
    ) -> bool:
        """Commit a checkpoint and optional timings together. Terminal events release ownership."""
        with self.transaction() as db:
            row = self._latest(db)
            if self._active(row) != event.key or event.seq <= row["seq"]:
                return False
            db.execute(
                "UPDATE attempts SET seq=?,event=?,summary=coalesce(?,summary),active=? WHERE id=?",
                (
                    event.seq,
                    json.dumps(asdict(event)),
                    json.dumps(summary) if summary is not None else None,
                    event.stage not in {"done", "error"},
                    row["id"],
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
            return True

    def finish(self, key: Execution) -> bool:
        """Idempotent fallback if emitting the terminal snapshot itself failed."""
        with self.transaction() as db:
            if self.active(db) != key:
                return False
            db.execute("UPDATE attempts SET active=0 WHERE active=1")
            return True

    def read(self) -> TuningProgress | None:
        if self.path is not None and not self.path.is_file():
            return None
        with self.transaction(write=False) as db:
            row = self._latest(db)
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
        result = {"attempts": [], "trials": {}}
        if self.path is not None and not self.path.is_file():
            return result
        with self.transaction(write=False) as db:
            if not self._latest(db):
                return result
            params = (self.region, self.study_id, study_uuid)
            for row in db.execute(
                """SELECT execution_id,attempt,summary FROM attempts
                   WHERE region=? AND study_id=? AND study_uuid=? AND summary IS NOT NULL ORDER BY id""",
                params,
            ):
                result["attempts"].append(
                    {"execution_id": row[0], "attempt": row[1], **json.loads(row[2])}
                )
            for row in db.execute(
                """SELECT trial_number,t.summary FROM trial_timings t JOIN attempts a USING(execution_id,attempt)
                   WHERE region=? AND study_id=? AND study_uuid=? ORDER BY a.id,trial_number""",
                params,
            ):
                result["trials"][row[0]] = json.loads(row[1])
        return result
