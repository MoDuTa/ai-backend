"""한 PC에서 서울·대전 워크플로우가 공유하는 로컬 FIFO 대기열."""

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from ai_backend.features.regions import (
    DAEJEON,
    REGION_LABELS,
    SEOUL,
    artifact_path,
    regional_output,
    training_region,
)
from ai_backend.flows.queue_stop import queue_database, queue_table
from ai_backend.flows.workflow_state import (
    DEFAULT_WORKFLOWS_DIR,
    WorkflowRecord,
    now,
    registration_lock,
)
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.training.run_history import redact_user_home

_SCHEMA = """
CREATE TABLE queue_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    region TEXT NOT NULL,
    workflow_id TEXT NOT NULL,
    experiment_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    title TEXT NOT NULL,
    operator_id TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    queued_attempt INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'queued', 'running', 'completed', 'stopped', 'failed', 'interrupted', 'cancelled'
    )),
    queued_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    message TEXT NOT NULL DEFAULT ''
)
"""


# 같은 ID를 읽은 다른 화면이나 CLI에는 현재 소비자의 실행권이 없다.
_claim: ContextVar[tuple[WorkflowRecord, int] | None] = ContextVar(
    "workflow_queue_claim", default=None
)


def queue_error_message(exc: Exception) -> str:
    """DB를 임의로 초기화하지 않고 등록 순서와 미확인 정지 기록을 보존하도록 안내한다."""
    if not isinstance(exc, sqlite3.Error):
        return redact_user_home(str(exc))
    code = getattr(exc, "sqlite_errorname", "SQLite")
    return (
        f"대기열 상태를 확인할 수 없습니다({code}). "
        "queue.sqlite3를 삭제하지 마세요. 잠금과 접근 권한을 확인하고 다시 시도하세요. "
        "계속 실패하면 AGENTS.md의 ‘대기열 DB 복구’를 확인하세요."
    )


def check_execution_order(job: WorkflowRecord, region: str) -> int | None:
    """등록 잠금 안에서 대기열의 현재 실행권을 확인한다. 단독 실행은 DB를 만들지 않는다."""
    database = queue_database(job.root, region)
    if not database.exists():
        return None
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            # 기존 DB로 단독 실행할 때는 아직 등록 기록 테이블이 없을 수 있다.
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_groups'"
            ).fetchone():
                pending = db.execute(
                    "SELECT members FROM pending_groups WHERE region=?", (region,)
                ).fetchone()
                if pending and job.id in json.loads(pending[0]):
                    raise ValueError("실험 그룹 등록이 중단됐습니다. 대기열을 새로고침하거나 recover()를 실행하세요.")
            active = db.execute(
                f"SELECT id, status FROM {queue_table(db)} WHERE experiment_id=? "
                "AND status IN ('queued', 'running')",
                (job.experiment_id,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise ValueError(queue_error_message(exc)) from exc
    if active is None:
        return None
    claim = _claim.get()
    if claim is None or claim[0] is not job or active != (claim[1], "running"):
        raise ValueError(
            "대기열에 등록된 워크플로우입니다. 대기열 실행을 사용하세요. "
            "직접 재개하려면 먼저 해당 대기 건을 취소하세요."
        )
    return active[0]


class StartRegistrationTimeout(FileExistsError):
    """실행 차수를 기록하기 전 등록 잠금 대기 시간이 초과됐다."""


class InvalidQueueEntry(ValueError):
    """실행 전에 명세가 사라졌거나 달라져 실패로 기록한 항목."""


class RecoveredOutcome(Exception):
    """실행기가 집계하고 정지 여부를 결정해야 하는 이전 실행 결과."""

    def __init__(self, row: sqlite3.Row):
        self.entry_id = row["id"]
        self.failed = row["status"] == "failed"
        self.stop_requested = bool(row["stop_requested"])
        self.stop_confirmed = row["status"] == "stopped"
        self.fail_fast = bool(row["fail_fast"])
        reason = "정지 완료" if self.stop_confirmed else "정지 요청 · 종료 미확인"
        if self.failed:
            reason = "정지 요청 후 실행 실패" if self.stop_requested else "실행 실패"
        super().__init__(f"{row['workflow_id']} · {reason} · {row['message']}")


@dataclass(frozen=True)
class QueueEntry:
    """한 번 대기열에 넣은 기록. 같은 실험을 재시도해도 이전 행은 보존한다."""

    id: int
    region: str
    workflow_id: str
    experiment_id: str
    group_id: str
    title: str
    operator_id: str
    algorithm: str
    input_digest: str
    queued_attempt: int
    status: str
    queued_at: str
    started_at: str | None
    finished_at: str | None
    message: str


def _digest(data: dict) -> str:
    # 재개 중 수시로 바뀌는 단계·진행률은 제외하고 실행 조건만 비교한다.
    values = [data.get("experiment"), data["request"]]
    encoded = json.dumps(values, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _inactive_record(job: WorkflowRecord) -> dict:
    activity = job.read_activity()
    if activity is None or activity[1]:
        raise BlockingIOError("이미 실행 중이거나 상태 변경 중인 워크플로우입니다.")
    data = activity[0]
    if data.get("id") != job.id:
        raise ValueError("대기열과 워크플로우의 ID가 다릅니다.")
    if type(data.get("attempt")) is not int or data["attempt"] < 0:
        raise ValueError("워크플로우 실행 횟수를 확인하세요.")
    if data["status"] not in (
        "pending",
        "running",
        "stopping",
        "stopped",
        "failed",
        "completed",
        "interrupted",
    ):
        raise ValueError("지원하지 않는 워크플로우 상태입니다.")
    return data


def _queue_job(root: Path, region: str, workflow_id: str) -> WorkflowRecord:
    job = WorkflowRecord(regional_output(root, region), workflow_id)
    artifact_path(job.root, job.id, "workflow.json")
    return job


def request_current_stop(root: Path) -> bool:
    """대기열 초기화·버전 전환·그룹 복구 없이 현재 실행 차수에만 정지를 요청한다."""
    root = root.resolve()
    database = artifact_path(root, "queue.sqlite3")
    if not database.exists():
        return False
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        row = db.execute(
            f"SELECT * FROM {queue_table(db)} WHERE status='running'"
        ).fetchone()
    if row is None:
        return False
    entry = QueueEntry(**row)
    job = _queue_job(root, entry.region, entry.workflow_id)
    # 조회 후 실행이 바뀌어도 상태 잠금 안에서 등록 번호와 차수를 다시 검사한다.
    return job.request_stop(attempt=entry.queued_attempt + 1, expected_entry_id=entry.id)


class WorkflowQueue:
    """기본 생성은 DB만 준비한다. 모든 지역을 즉시 복구하려면 recover_groups=True를 쓴다.

    SQLite 쓰기 잠금은 상태 변경 동안만, 실행권은 OS 파일 잠금으로 유지한다.
    """

    def __init__(self, root: Path = DEFAULT_WORKFLOWS_DIR, *, recover_groups: bool = False):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = artifact_path(self.root, "queue.sqlite3")
        self._lock = artifact_path(self.root, ".queue.lock")
        with ExitStack() as migration, self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.execute(_SCHEMA)
                db.execute(
                    "CREATE UNIQUE INDEX active_experiment ON queue_entries(experiment_id) "
                    "WHERE status IN ('queued', 'running')"
                )
                db.execute(
                    "CREATE UNIQUE INDEX single_runner ON queue_entries(status) WHERE status='running'"
                )
                db.execute("CREATE INDEX fifo ON queue_entries(status, id)")
            elif version == 1:
                # 구버전의 단독 실행은 user_version을 보지 않고 queue를 직접 읽는다.
                # 테이블도 함께 전환해야 미등록 회차를 단독 실행으로 오인하지 않는다.
                try:
                    migration.enter_context(output_lock(self._lock))
                except FileExistsError as exc:
                    raise BlockingIOError(
                        "기존 대기열 실행을 마친 뒤 새 버전으로 다시 여세요."
                    ) from exc
                db.execute("ALTER TABLE queue RENAME TO queue_entries")
            elif version != 2:
                raise ValueError(f"지원하지 않는 대기열 DB 버전입니다. {version}")
            if version != 2:
                db.execute("PRAGMA user_version = 2")

            # 기존 미처리 실패를 보존한다. 정지 요청 후 실패한 건은 두 조건에 모두 해당한다.
            db.execute("CREATE TABLE IF NOT EXISTS recovered_failures (id INTEGER PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS recovered_stops (id INTEGER PRIMARY KEY)")
            # 실행 중인 정지 요청은 아직 사용자에게 전달할 종료 결과가 아니다.
            db.execute("CREATE TABLE IF NOT EXISTS stop_requests (id INTEGER PRIMARY KEY)")
            # 실행 중 프로세스가 사라져도 당시의 첫 실패 중단 설정을 유지한다.
            db.execute("CREATE TABLE IF NOT EXISTS fail_fast (id INTEGER PRIMARY KEY)")
            # 지역별 등록 잠금 안에서는 한 그룹만 폴더를 공개할 수 있다.
            db.execute(
                "CREATE TABLE IF NOT EXISTS pending_groups ("
                "region TEXT PRIMARY KEY, staging TEXT NOT NULL, members TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS group_withdrawals ("
                "region TEXT PRIMARY KEY, staging TEXT NOT NULL)"
            )
        if recover_groups:
            self._recover_groups()

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        # 스레드 사이에 연결을 공유하지 않고 Windows에서도 즉시 파일을 닫는다.
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def entries(
        self,
        *,
        region: str | None = None,
        group_id: str | None = None,
        status: str | None = None,
    ) -> list[QueueEntry]:
        """목록은 SQLite만 읽는다. 월별 파일이나 실행 폴더를 순회하지 않는다."""
        if region is not None:
            training_region(region)
        with self._transaction(write=False) as db:
            rows = db.execute(
                "SELECT * FROM queue_entries WHERE (? IS NULL OR region=?) "
                "AND (? IS NULL OR group_id=?) AND (? IS NULL OR status=?) ORDER BY id",
                (region, region, group_id, group_id, status, status),
            )
            return [QueueEntry(**row) for row in rows]

    def comparison_groups(self, region: str) -> dict[str, str]:
        """재시도는 한 실험으로 세고 가장 최근에 등록한 그룹부터 표시한다."""
        with self._transaction(write=False) as db:
            rows = db.execute(
                """WITH groups AS (
                    SELECT group_id, COUNT(DISTINCT workflow_id) AS total,
                           MIN(id) AS first_id, MAX(id) AS last_id
                    FROM queue_entries WHERE region=? GROUP BY group_id
                    HAVING COUNT(DISTINCT workflow_id)>1
                )
                SELECT groups.*, queue_entries.title FROM groups JOIN queue_entries ON queue_entries.id=first_id
                ORDER BY last_id DESC""",
                (training_region(region),),
            )
            return {
                row["group_id"]: f"#{row['first_id']} · {row['title']} · {row['total']}개"
                for row in rows
            }

    def dashboard_entries(
        self, *, on_group_error: Callable[[str], None] | None = None
    ) -> tuple[QueueEntry, ...]:
        """캐시된 화면에서도 중단된 등록을 먼저 확인한다. 진행 중인 등록은 기다리지 않는다."""
        self._recover_groups(wait=False, on_error=on_group_error)
        with self._transaction(write=False) as db:
            rows = db.execute(
                """SELECT * FROM queue_entries
                WHERE status IN ('queued','running') OR id IN (
                    SELECT id FROM queue_entries WHERE status NOT IN ('queued','running')
                    ORDER BY finished_at DESC, id DESC LIMIT 8
                )
                ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END,
                    CASE WHEN status = 'queued' THEN id END, finished_at DESC, id DESC"""
            )
            return tuple(QueueEntry(**row) for row in rows)

    def planned_features(self) -> tuple[str, ...] | None:
        """같은 월별 입력을 연이어 쓸 실험의 열만 미리 계산한다. None은 전체 열이다."""
        # 실행권이나 대기 상태를 바꾸지 않는다. 로컬 명세만 한정해서 읽고
        # 다음 실험의 Drive 입력 검증과 실패 처리는 실제 실행 차례에 맡긴다.
        with self._transaction(write=False) as db:
            rows = db.execute(
                "SELECT region, workflow_id, input_digest, status FROM queue_entries "
                "WHERE status IN ('running', 'queued') ORDER BY id LIMIT 64"
            ).fetchall()
        if not rows or rows[0]["status"] != "running":
            return ()
        fields = (
            "drive",
            "datasets",
            "region",
            "features",
            "training",
            "start",
            "end",
            "max_minutes",
            "target_policy",
            "station_identity",
            "include_estimated_zeros",
        )
        groups = set()
        current = None
        for row in rows:
            try:
                data = self._job(row["region"], row["workflow_id"]).read()
                if not isinstance(data, dict) or _digest(data) != row["input_digest"]:
                    break
                request = data["request"]
                scope = tuple(request.get(k) for k in fields)
                if current is None:
                    current = scope
                elif current != scope:
                    break
                selected = request.get("training_features")
                if selected is None:
                    return None
                groups.update(selected)
            except (OSError, ValueError, KeyError, TypeError):
                # 취소·이동·변경된 뒷순번의 명세는 현재 학습에 영향을 주지 않는다.
                break
        return tuple(sorted(groups))

    def _job(self, region: str, workflow_id: str) -> WorkflowRecord:
        return _queue_job(self.root, region, workflow_id)

    @contextmanager
    def stage_group(self, root: Path) -> Iterator[Path]:
        """등록 기록이 남았거나 DB 상태를 확인할 수 없으면 복구용 파일을 보존한다."""
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(dir=root, prefix=".group-"))
        try:
            yield staging
        except BaseException:
            with self._transaction(write=False) as db:
                pending = db.execute(
                    "SELECT 1 FROM pending_groups WHERE staging=?", (staging.name,)
                ).fetchone()
            if not pending:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        else:
            self._remove_empty(staging)

    @staticmethod
    def _remove_empty(folder: Path) -> None:
        # 등록이 끝난 뒤 정리 실패로 재등록하지 않는다.
        try:
            folder.rmdir()
        except OSError:
            pass

    def _recover_groups(
        self, *, wait: bool = True, on_error: Callable[[str], None] | None = None
    ) -> None:
        # SQLite 연결을 닫고 등록 잠금을 얻은 뒤 다시 읽어 정상 등록과 경합하지 않는다.
        with self._transaction(write=False) as db:
            regions = [r[0] for r in db.execute("SELECT region FROM pending_groups ORDER BY rowid")]

        def report(region, exc):
            if on_error is None:
                raise exc
            label = REGION_LABELS.get(region, region)
            on_error(f"{label} 실험 그룹 복구 보류 · {queue_error_message(exc)}")

        for region in regions:
            with ExitStack() as locks:
                try:
                    root = regional_output(self.root, region)
                    locks.enter_context(registration_lock(root, wait=wait))
                except FileExistsError:
                    # 실행기는 잠금 실패 시 대기 행을 가져오지 않는다.
                    if wait:
                        raise
                    continue
                except (OSError, ValueError) as exc:
                    # 폴더 누락이나 잠금 파일 접근 오류는 해당 지역에만 경고한다.
                    report(region, exc)
                    continue
                try:
                    self._recover_group(region, root)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    # 명세 오류는 그 지역의 등록만 보류한다. 공용 DB 오류는 그대로 전달한다.
                    report(region, exc)

    def _recover_group(self, region, root):
        with self._transaction(write=False) as db:
            row = db.execute(
                "SELECT p.staging, p.members, w.region IS NOT NULL AS withdrawn "
                "FROM pending_groups p LEFT JOIN group_withdrawals w USING(region, staging) "
                "WHERE p.region=?", (region,)
            ).fetchone()
        if row is None:
            return
        if not isinstance(row["staging"], str) or not row["staging"].startswith(".group-"):
            raise ValueError("실험 그룹 임시 경로를 확인하세요.")
        staging = artifact_path(root, row["staging"])
        members = json.loads(row["members"])
        if not isinstance(members, dict) or not members:
            raise ValueError("복구할 실험 그룹의 등록 목록을 확인하세요.")
        # 전체 명세를 먼저 검사한다. 일부 폴더만 이동한 상태에서도 재시도할 수 있다.
        jobs, moves = [], []
        for key, digest in members.items():
            job = self._job(region, key)
            source = artifact_path(staging, key)
            target = job.path.parent
            staged = source.exists()
            if staged == target.exists():
                raise ValueError(f"실험 그룹 복구 중 폴더 누락 또는 중복 · {key}")
            if staged:
                moves.append((source, target))
            path = artifact_path(source if staged else target, "workflow.json")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"등록 중 실험 명세가 변경되었습니다. {key}")
            jobs.append(job)
        rollback = artifact_path(staging, ".rollback")
        if row["withdrawn"] or rollback.is_file():
            # 거절된 요청을 재시작 때 등록하지 않는다. 반환이 끝나야 기록을 지운다.
            for job in jobs:
                if job.path.parent.exists():
                    job.path.parent.replace(staging / job.id)
            self._forget_group(region)
            # 복구 시에는 확인한 명세 외의 파일을 재귀 삭제하지 않는다.
            try:
                for job in jobs:
                    (staging / job.id / "workflow.json").unlink()
                    self._remove_empty(staging / job.id)
                rollback.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            for source, target in moves:
                source.rename(target)
            self._register(tuple(jobs))
        self._clear_intent(staging)
        self._remove_empty(staging)

    @staticmethod
    def _clear_intent(staging: Path) -> None:
        # 이미 DB에 확정된 등록을 임시 파일 정리 실패 때문에 철회하지 않는다.
        with suppress(OSError):
            (staging / ".registering").unlink(missing_ok=True)

    def _withdraw_group(self, region, staging, moved):
        # 파일을 새로 만들 수 없는 상황에 대비해 공개 전 확보한 파일의 이름만 바꾼다.
        # 이름 변경도 거부되면 복구기가 같은 철회를 이어가도록 DB에 남긴다.
        unconfirmed = False
        try:
            (staging / ".registering").replace(staging / ".rollback")
        except OSError:
            try:
                with self._transaction() as db:
                    db.execute(
                        "INSERT INTO group_withdrawals VALUES (?, ?)", (region, staging.name)
                    )
            except sqlite3.Error:
                unconfirmed = True

        # 어느 표식도 쓸 수 없었더라도 반환과 기록 제거까지 시도한다.
        try:
            for source, target in reversed(moved):
                target.replace(source)
            self._forget_group(region)
        except (OSError, sqlite3.Error) as exc:
            if unconfirmed:
                raise RuntimeError(
                    "등록 철회를 확정하지 못했습니다. 자동 복구로 등록될 수 있으므로 "
                    "대기열을 실행하거나 재등록하기 전에 복구 기록을 확인하세요."
                ) from exc
            raise

    def _forget_group(self, region):
        with self._transaction() as db:
            db.execute("DELETE FROM group_withdrawals WHERE region=?", (region,))
            db.execute("DELETE FROM pending_groups WHERE region=?", (region,))

    def enqueue(self, job: WorkflowRecord) -> QueueEntry:
        return self.enqueue_many([job])[0]

    def enqueue_many(
        self, jobs: Iterable[WorkflowRecord], *, staging: Path | None = None
    ) -> list[QueueEntry]:
        """폴더 공개부터 DB 커밋 또는 롤백까지 수동 실행과 다른 등록을 막는다."""
        batch = tuple(jobs)
        roots = {job.root for job in batch}
        allowed = {self.root}
        if roots - allowed:
            allowed.add(regional_output(self.root, DAEJEON))
        if not roots <= allowed or (staging is not None and roots != {staging.parent}):
            raise ValueError("대기열 루트와 실험의 지역별 저장 경로가 다릅니다.")
        with ExitStack() as locks:
            for root in sorted(roots):
                locks.enter_context(registration_lock(root))
            for root in roots:
                region = SEOUL if root == self.root else DAEJEON
                self._recover_group(region, root)
            if staging is not None:
                if not staging.name.startswith(".group-") or not batch:
                    raise ValueError("등록할 실험 그룹과 임시 경로를 확인하세요.")
                root = batch[0].root
                region = SEOUL if root == self.root else DAEJEON
                artifact_path(root, staging.name)
                # JSON 객체의 삽입 순서를 회차 순서로 보존한다.
                members = {
                    job.id: hashlib.sha256(
                        artifact_path(staging, job.id, "workflow.json").read_bytes()
                    ).hexdigest()
                    for job in batch
                }
                if len(members) != len(batch) or any(
                    artifact_path(root, key).exists() for key in members
                ):
                    raise FileExistsError("이미 저장한 실험이 있습니다.")
                artifact_path(staging, ".registering").touch(exist_ok=False)
                with self._transaction() as db:
                    db.execute(
                        "INSERT INTO pending_groups VALUES (?, ?, ?)",
                        (region, staging.name, json.dumps(members)),
                    )
                moved = []
                try:
                    for job in batch:
                        source = artifact_path(staging, job.id)
                        target = artifact_path(job.root, job.id)
                        if target.exists():
                            raise FileExistsError(f"이미 저장한 실험입니다. {job.id}")
                        source.rename(target)
                        moved.append((source, target))
                    entries = self._register(batch)
                except Exception:
                    self._withdraw_group(region, staging, moved)
                    raise
                self._clear_intent(staging)
                return entries
            return self._register(batch)

    def _register(self, jobs: tuple[WorkflowRecord, ...]) -> list[QueueEntry]:
        values = []
        for job in jobs:
            data = _inactive_record(job)
            spec = job.experiment(data)
            req = spec.request
            if job != self._job(req.region, job.id):
                raise ValueError("대기열 루트와 실험의 지역별 저장 경로가 다릅니다.")
            if data["status"] == "completed":
                raise ValueError("완료한 실험은 새 워크플로우로 등록하세요.")
            values.append(
                (
                    req.region,
                    job.id,
                    spec.experiment_id,
                    spec.group_id,
                    spec.title,
                    req.operator_id,
                    req.algorithm,
                    _digest(data),
                    data["attempt"],
                )
            )
        entries = []
        with self._transaction() as db:
            for fields in values:
                row = db.execute(
                    "INSERT INTO queue_entries (region,workflow_id,experiment_id,group_id,title,"
                    "operator_id,algorithm,input_digest,queued_attempt,status,queued_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,'queued',?) ON CONFLICT DO NOTHING RETURNING *",
                    (*fields, now().isoformat()),
                ).fetchone()
                if row is None:
                    raise ValueError("이미 대기 중이거나 실행 중인 실험입니다.")
                entries.append(QueueEntry(**row))
            # 그룹 전체의 등록과 복구 기록 제거는 같은 SQLite 커밋으로 확정한다.
            if entries:
                region = entries[0].region
                pending = db.execute(
                    "SELECT members FROM pending_groups WHERE region=?", (region,)
                ).fetchone()
                if pending:
                    members = json.loads(pending[0])
                    if list(members) != [entry.workflow_id for entry in entries]:
                        raise ValueError("복구할 실험 그룹과 대기열 등록 순서가 다릅니다.")
                    db.execute("DELETE FROM pending_groups WHERE region=?", (region,))
        return entries

    def cancel(self, entry_id: int) -> bool:
        """대기 중에만 취소한다. 실행 중인 모델의 안전 정지는 WorkflowRecord가 담당한다."""
        with self._transaction() as db:
            return (
                db.execute(
                    "UPDATE queue_entries SET status='cancelled', finished_at=? "
                    "WHERE id=? AND status='queued'",
                    (now().isoformat(), entry_id),
                ).rowcount
                == 1
            )

    def request_stop(self) -> bool:
        """현재 대기열이 시작한 차수에만 기존 워크플로우의 안전 정지를 요청한다."""
        return request_current_stop(self.root)

    def _finish(
        self, entry: QueueEntry, status: str, message: str = "", *,
        stop_requested: bool = False,
    ) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE queue_entries SET status=?, finished_at=?, message=? "
                "WHERE id=? AND status='running'",
                (
                    status,
                    now().isoformat(),
                    redact_user_home(str(message))[:500],
                    entry.id,
                ),
            )

            # 정상 종료와 재시작 복구 모두 상태 확정과 통지를 같은 트랜잭션에 쓴다.
            if status == "failed":
                db.execute("INSERT INTO recovered_failures VALUES (?)", (entry.id,))
            else:
                db.execute("DELETE FROM fail_fast WHERE id=?", (entry.id,))
            # JSON을 재조회하지 못해도 정지 요청을 미확인 결과로 넘긴다.
            # 통지 저장이 실패하면 요청 삭제와 종료 상태 변경도 함께 롤백된다.
            requested = db.execute(
                "DELETE FROM stop_requests WHERE id=? RETURNING id", (entry.id,)
            ).fetchone()
            if stop_requested or requested is not None:
                db.execute("INSERT INTO recovered_stops VALUES (?)", (entry.id,))

    def _reconcile(
        self, entry: QueueEntry, *, error: Exception | None = None
    ) -> None:
        # 프로세스가 모델 게시와 DB 갱신 사이에 종료됐을 수도 있다.
        try:
            job = self._job(entry.region, entry.workflow_id)
            data = _inactive_record(job)
            status = data["status"]
        except BlockingIOError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._finish(entry, "failed", str(exc))
            return
        # 재시도 시작 전에 종료되면 이전 시도의 실패·정지 결과를 복사하지 않는다.
        if (
            isinstance(error, StartRegistrationTimeout)
            and data["attempt"] == entry.queued_attempt
            and status != "completed"
        ):
            # 실행을 시작하지 못했으므로 등록 순서와 이전 시도의 기록을 그대로 둔다.
            with self._transaction() as db:
                db.execute(
                    "UPDATE queue_entries SET status='queued', started_at=NULL "
                    "WHERE id=? AND status='running'",
                    (entry.id,),
                )
                db.execute("DELETE FROM fail_fast WHERE id=?", (entry.id,))
            return

        started = data["attempt"] > entry.queued_attempt
        if status == "completed" or (status in ("stopped", "failed") and started):
            self._finish(
                entry, status, data.get("error") or (str(error) if error is not None else ""),
                stop_requested=status == "stopped"
                or (status == "failed" and data.get("stop_requested") is True),
            )
        elif error is not None:
            # finish_stop 저장에 실패하면 디스크에는 아직 stopping이 남아 있다.
            self._finish(
                entry, "failed", str(error), stop_requested=started and status == "stopping"
            )
        else:
            self._finish(
                entry,
                "interrupted",
                "실행 종료를 확인할 수 없습니다. 이어 실행을 검토하세요.",
                stop_requested=started and status == "stopping",
            )

    def _recover_running(self) -> None:
        # 실행 중인 행은 최대 하나다. 매번 누적 이력 전체를 조회하지 않는다.
        with self._transaction(write=False) as db:
            row = db.execute("SELECT * FROM queue_entries WHERE status='running'").fetchone()
        if row:
            self._reconcile(QueueEntry(**row))

    def pending_outcome(
        self, after: int = 0, *, blocking_only: bool = False
    ) -> RecoveredOutcome | None:
        """정지를 먼저 보고한다. 정지 확인 뒤에도 앞선 미확인 실패는 별도로 남긴다."""
        with self._transaction(write=False) as db:
            row = db.execute(
                """SELECT id, workflow_id, status, message,
                          id IN (SELECT id FROM recovered_stops) AS stop_requested,
                          id IN (SELECT id FROM fail_fast) AS fail_fast
                   FROM queue_entries WHERE id=COALESCE(
                       (SELECT MIN(id) FROM recovered_stops),
                       (SELECT MIN(id) FROM recovered_failures
                        WHERE (id>? AND ?) OR id IN (SELECT id FROM fail_fast))
                   )""", (after, not blocking_only)
            ).fetchone()
        return RecoveredOutcome(row) if row else None

    def acknowledge(self, ids: tuple[int, ...]) -> None:
        """전달된 결과만 제거한다. 뒤늦게 발생한 다른 실행의 결과는 남긴다."""
        if not ids:
            return
        args = [(key,) for key in ids]
        with self._transaction() as db:
            db.executemany("DELETE FROM recovered_failures WHERE id=?", args)
            db.executemany("DELETE FROM recovered_stops WHERE id=?", args)
            db.executemany("DELETE FROM fail_fast WHERE id=?", args)

    def recover(self) -> None:
        """재시작 시 이전 소비자가 종료된 경우만 복구한다. 자동 재학습하지 않는다."""
        self._recover_groups()
        self.recover_running()

    def recover_running(self) -> None:
        """소비자가 종료된 경우에만 실행 중이던 한 건의 상태를 대조한다."""
        with output_lock(self._lock):
            self._recover_running()

    def _take(self, stop_on_error: bool) -> QueueEntry | None:
        while True:
            # 복구 잠금은 다른 지역의 정상 작업을 막지 않는다. FIFO 첫 건만 잠금을 기다린다.
            with self._transaction(write=False) as db:
                first = db.execute(
                    "SELECT id, region FROM queue_entries WHERE status='queued' ORDER BY id LIMIT 1"
                ).fetchone()
            if first is None:
                return None
            root = regional_output(self.root, first["region"])
            # SQLite 쓰기 잠금을 잡고 파일 잠금을 기다리면 등록자와 교착될 수 있다.
            with registration_lock(root), self._transaction() as db:
                row = db.execute(
                    "UPDATE queue_entries SET status='running', started_at=? "
                    "WHERE id=? AND status='queued' RETURNING *",
                    (now().isoformat(), first["id"]),
                ).fetchone()
                if row is None:
                    # 잠금을 기다리는 동안 취소된 경우 다음 건의 지역부터 다시 확인한다.
                    continue
                if stop_on_error:
                    db.execute("INSERT INTO fail_fast VALUES (?)", (row["id"],))
                return QueueEntry(**row)

    @contextmanager
    def claim_next(
        self, *, raise_on_invalid: bool = False, after: int = 0, stop_on_error: bool = False,
        on_group_error: Callable[[str], None] | None = None,
    ) -> Iterator[WorkflowRecord | None]:
        """다음 한 건의 실행권을 빌린다. 학습 중에도 다른 요청 등록·취소가 가능하다."""
        with output_lock(self._lock):
            self._recover_running()
            while True:
                # 직접 호출도 정지 결과를 확인하기 전에는 다음 실행권을 주지 않는다.
                outcome = self.pending_outcome(
                    after, blocking_only=not (raise_on_invalid or stop_on_error)
                )
                if outcome is not None:
                    if stop_on_error and outcome.failed and not outcome.fail_fast:
                        # 복구를 실행한 사용자가 선택한 중단 조건도 확인 전까지 유지한다.
                        with self._transaction() as db:
                            db.execute(
                                "INSERT OR IGNORE INTO fail_fast SELECT id "
                                "FROM recovered_failures WHERE id=?", (outcome.entry_id,)
                            )
                    raise outcome
                # 다른 그룹의 손상 때문에 방금 확정된 정지 결과가 가려지지 않게 한다.
                self._recover_groups(wait=False, on_error=on_group_error)
                entry = self._take(stop_on_error)
                if entry is None:
                    yield None
                    return
                try:
                    job = self._job(entry.region, entry.workflow_id)
                    data = _inactive_record(job)
                    if _digest(data) != entry.input_digest:
                        raise ValueError(
                            "등록 후 실험 명세가 변경됐습니다. 다시 등록하세요."
                        )
                    # 등록 뒤 수동 실행한 요청을 또 실행하지 않는다.
                    if (
                        data["status"] == "completed"
                        or data["attempt"] != entry.queued_attempt
                    ):
                        self._reconcile(entry)
                        continue
                except BlockingIOError:
                    # 다른 실행이 끝난 뒤 다음 소비자가 결과를 확인하도록 남긴다.
                    raise
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self._finish(entry, "failed", str(exc))
                    if raise_on_invalid:
                        raise InvalidQueueEntry(
                            f"{entry.workflow_id} · {redact_user_home(str(exc))}"
                        ) from exc
                    continue

                token = _claim.set((job, entry.id))
                try:
                    yield job
                except Exception as exc:
                    self._reconcile(entry, error=exc)
                    raise
                else:
                    self._reconcile(entry)
                finally:
                    _claim.reset(token)
                return
