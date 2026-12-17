"""원격 대시보드의 수동 복구 접수. Actions 실행 이력이 재시작 후에도 기준이다."""

import hmac
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Lock

from ai_backend.collection.sources import KST
from ai_backend.drive.recovery_journal import RecoveryJournal
from ai_backend.drive.training_requests import open_store

COOLDOWN = timedelta(minutes=5)
MAX_WAITING = 2
TITLE = re.compile(
    r"누락 검사 및 복구 (\d{4}-\d{2}-\d{2}) ~ (\d{4}-\d{2}-\d{2}) \(KST\)(?: · op-([a-f0-9]{20})(?:[.]([a-f0-9]{32}))?)?"
)


@dataclass(frozen=True)
class Ticket:
    run_id: int
    requester: str
    retry_at: datetime
    duplicate: bool


@dataclass(frozen=True)
class Entry:
    run_id: int
    start: str
    end: str
    owner: str | None
    created: datetime
    state: str
    key: str | None = None


def _operator(token, email):
    # 공개 실행 제목에는 이메일을 넣지 않는다. 인증·권한 검사는 웹 세션에서 수행한다.
    return hmac.digest(
        token.encode(), ("recovery:" + email.lower()).encode(), "sha256"
    ).hex()[:20]


class RunNotFound(ValueError):
    """단건 조회만 404인 실행. 완료나 접수 거절로 단정할 수 없다."""


def run_created_at(run):
    created = datetime.fromisoformat(run["created_at"])
    if created.tzinfo is None:
        raise ValueError("복구 실행 생성 시각의 시간대를 확인하세요.")
    return created.astimezone(KST)


def _history(request, workflow):
    page = 1
    while True:
        result = request(
            f"/workflows/{workflow}/runs?branch=develop&event=workflow_dispatch&per_page=100&page={page}"
        )
        for run in result["workflow_runs"]:
            title = run["display_title"]
            if title == "최근 24시간 기상 누락 검사 및 복구":
                continue
            match = TITLE.fullmatch(title)
            if match:
                yield Entry(
                    int(run["id"]),
                    *match.groups()[:3],
                    run_created_at(run),
                    run["status"],
                    match[4],
                )
            elif run["status"] != "completed":
                raise ValueError(
                    "분류할 수 없는 복구 요청이 있습니다. Actions 이력을 확인하세요."
                )
        if page * 100 >= result["total_count"]:
            return
        if not result["workflow_runs"]:
            raise ValueError(
                "복구 실행 이력을 끝까지 확인하지 못했습니다. 잠시 후 다시 확인하세요."
            )
        page += 1


class DispatchRejected(ValueError):
    """GitHub가 접수를 명시적으로 거절했다."""


def _reconcile(journal, runs, request, now):
    by_key = {entry.key: entry for entry in runs.values() if entry.key}
    unknown = []
    unlisted = []
    for item, run_id, completed_run_created in journal.entries(runs, now - COOLDOWN):
        if completed_run_created is not None:
            # GitHub에서 이미 삭제됐어도 운영자별 접수 간격은 지킨다.
            runs[run_id] = Entry(
                run_id,
                str(item.start),
                str(item.end),
                item.owner,
                completed_run_created,
                "completed",
                item.key,
            )
            continue
        if run := by_key.get(item.key):
            if (run.start, run.end, run.owner) != (
                str(item.start),
                str(item.end),
                item.owner,
            ):
                raise ValueError("복구 실행과 제출 조건이 일치하지 않습니다.")
            if run_id is None:
                journal.finish(item, run.run_id)
            elif run_id != run.run_id:
                raise ValueError("복구 실행 ID를 확인하세요.")
            if run.state == "completed":
                journal.complete(item, run.run_id, run.created)
            continue
        if run_id is None:
            unknown.append(item)
            continue
        if run_id in runs:
            raise ValueError("복구 실행의 요청 식별자를 확인하세요.")
        state = "queued"
        created = item.created
        if now >= item.created + COOLDOWN:
            # 전체 목록에서 빠진 실행만 단건 조회한다. 조회 장애와 404는 구별한다.
            try:
                detail = request(f"/runs/{run_id}")
            except RunNotFound:
                unlisted.append((item, run_id))
                continue
            if int(detail["id"]) != run_id:
                raise ValueError("복구 실행 ID를 확인하세요.")
            state = detail["status"]
            created = run_created_at(detail)
            if state == "completed":
                journal.complete(item, run_id, created)
        runs[run_id] = Entry(
            run_id,
            str(item.start),
            str(item.end),
            item.owner,
            created,
            state,
            item.key,
        )
    return unknown, unlisted


class RecoveryQueue:
    def __init__(self):
        self.lock = Lock()

    def record_completion(self, run_id, created):
        # 신규 접수와 여러 화면의 완료 조회가 같은 기록을 중복 저장하지 않게 한다.
        with self.lock, open_store() as store:
            journal = RecoveryJournal(store)
            for item, _, _ in journal.entries(
                {}, datetime.now(KST) - COOLDOWN, only_run_id=run_id
            ):
                journal.complete(item, run_id, created)

    def submit(self, request, workflow, token, start, end, email, operators):
        # 단일 웹 프로세스의 여러 세션이 동시에 목록을 읽고 둘 다 제출하지 않게 한다.
        with self.lock, open_store() as store:
            owners = {_operator(token, member): member for member in operators}
            owner = _operator(token, email)
            if owner not in owners:
                raise ValueError("수집 복구는 지정된 운영자만 실행할 수 있습니다.")
            runs = {r.run_id: r for r in _history(request, workflow)}
            now = datetime.now(KST)
            journal = RecoveryJournal(store)
            unknown, unlisted = _reconcile(journal, runs, request, now)
            # 목록과 단건 조회에서 모두 사라진 실행은 대기 건수에 누적하지 않는다.
            # 접수 기록은 남겨 다음 대조 때 다시 확인하고 관련 요청의 재전송은 막는다.
            for item, run_id in unlisted:
                if (item.start, item.end) == (start, end) or item.owner == owner:
                    raise ValueError(
                        f"복구 실행 #{run_id} 확인 불가 (404) · 요청 {item.key} · "
                        "관리자가 이력과 권한을 확인할 때까지 같은 운영자 또는 기간의 재접수를 보류합니다."
                    )
            for item in unknown:
                if (item.start, item.end) == (start, end) or item.owner == owner:
                    raise ValueError(
                        f"복구 접수 미확정 ({item.start} ~ {item.end}) · 요청 {item.key} · Actions 이력 확인 전까지 재전송을 보류합니다."
                    )

            active = [r for r in runs.values() if r.state != "completed"]
            for run in active:
                if (run.start, run.end) == (str(start), str(end)):
                    return Ticket(
                        run.run_id,
                        owners.get(run.owner, "기존 운영자"),
                        run.created + COOLDOWN,
                        True,
                    )
            for run in active:
                if run.owner == owner:
                    raise ValueError(
                        f"내 복구 요청 #{run.run_id} ({run.start} ~ {run.end})이 대기 또는 진행 중입니다. 완료 후 {run.created + COOLDOWN:%m/%d %H:%M:%S} KST부터 다시 요청할 수 있습니다."
                    )
            retry_at = max(
                (r.created + COOLDOWN for r in runs.values() if r.owner == owner),
                default=now,
            )
            if retry_at > now:
                raise ValueError(
                    f"운영자별 요청 간격은 5분입니다. {retry_at:%m/%d %H:%M:%S} KST부터 다시 요청하세요."
                )
            if (
                len(unknown) + sum(r.state != "in_progress" for r in active)
                >= MAX_WAITING
            ):
                raise ValueError(
                    "수동 복구 2건이 대기 중입니다. 대기 작업이 시작된 후 다시 요청하세요."
                )

            item = journal.reserve(owner, start, end, now)
            try:
                data = request(
                    f"/workflows/{workflow}/dispatches",
                    {
                        "ref": "develop",
                        "inputs": {
                            "start": str(start),
                            "end": str(end),
                            "operator_key": f"{owner}.{item.key}",
                        },
                    },
                )
                run_id = int(data["workflow_run_id"])
                if run_id <= 0:
                    raise ValueError
            except DispatchRejected:
                journal.finish(item, 0)
                raise
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(
                    f"복구 접수 미확정 · 요청 {item.key} · Actions 이력을 다시 확인하세요."
                ) from exc
            journal.finish(item, run_id)
            return Ticket(run_id, email, now + COOLDOWN, False)
