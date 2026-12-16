"""원격 대시보드의 수동 복구 접수. Actions 실행 이력이 재시작 후에도 기준이다."""

import hmac
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Lock

from ai_backend.collection.sources import KST

COOLDOWN = timedelta(minutes=5)
MAX_WAITING = 2
TITLE = re.compile(
    r"누락 검사 및 복구 (\d{4}-\d{2}-\d{2}) ~ (\d{4}-\d{2}-\d{2}) \(KST\)(?: · op-([a-f0-9]{20}))?"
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


def _operator(token, email):
    # 공개 실행 제목에는 이메일을 넣지 않는다. 인증·권한 검사는 웹 세션에서 수행한다.
    return hmac.digest(
        token.encode(), ("recovery:" + email.lower()).encode(), "sha256"
    ).hex()[:20]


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
                    *match.groups(),
                    datetime.fromisoformat(run["created_at"]).astimezone(KST),
                    run["status"],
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


class RecoveryQueue:
    def __init__(self):
        self.lock = Lock()
        self.recent: dict[int, Entry] = {}

    def submit(self, request, workflow, token, start, end, email, operators):
        # 단일 웹 프로세스의 여러 세션이 동시에 목록을 읽고 둘 다 제출하지 않게 한다.
        with self.lock:
            owners = {_operator(token, member): member for member in operators}
            owner = _operator(token, email)
            if owner not in owners:
                raise ValueError("수집 복구는 지정된 운영자만 실행할 수 있습니다.")
            runs = {r.run_id: r for r in _history(request, workflow)}
            now = datetime.now(KST)
            # 접수 응답 직후 목록에 나타나지 않는 실행도 중복 제출에서 보호한다.
            for run_id, entry in list(self.recent.items()):
                if run_id in runs:
                    del self.recent[run_id]
                elif now >= entry.created + COOLDOWN:
                    state = request(f"/runs/{run_id}")["status"]
                    if state == "completed":
                        del self.recent[run_id]
                    else:
                        runs[run_id] = Entry(
                            run_id,
                            entry.start,
                            entry.end,
                            entry.owner,
                            entry.created,
                            state,
                        )
                else:
                    runs[run_id] = entry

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
            if sum(r.state != "in_progress" for r in active) >= MAX_WAITING:
                raise ValueError(
                    "수동 복구 2건이 대기 중입니다. 대기 작업이 시작된 후 다시 요청하세요."
                )

            data = request(
                f"/workflows/{workflow}/dispatches",
                {
                    "ref": "develop",
                    "inputs": {
                        "start": str(start),
                        "end": str(end),
                        "operator_key": owner,
                    },
                },
            )
            run_id = int(data["workflow_run_id"])
            created = datetime.now(KST)
            self.recent[run_id] = Entry(
                run_id, str(start), str(end), owner, created, "queued"
            )
            return Ticket(run_id, email, created + COOLDOWN, False)
