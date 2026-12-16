"""원격 복구 POST와 GitHub 실행 목록 사이의 공백을 공유 Drive에 기록한다."""

from datetime import date
from uuid import uuid4

from pydantic import AwareDatetime, Field

from .auth import DriveError
from .job_schema import Record
from .job_store import JobStore, digest, valid_id


class Intent(Record):
    key: str = Field(pattern=r"^[0-9a-f]{32}$")
    owner: str = Field(pattern=r"^[0-9a-f]{20}$")
    start: date
    end: date
    created: AwareDatetime
    reply_id: str


class RecoveryJournal:
    """응답을 못 받은 요청과 GitHub가 명시적으로 거절한 요청을 구별한다."""

    def __init__(self, store: JobStore):
        self.store = store
        self.folder = store._folder(store.root, "recovery_requests", initialize=True)[
            "id"
        ]

    def _write(self, file_id, name, raw, **labels):
        attrs = {"recovery": "1", "sha256": digest(self.folder, name, raw), **labels}
        self.store.append_json(self.folder, file_id, name, raw, attrs)

    def reserve(self, owner, start, end, now):
        item = Intent(
            key=uuid4().hex,
            owner=owner,
            start=start,
            end=end,
            created=now,
            reply_id=self.store._new_id(),
        )
        self._write(
            self.store._new_id(),
            f"pending-{item.key}.json",
            item.model_dump_json().encode(),
            key=item.key,
        )
        return item

    def finish(self, item, run_id):
        # 0은 접수되지 않았다는 응답을 실제로 받은 경우에만 사용한다.
        self._write(
            valid_id(item.reply_id),
            f"reply-{item.key}.json",
            str(run_id).encode(),
            key=item.key,
            run=str(run_id),
        )

    def entries(self, listed):
        pending, replies = {}, {}
        for file in self.store._children(self.folder):
            props = file.get("appProperties") or {}
            if props.get("recovery") != "1":
                continue
            key = props.get("key")
            reply = "run" in props
            name = "reply" if reply else "pending"
            group = replies if reply else pending
            if not key or file["name"] != f"{name}-{key}.json" or key in group:
                raise DriveError("복구 접수 기록의 이름과 중복 여부를 확인하세요.")
            group[key] = file
        for key, file in pending.items():
            reply = replies.get(key)
            run_id = None
            if reply:
                props = reply["appProperties"]
                raw = props["run"].encode()
                if not raw.isdigit() or props["sha256"] != digest(
                    self.folder, reply["name"], raw
                ):
                    raise DriveError("복구 응답 기록을 확인하세요.")
                run_id = int(raw)
                if not run_id or run_id in listed:
                    continue
            item = self.store._read(self.folder, file, Intent)
            if item.key != key or (reply and reply["id"] != item.reply_id):
                raise DriveError("복구 접수와 응답 기록이 일치하지 않습니다.")
            yield item, run_id
