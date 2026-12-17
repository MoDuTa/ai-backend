"""작업별 JSON을 새 파일로만 게시한다. 같은 차수의 쓰기는 같은 Drive ID를 사용한다."""

import hashlib
import json
import re
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from .auth import DriveError
from .client import FILES, FOLDER, Conflict, Drive
from .job_schema import TERMINAL, JobId, Request, Status, Worker

UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
JSON = "application/json"
MARKER = {"modutaJobs": "1"}
CREATE = {"supportsAllDrives": "true", "fields": "id,parents"}
WORKER = TypeAdapter(Worker)
JOB_ID = TypeAdapter(JobId)


class PendingUpload(DriveError):
    """폴더만 생성되고 아직 요청 파일이 게시되지 않았다."""


def digest(folder, name, raw):
    # 다른 작업 폴더에서 옮겨온 파일과 Drive에서 수동 편집한 파일을 거른다.
    return hashlib.sha256(f"{folder}/{name}\n".encode() + raw).hexdigest()


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{10,128}", value):
        raise DriveError("작업 기록용 Drive ID가 올바르지 않습니다.")
    return value


def folder_version(request: Request) -> str:
    """구버전은 modutaJobs=1 폴더만 열므로 확장 요청은 폴더 생성부터 구분한다."""
    spec = request.training
    if request.operation or (
        spec
        and (
            spec.settings is not None
            or spec.metric != "mae"
            or spec.tuning_months
            or spec.description
        )
    ):
        return "2"
    return "1"


# Drive 요청과 구버전 Worker의 로컬 처리 기록에 같은 필드만 남긴다.
V1_REQUEST_EXCLUDE = {
    "operation": True,
    "training": {
        "description",
        "metric",
        "settings",
        "tuning_months",
        "tuning_reference",
    },
}


def record_bytes(record: Request | Status) -> bytes:
    if isinstance(record, Status):
        return record.model_dump_json(
            exclude={"result"} if record.result is None else set()
        ).encode()
    if folder_version(record) == "1":
        # probe의 training=null은 기존 파서의 필수 필드이므로 유지한다.
        return record.model_dump_json(exclude=V1_REQUEST_EXCLUDE).encode()
    return record.model_dump_json().encode()


class JobStore(Drive):
    def _new_id(self):
        result = self._get("generateIds", count=1, space="drive")
        ids = result.get("ids")
        if not isinstance(ids, list) or len(ids) != 1:
            raise DriveError("작업 기록용 Drive ID를 발급받지 못했습니다.")
        return valid_id(ids[0])

    def reserve(self):
        """재시도할 때 같은 요청 ID를 사용하도록 전송 전에 호출한다."""
        self.check_job_access()
        return "job-" + self._new_id()

    def _unique(self, matches, *, job=False):
        """이전 동시 생성으로 생긴 빈 폴더는 무시하되 분산된 기록을 임의로 합치지 않는다."""
        if not matches:
            return None
        for item in matches:
            valid_id(item["id"])
            props = item.get("appProperties") or {}
            expected = MARKER
            if job and "requestId" in props:
                if item["name"] != "job-" + item["id"]:
                    raise DriveError("작업 폴더 ID가 요청 ID와 다릅니다.")
                version = props.get("modutaJobs")
                if version not in ("1", "2"):
                    raise DriveError("지원하지 않는 작업 폴더 형식입니다.")
                expected = {
                    "modutaJobs": version,
                    "requestId": valid_id(props["requestId"]),
                }
            if item["mimeType"] != FOLDER or props != expected:
                raise DriveError("앱에서 생성한 작업 폴더가 아닙니다.")
        if len(matches) == 1:
            return matches[0]
        used = [
            item
            for item in matches
            if next(iter(self._children(item["id"])), None) is not None
        ]
        if len(used) > 1:
            raise DriveError(
                "중복된 작업 폴더 여러 곳에 기록이 있습니다. 폴더 ID와 내용을 확인하세요."
            )
        return used[0] if used else min(matches, key=lambda item: item["id"])

    def _folder(self, parent, name, *, initialize=False, job=False, version="1"):
        def lookup():
            return self._unique(
                [item for item in self._children(parent) if item["name"] == name],
                job=job,
            )

        folder = lookup()
        if folder or not initialize:
            return folder

        self.check_job_access()
        meta = {
            "name": name,
            "parents": [parent],
            "mimeType": FOLDER,
            "appProperties": MARKER,
        }
        if job:
            # 같은 요청의 모든 재시도는 같은 폴더 ID를 쓴다. 폴더를 먼저 만든
            # 작성자가 고른 request.json ID도 재사용해 게시를 한 번만 허용한다.
            meta["id"] = valid_id(name.removeprefix("job-"))
            meta["appProperties"] = {"modutaJobs": version, "requestId": self._new_id()}
        try:
            result = self._request("POST", FILES, CREATE, json=meta)
        except Conflict:
            if not job:
                raise
            result = meta
        found = lookup()
        if (
            not found
            or found["id"] != result.get("id")
            or (job and found["id"] != meta["id"])
        ):
            raise DriveError("작업 폴더 생성을 확인할 수 없습니다. 다시 조회하세요.")
        return found

    def _worker(self, worker, *, initialize=False):
        WORKER.validate_python(worker)
        jobs = self._folder(self.root, "jobs", initialize=initialize)
        if not jobs:
            return None
        area = self._folder(jobs["id"], worker, initialize=initialize)
        return area["id"] if area else None

    def initialize(self, worker):
        """요청을 받기 전에 한 관리자가 PC별로 한 번 실행한다."""
        self.check_job_access()
        return self._worker(worker, initialize=True)

    def _path(self, worker, job, create=False, *, version="1"):
        JOB_ID.validate_python(job)
        area = self._worker(worker)
        if not area:
            raise DriveError(
                f"PC 작업 폴더가 없습니다. 먼저 jobs init --worker {worker} 명령을 실행하세요."
            )
        folder = self._folder(area, job, initialize=create, job=True, version=version)
        if not folder:
            raise DriveError("지정한 PC에 해당 작업이 없습니다.")
        return folder

    @staticmethod
    def _request_id(folder):
        # 기존 폴더는 job- 뒤에 request.json의 ID를 사용한다.
        return valid_id(
            folder["appProperties"].get(
                "requestId", folder["name"].removeprefix("job-")
            )
        )

    def _append(self, folder, file_id, record):
        self.check_job_access()
        name = (
            "request.json"
            if isinstance(record, Request)
            else f"status-{record.revision:06d}.json"
        )
        raw = record_bytes(record)
        attrs = {**MARKER, "sha256": digest(folder, name, raw)}
        if isinstance(record, Request) or record.state not in TERMINAL:
            attrs["nextId"] = self._new_id()

        self.append_json(folder, file_id, name, raw, attrs)

    def append_json(self, folder, file_id, name, raw, attrs):
        """선발급된 ID로 Drive에 JSON 한 건을 새로 만든다."""
        self.check_job_access()
        # 메타데이터와 본문을 한 요청으로 게시한다. 재전송 시 기존 ID는 409를 반환한다.
        meta = {
            "name": name,
            "parents": [folder],
            "id": valid_id(file_id),
            "mimeType": JSON,
            "appProperties": attrs,
        }
        boundary = uuid4().hex
        delimiter = f"--{boundary}".encode()
        part = b"\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
        body = (
            delimiter
            + part
            + json.dumps(meta).encode()
            + b"\r\n"
            + delimiter
            + part
            + raw
            + b"\r\n"
            + delimiter
            + b"--\r\n"
        )
        result = self._request(
            "POST",
            UPLOAD,
            {**CREATE, "uploadType": "multipart"},
            headers={"Content-Type": f"multipart/related; boundary={boundary}"},
            data=body,
        )
        if result.get("id") != file_id or result.get("parents") != [folder]:
            raise DriveError("게시한 작업 파일 ID 또는 저장 폴더를 확인할 수 없습니다.")

    def submit(self, request: Request):
        if request.training:
            request.training.check_submission()
        version = folder_version(request)
        folder = self._path(
            request.worker_id, request.job_id, create=True, version=version
        )
        if folder["appProperties"]["modutaJobs"] != version:
            raise Conflict("같은 ID가 다른 작업 형식으로 예약되었습니다.")
        self._append(folder["id"], self._request_id(folder), request)

    def _read(self, folder, file, schema):
        raw = self._get(file["id"], alt="media")
        if file["appProperties"].get("sha256") != digest(folder, file["name"], raw):
            raise DriveError("작업 파일의 내용 또는 경로가 변경되었습니다.")
        try:
            return schema.read_saved(raw)
        except ValidationError:
            raise DriveError("저장된 작업 파일의 형식을 확인하세요.") from None

    def _record_files(self, job_folder):
        folder = job_folder["id"]
        # 목록에 포함된 앱 전용 속성으로 누락·중복을 검사하고 요청과 최신 상태만 내려받는다.
        files = sorted(self._children(folder), key=lambda item: item["name"])
        if not files:
            raise PendingUpload("게시가 끝나지 않은 작업입니다.")
        expected = self._request_id(job_folder)
        for index, item in enumerate(files):
            name = "request.json" if not index else f"status-{index:06d}.json"
            props = item.get("appProperties", {})
            if (
                item["name"] != name
                or item["mimeType"] != JSON
                or item["id"] != expected
                or props.get("modutaJobs") != "1"
            ):
                raise DriveError("작업 기록이 중복되거나 누락된 상태입니다.")
            expected = props.get("nextId")

        return files, expected

    def first_publication_at(self, status: Status):
        """재시작 시 연속된 99% 기록을 거슬러 올라가 최초 게시 확인 시각을 찾는다."""
        folder = self._path(status.worker_id, status.job_id)
        files, _ = self._record_files(folder)
        if len(files) != status.revision + 1:
            raise Conflict("게시 상태가 변경되었습니다. 다시 조회하세요.")
        first = status.updated_at
        for revision in range(status.revision - 1, 0, -1):
            previous = self._read(folder["id"], files[revision], Status)
            if (previous.worker_id, previous.job_id, previous.revision) != (
                status.worker_id,
                status.job_id,
                revision,
            ):
                raise DriveError(
                    "게시 이력의 PC, 작업 ID 또는 기록 차수가 일치하지 않습니다."
                )
            if previous.progress != 99:
                break
            first = previous.updated_at
        return first

    def _snapshot(self, worker, job, job_folder):
        folder = job_folder["id"]
        files, expected = self._record_files(job_folder)
        request = self._read(folder, files[0], Request)
        status = (
            self._read(folder, files[-1], Status)
            if len(files) > 1
            else Status(
                worker_id=worker,
                job_id=job,
                revision=0,
                state="queued",
                progress=0,
                updated_at=request.created_at,
            )
        )
        if (
            request.worker_id != worker
            or status.worker_id != worker
            or request.job_id != job
            or status.job_id != job
            or status.revision != len(files) - 1
        ):
            raise DriveError("작업 ID, 실행 PC 또는 기록 차수가 일치하지 않습니다.")
        if status.state not in TERMINAL:
            valid_id(expected)
        return request, status, expected

    def get(self, worker, job):
        request, status, _ = self._snapshot(worker, job, self._path(worker, job))
        return request, status

    def list_jobs(self, worker, *, skip=frozenset()):
        area = self._worker(worker)
        if not area:
            return []
        folders = {}
        for item in self._children(area):
            folders.setdefault(item["name"], []).append(item)
        jobs = []
        for name, matches in folders.items():
            if not any(
                (f.get("appProperties") or {}).get("modutaJobs") in ("1", "2")
                for f in matches
            ):
                continue
            job = JOB_ID.validate_python(name)
            if job in skip:
                continue
            folder = self._unique(matches, job=True)
            try:
                request, status, _ = self._snapshot(worker, job, folder)
            except PendingUpload:
                # 등록 도중이거나 전송이 끊긴 빈 폴더는 실행 대상에 포함하지 않는다.
                continue
            jobs.append((request, status))
        return sorted(jobs, key=lambda row: row[0].created_at, reverse=True)

    def update(
        self,
        worker,
        job,
        *,
        revision,
        state,
        progress,
        message="",
        run_id=None,
        result=None,
    ):
        folder = self._path(worker, job)
        request, current, next_id = self._snapshot(worker, job, folder)
        if result is not None and request.kind != "task":
            raise DriveError("확장 작업만 결과 본문을 저장할 수 있습니다.")
        if state == "succeeded" and request.kind == "task" and not result:
            raise DriveError("확장 작업 완료 시 결과 본문이 필요합니다.")
        updated = current.advance(revision, state, progress, message, run_id, result)
        if state == "succeeded" and request.kind == "train" and not run_id:
            raise DriveError("학습 완료 시 결과 모델의 run_id가 필요합니다.")
        self._append(folder["id"], next_id, updated)
        return updated
