"""작업별 JSON을 새 파일로만 게시한다. 같은 차수의 쓰기는 같은 Drive ID를 사용한다."""

import hashlib
import json
import re
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from .auth import DriveError
from .client import FILES, FOLDER, Drive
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

    def _folder(self, parent, name, create):
        matches = [item for item in self._children(parent) if item["name"] == name]
        if not matches:
            if not create:
                return None
            self.check_job_access()
            result = self._request(
                "POST",
                FILES,
                CREATE,
                json={
                    "name": name,
                    "parents": [parent],
                    "mimeType": FOLDER,
                    "appProperties": MARKER,
                },
            )
            # Drive는 같은 이름의 폴더를 허용하므로 동시 생성 여부를 확인한다.
            found = self._folder(parent, name, False)
            if not found or found != result.get("id"):
                raise DriveError(
                    "작업 폴더 생성을 확인할 수 없습니다. 다시 조회하세요."
                )
            return found
        if (
            len(matches) != 1
            or matches[0]["mimeType"] != FOLDER
            or matches[0].get("appProperties") != MARKER
        ):
            raise DriveError(
                "동명 폴더가 중복되거나 앱에서 생성한 작업 폴더가 아닙니다."
            )
        return valid_id(matches[0]["id"])

    def _worker(self, worker, create=False):
        WORKER.validate_python(worker)
        jobs = self._folder(self.root, "jobs", create)
        return self._folder(jobs, worker, create) if jobs else None

    def _path(self, worker, job, create=False):
        JOB_ID.validate_python(job)
        area = self._worker(worker, create)
        folder = self._folder(area, job, create) if area else None
        if not folder:
            raise DriveError("지정한 PC에 해당 작업이 없습니다.")
        return folder

    def _append(self, folder, file_id, record):
        self.check_job_access()
        name = (
            "request.json"
            if isinstance(record, Request)
            else f"status-{record.revision:06d}.json"
        )
        raw = record.model_dump_json().encode()
        attrs = {**MARKER, "sha256": digest(folder, name, raw)}
        if isinstance(record, Request) or record.state not in TERMINAL:
            attrs["nextId"] = self._new_id()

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
        folder = self._path(request.worker_id, request.job_id, create=True)
        self._append(folder, request.job_id.removeprefix("job-"), request)

    def _read(self, folder, file, schema):
        raw = self._get(file["id"], alt="media")
        if file["appProperties"].get("sha256") != digest(folder, file["name"], raw):
            raise DriveError("작업 파일의 내용 또는 경로가 변경되었습니다.")
        try:
            return schema.model_validate_json(raw)
        except ValidationError:
            raise DriveError("저장된 작업 파일의 형식을 확인하세요.") from None

    def _snapshot(self, worker, job, folder):
        # 목록에 포함된 앱 전용 속성으로 누락·중복을 검사하고 요청과 최신 상태만 내려받는다.
        files = sorted(self._children(folder), key=lambda item: item["name"])
        if not files:
            raise PendingUpload("게시가 끝나지 않은 작업입니다.")
        expected = job.removeprefix("job-")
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
        folders = list(self._children(area))
        if len({item["name"] for item in folders}) != len(folders):
            raise DriveError("중복된 작업 폴더가 있습니다.")
        jobs = []
        for folder in folders:
            if folder.get("appProperties") != MARKER or folder["mimeType"] != FOLDER:
                continue
            job = JOB_ID.validate_python(folder["name"])
            if job in skip:
                continue
            try:
                request, status, _ = self._snapshot(worker, job, valid_id(folder["id"]))
            except PendingUpload:
                # 등록 도중이거나 전송이 끊긴 빈 폴더는 실행 대상에 포함하지 않는다.
                continue
            jobs.append((request, status))
        return sorted(jobs, key=lambda row: row[0].created_at, reverse=True)

    def update(
        self, worker, job, *, revision, state, progress, message="", run_id=None
    ):
        folder = self._path(worker, job)
        request, current, next_id = self._snapshot(worker, job, folder)
        updated = current.advance(revision, state, progress, message, run_id)
        if state == "succeeded" and request.kind == "train" and not run_id:
            raise DriveError("학습 완료 시 결과 모델의 run_id가 필요합니다.")
        self._append(folder, next_id, updated)
        return updated
