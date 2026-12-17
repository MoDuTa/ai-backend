"""웹에서 공유 학습셋을 선택하고 작업을 등록한다. 로컬 파일이나 학습기를 열지 않는다."""

import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import batched

from pydantic import ValidationError

from .auth import Client, DriveError
from .client import FOLDER, Conflict
from .job_schema import MONTH_PATTERN, PROFILE_PATTERN, Request, Training
from .job_store import WORKER, JobStore, valid_id

REQUIRED = ("manifest.json", "features.parquet", "targets.parquet")


class PublicationError(ValueError):
    """경로 등 비공개 정보를 포함하지 않는 게시 복구 안내."""


class TrainingStore(JobStore):
    """학습셋 본문을 내려받지 않고 선택 가능한 월과 파일 버전을 확인한다."""

    def _folders(self, parent, pattern):
        folders = {}
        for item in self._children(parent):
            name = item["name"]
            if not re.fullmatch(pattern, name):
                continue
            if name in folders or item["mimeType"] != FOLDER:
                raise DriveError("학습셋 경로에 중복 이름이나 바로가기가 있습니다.")
            folders[name] = valid_id(item["id"])
        return folders

    def _complete(self, months):
        # 월별로 API를 호출하지 않도록 여러 부모 폴더를 한 번에 검색한다.
        names = " or ".join(f"name = '{name}'" for name in REQUIRED)
        for group in batched(months.items(), 16):
            by_id = {folder: month for month, folder in group}
            parents = " or ".join(f"'{folder}' in parents" for folder in by_id)
            files = defaultdict(dict)
            for item in self._list_items(
                f"({parents}) and ({names})",
                "parents,name,mimeType,size,sha256Checksum",
            ):
                for parent in item.get("parents", []):
                    if parent not in by_id or item["name"] not in REQUIRED:
                        continue
                    name = item["name"]
                    valid = (
                        name not in files[parent]
                        and not item["mimeType"].startswith(
                            "application/vnd.google-apps."
                        )
                        and int(item.get("size") or 0) > 0
                    )
                    files[parent][name] = item if valid else None
            for folder, month in by_id.items():
                if all(files[folder].get(key) for key in REQUIRED):
                    yield month, files[folder]

    def _profiles(self, selection):
        root = self._folders(self.root, "training_sets").get("training_sets")
        if not root:
            return
        for profile, folder in sorted(self._folders(root, PROFILE_PATTERN).items()):
            if selection and profile != selection.profile:
                continue
            months = self._folders(folder, MONTH_PATTERN)
            if selection:
                selected = selection.training_months + selection.validation_months
                months = {month: months[month] for month in selected if month in months}
            ready = dict(self._complete(months))
            if ready:
                yield profile, ready

    def datasets(self, selection: Training | None = None):
        return {
            profile: tuple(sorted(months))
            for profile, months in self._profiles(selection)
        }

    def input_versions(self, selection: Training) -> dict[str, dict[str, str]]:
        """Worker가 실제로 읽은 월별 사본을 Drive의 SHA-256과 대조하기 위한 값."""
        ready = dict(self._profiles(selection)).get(selection.profile, {})
        versions = {}
        for month in selection.training_months + selection.validation_months:
            if month not in ready:
                raise ValueError(
                    f"{month} 공유 학습셋 파일이 누락되었거나 중복됐습니다."
                )
            versions[month] = {
                name: item.get("sha256Checksum", "")
                for name, item in ready[month].items()
            }
            if not all(
                re.fullmatch("[a-f0-9]{64}", value)
                for value in versions[month].values()
            ):
                raise ValueError(f"{month} 공유 학습셋의 체크섬이 없습니다.")
        return versions

    def published(self, algorithm, run_id, expected):
        """동기화 폴더에 저장한 실행이 팀 Drive API에서도 동일한지 확인한다."""
        return self.publication_files(algorithm, run_id, expected) == expected

    def publication_files(self, algorithm, run_id, expected):
        """파일 부재와 기존 파일의 불일치를 구별한다. 중복 이름은 복구하지 않는다."""
        folder = self.root
        for name in ("models", algorithm, run_id):
            folder = self._folders(folder, re.escape(name)).get(name)
            if not folder:
                return {}
        artifacts = self._folders(folder, "artifacts").get("artifacts")
        found = {}
        for parent, prefix in ((folder, ""), (artifacts, "artifacts/")):
            if not parent:
                continue
            for item in self._list_items(
                f"'{parent}' in parents", "name,sha256Checksum"
            ):
                key = prefix + item["name"]
                if key in expected:
                    if key in found:
                        raise DriveError(
                            "공유 모델 폴더에 같은 이름의 결과가 중복됩니다."
                        )
                    found[key] = item.get("sha256Checksum")
        return found


@contextmanager
def open_store() -> Iterator[TrainingStore]:
    # NiceGUI의 I/O 스레드마다 독립적인 HTTP 세션을 만들고 작업 후 닫는다.
    with Client.load(jobs=True).session() as session:
        yield TrainingStore(session)


def worker_ids(setting: str) -> tuple[str, ...]:
    try:
        return tuple(
            dict.fromkeys(
                WORKER.validate_python(s.strip())
                for s in setting.split(",")
                if s.strip()
            )
        )
    except ValidationError:
        raise DriveError(
            "MODUTA_WORKER_IDS의 PC ID는 영문 소문자, 숫자, 밑줄, 하이픈을 사용하세요."
        ) from None


class TrainingService:
    """서버에서 실행 PC 허용 목록과 요청자 권한을 확인한다."""

    def __init__(self, workers: tuple[str, ...]):
        self.workers = workers

    def _check_worker(self, worker):
        if worker not in self.workers:
            raise DriveError("서버에 등록된 실행 PC를 선택하세요.")

    def datasets(self):
        with open_store() as store:
            return store.datasets()

    def history(self, worker):
        self._check_worker(worker)
        with open_store() as store:
            return store.list_jobs(worker)

    def cancel(self, worker, operator, job):
        self._check_worker(worker)
        with open_store() as store:
            request, status = store.get(worker, job)
            if request.operator_id != operator or status.state != "queued":
                raise DriveError("본인이 등록한 대기 중 요청만 취소할 수 있습니다.")
            return store.update(
                worker,
                job,
                revision=0,
                state="cancelled",
                progress=0,
                message="요청자 취소",
            )

    def progress(self, worker, jobs):
        self._check_worker(worker)
        with open_store() as store:
            return [store.get(worker, job) for job in jobs]

    def prepare(self, worker, operator, training):
        self._check_worker(worker)
        try:
            training.check_submission()
        except ValueError as exc:
            raise DriveError(str(exc)) from None
        with open_store() as store:
            months = store.datasets(training).get(training.profile, ())
            if set(training.training_months + training.validation_months) != set(
                months
            ):
                raise DriveError(
                    "선택한 학습셋 일부가 없거나 아직 동기화 중입니다. 목록을 새로고침하세요."
                )
            return Request(
                job_id=store.reserve(),
                worker_id=worker,
                operator_id=operator,
                training=training,
            )

    def prepare_task(self, worker, operator, task):
        self._check_worker(worker)
        with open_store() as store:
            return Request(
                job_id=store.reserve(),
                worker_id=worker,
                operator_id=operator,
                kind="task",
                operation=task,
            )

    def publish(self, request: Request):
        self._check_worker(request.worker_id)
        with open_store() as store:
            try:
                store.submit(request)
            except Conflict:
                # 저장 직후 응답이 끊긴 경우 같은 ID로 확인해 추가 학습 요청을 방지한다.
                saved, _ = store.get(request.worker_id, request.job_id)
                if saved != request:
                    raise DriveError(
                        "이미 다른 요청이 같은 작업 ID를 사용 중입니다."
                    ) from None
