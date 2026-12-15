"""웹에서 공유 학습셋을 선택하고 작업을 등록한다. 로컬 파일이나 학습기를 열지 않는다."""

import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import batched

from pydantic import ValidationError

from .auth import Client, DriveError
from .client import FOLDER, Conflict
from .job_schema import MONTH_PATTERN, PROFILE_PATTERN, Request, Training, consecutive
from .job_store import WORKER, JobStore, valid_id

REQUIRED = ("manifest.json", "features.parquet", "targets.parquet")


class TrainingStore(JobStore):
    """월별 공유본의 파일 이름과 크기만 조회한다. 본문·체크섬 검사는 실행 PC가 맡는다."""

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
                f"({parents}) and ({names})", "parents,name,mimeType,size"
            ):
                for parent in item.get("parents", []):
                    if parent not in by_id or item["name"] not in REQUIRED:
                        continue
                    name = item["name"]
                    files[parent][name] = (
                        name not in files[parent]
                        and not item["mimeType"].startswith(
                            "application/vnd.google-apps."
                        )
                        and int(item.get("size") or 0) > 0
                    )
            for folder, month in by_id.items():
                if all(files[folder].get(key) for key in REQUIRED):
                    yield month

    def datasets(self, selection: Training | None = None):
        root = self._folders(self.root, "training_sets").get("training_sets")
        if not root:
            return {}
        result = {}
        for profile, folder in sorted(self._folders(root, PROFILE_PATTERN).items()):
            if selection and profile != selection.profile:
                continue
            months = self._folders(folder, MONTH_PATTERN)
            if selection:
                selected = selection.training_months + selection.validation_months
                months = {month: months[month] for month in selected if month in months}
            ready = tuple(sorted(self._complete(months)))
            if ready:
                result[profile] = ready
        return result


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
    """서버가 사용할 수 있는 기능을 학습셋·이력 조회와 요청 등록으로 한정한다."""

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

    def prepare(self, worker, operator, training):
        self._check_worker(worker)
        if not consecutive(training.validation_months):
            raise DriveError("검증 월은 중간에 빠진 달 없이 선택하세요.")
        if len(training.title) > 80:
            raise DriveError("실행 제목은 80자 이내로 입력하세요.")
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
