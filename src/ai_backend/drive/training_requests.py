"""웹에서 공유 학습셋을 선택하고 작업을 등록한다. 로컬 파일이나 학습기를 열지 않는다."""

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import batched
from typing import Literal, get_args

from pydantic import ValidationError

from ai_backend.features.profile_versions import (
    LEGACY_ESTIMATED_SUFFIX,
    LEGACY_ESTIMATED_TARGET_BASIS,
    LEGACY_NOTICE,
)
from ai_backend.training.prediction_horizons import PredictionHorizon

from .auth import Client, DriveError
from .client import FOLDER, Conflict
from .job_schema import MONTH_PATTERN, PROFILE_PATTERN, Request, Training
from .job_store import WORKER, JobStore, valid_id

ModelRoot = Literal["models", "regions/seoul/models"]
REQUIRED = ("manifest.json", "features.parquet", "targets.parquet")


class TrainingStore(JobStore):
    """학습셋 본문을 내려받지 않고 선택 가능한 월과 파일 버전을 확인한다."""

    def _folders(self, parent, pattern):
        return self._checked_folders(self._children(parent), pattern)

    @staticmethod
    def _checked_folders(items, pattern):
        folders = {}
        for item in items:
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
                "id,parents,name,mimeType,size,sha256Checksum",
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

    def _shared_folder(self, name):
        # Mirror RegionPaths: a legacy result folder wins until it is moved.
        # 한 번 조회한 전체 페이지에서 실제로 선택할 분기만 검증한다.
        items = [item for item in self._children(self.root) if item["name"] in (name, "regions")]
        legacy = self._checked_folders(items, re.escape(name))
        if name in legacy:
            return legacy[name]
        regions = self._checked_folders(items, "regions")
        if "regions" in regions:
            area = self._folders(regions["regions"], "seoul").get("seoul")
            if area:
                return self._folders(area, name).get(name)
        return None

    def _profiles(self, selection, max_minutes=60):
        root = self._shared_folder("training_sets")
        if not root:
            return
        minutes = selection.max_minutes if selection else max_minutes
        if name := PredictionHorizon(minutes).dataset_folder:
            root = self._folders(root, name).get(name)
            if not root:
                return
        for profile, folder in sorted(self._folders(root, PROFILE_PATTERN).items()):
            if profile.endswith(LEGACY_ESTIMATED_SUFFIX):
                continue
            if selection and profile != selection.profile:
                continue
            months = self._folders(folder, MONTH_PATTERN)
            if selection:
                selected = selection.training_months + selection.validation_months
                months = {month: months[month] for month in selected if month in months}
            ready = dict(self._complete(months))
            if ready:
                yield profile, ready

    def datasets(self, selection: Training | None = None, *, max_minutes=60):
        result = {}
        for profile, months in self._profiles(selection, max_minutes):
            # 목록은 폴더명으로 거르고, 접수할 때만 선택한 월의 명세를 대조한다.
            if selection:
                for month, files in months.items():
                    file_id = valid_id(files["manifest.json"].get("id"))
                    try:
                        manifest = json.loads(self._get(file_id, alt="media"))
                    except (ValueError, RecursionError):
                        raise DriveError(f"{month} 학습셋 명세를 읽을 수 없습니다.") from None
                    if not isinstance(manifest, dict):
                        raise DriveError(f"{month} 학습셋 명세 형식이 잘못됐습니다.")
                    if manifest.get("target_basis") == LEGACY_ESTIMATED_TARGET_BASIS:
                        raise DriveError(f"{month} {LEGACY_NOTICE}")
            result[profile] = tuple(sorted(months))
        return result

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

    def published(
        self, algorithm, run_id, expected, max_minutes=60, *, model_root: ModelRoot | None = None
    ):
        """동기화 폴더에 저장한 실행이 팀 Drive API에서도 동일한지 확인한다."""
        base, *parts = PredictionHorizon(max_minutes).model_parts
        if model_root is None:
            # 게시 위치를 기록하지 않은 구버전 복구 파일만 기존 탐색 규칙을 사용한다.
            folder = self._shared_folder(base)
        else:
            if model_root not in get_args(ModelRoot):
                raise ValueError("모델 게시 위치를 확인하세요.")
            folder = self.root
            parts = [*model_root.split("/"), *parts]
        if not folder:
            return False
        for name in (*parts, algorithm, run_id):
            folder = self._folders(folder, re.escape(name)).get(name)
            if not folder:
                return False
        artifacts = self._folders(folder, "artifacts").get("artifacts")
        if not artifacts:
            return False
        found = {}
        for parent, prefix in ((folder, ""), (artifacts, "artifacts/")):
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
        return found == expected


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

    def datasets(self, max_minutes=60):
        with open_store() as store:
            return (
                store.datasets(max_minutes=max_minutes)
                if max_minutes != 60
                else store.datasets()
            )

    def history(self, worker):
        self._check_worker(worker)
        with open_store() as store:
            return store.list_jobs(worker)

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
