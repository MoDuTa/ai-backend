"""Drive 기반 학습 요청 화면과 로컬 학습 모듈 간 경계를 검사한다."""

import asyncio
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from uuid import uuid4

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.drive import training_requests as remote
from ai_backend.drive.auth import DriveError
from ai_backend.drive.client import FOLDER, Conflict
from ai_backend.drive.job_schema import Status, Training
from ai_backend.drive.training_requests import (
    TrainingService,
    TrainingStore,
    worker_ids,
)
from ai_backend.ui.remote_dashboard import dashboard

PROFILE = "features-holidays-weather"
MONTHS = ("2024-01", "2024-02", "2024-03")


def test_no_local_training_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import ai_backend.ui.remote_dashboard
blocked = {'mlflow','prefect','catboost','lightgbm','xgboost','sklearn','duckdb','pyarrow','optuna',
           'ai_backend.training.train_model_c','ai_backend.ui.dashboard'}
assert not blocked.intersection(sys.modules), blocked.intersection(sys.modules)
""",
        ],
        check=True,
        timeout=45,
    )


class Catalog(TrainingStore):
    def __init__(self):
        self.root = "bike-test"
        self.months = [
            {"id": uuid4().hex, "mimeType": FOLDER, "name": m} for m in MONTHS
        ]
        self.profiles = [{"id": "profile00001", "name": PROFILE, "mimeType": FOLDER}]

    def _children(self, parent):
        return {
            self.root: [
                {"id": "training0001", "name": "training_sets", "mimeType": FOLDER}
            ],
            "training0001": self.profiles,
            "profile00001": self.months,
        }[parent]

    def _list_items(self, query, fields):
        assert "parents" in fields and "size" in fields
        for index, month in enumerate(self.months):
            if month["id"] not in query:
                continue
            for name in remote.REQUIRED:
                file = {
                    "parents": [month["id"]],
                    "name": name,
                    "mimeType": "application/octet-stream",
                    "size": "5",
                }
                if index == 0 and name == "manifest.json":
                    continue
                if index == 1 and name == "targets.parquet":
                    yield file
                yield file


def test_only_complete_and_unambiguous_months():
    store = Catalog()
    assert store.datasets() == {PROFILE: ("2024-03",)}
    store.months.append(store.months[2])
    with pytest.raises(DriveError, match="중복"):
        store.datasets()
    store.profiles[0]["mimeType"] = "application/vnd.google-apps.shortcut"
    with pytest.raises(DriveError, match="바로가기"):
        store.datasets()


class Queue:
    def __init__(self):
        self.months = MONTHS
        self.requests = {}
        self.lose_response = False

    def datasets(self, selection=None):
        if selection:
            selected = selection.training_months + selection.validation_months
            return {PROFILE: tuple(m for m in self.months if m in selected)}
        return {PROFILE: self.months}

    def reserve(self):
        return "job-" + uuid4().hex

    def submit(self, request):
        if request.job_id in self.requests:
            raise Conflict("같은 요청")
        self.requests[request.job_id] = request
        if self.lose_response:
            raise DriveError("응답이 끊겼습니다.")

    def get(self, worker, job):
        request = self.requests[job]
        assert worker == request.worker_id
        return request, Status(
            job_id=job, worker_id=worker, revision=0, state="queued", progress=0
        )

    def list_jobs(self, worker):
        return [
            self.get(worker, job)
            for job, r in self.requests.items()
            if r.worker_id == worker
        ]


@pytest.fixture
def queue(monkeypatch):
    store = Queue()

    @contextmanager
    def connect():
        yield store

    monkeypatch.setattr(remote, "open_store", connect)
    monkeypatch.setenv("MODUTA_OPERATOR_ID", "operator")
    return store


def test_server_checks_worker_and_rechecks_months(queue):
    assert worker_ids("desktop, laptop,desktop") == ("desktop", "laptop")
    with pytest.raises(DriveError):
        worker_ids("../other")
    service = TrainingService(("desktop",))
    training = Training(
        profile=PROFILE,
        training_months=("2024-01",),
        validation_months=("2024-02",),
        algorithm="lightgbm",
    )
    with pytest.raises(DriveError):
        service.prepare("unknown", "operator", training)
    with pytest.raises(DriveError, match="빠진 달"):
        service.prepare(
            "desktop",
            "operator",
            training.model_copy(update={"validation_months": ("2024-02", "2024-04")}),
        )
    queue.months = MONTHS[1:]
    with pytest.raises(DriveError, match="동기화"):
        service.prepare("desktop", "operator", training)
    assert not queue.requests


@pytest.mark.parametrize("retry", [False, True])
def test_remote_form_posts_one_request_and_shows_history(queue, retry):
    async def interact():
        queue.lose_response = retry
        page = partial(
            dashboard,
            TrainingService(("desktop", "laptop")),
            lambda: "member@example.com",
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
            [submit] = user.find(kind=ui.button, content="학습 요청 등록").elements
            assert not submit.enabled
            [train] = user.find(marker="request-train").elements
            [validate] = user.find(marker="request-validate").elements
            with user:
                train.set_value(["2024-02", "2024-01"])
                validate.set_value(["2024-02"])
            assert not submit.enabled
            with user:
                validate.set_value(["2024-03"])
            assert submit.enabled
            user.find(kind=ui.button, content="학습 요청 등록").click()
            if retry:
                await user.should_see("응답이 끊겼습니다.", retries=50)
                assert not train.enabled
                user.find(kind=ui.button, content="같은 요청 다시 확인").click()
            await user.should_see("대기 · 0%", retries=50)
            assert not submit.enabled
            [saved] = queue.requests.values()
            assert saved.training.training_months == ("2024-01", "2024-02")
            assert (
                saved.worker_id == "desktop"
                and saved.operator_id == "member@example.com"
            )
            assert saved.training.algorithm == "lightgbm"
            [worker] = user.find(kind=ui.select, content="실행 PC").elements
            with user:
                worker.set_value("laptop")
            await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
            await user.should_not_see("대기 · 0%")

    asyncio.run(interact())


def test_logout_during_prepare_blocks_publication(queue, monkeypatch):
    """다른 탭에서 로그아웃하면 이미 열린 화면도 Drive에 요청을 쓸 수 없다."""
    logged_in = True
    service = TrainingService(("desktop",))
    original = service.prepare

    def prepare(*args):
        nonlocal logged_in
        request = original(*args)
        logged_in = False
        return request

    def current_operator():
        if not logged_in:
            raise DriveError("로그인이 만료되었습니다.")
        return "member@example.com"

    monkeypatch.setattr(service, "prepare", prepare)

    async def interact():
        async with user_simulation(
            partial(dashboard, service, current_operator)
        ) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
            await user.should_not_see("요청자 ID")
            [train] = user.find(marker="request-train").elements
            [validate] = user.find(marker="request-validate").elements
            with user:
                train.set_value(["2024-01"])
                validate.set_value(["2024-02"])
            user.find(kind=ui.button, content="학습 요청 등록").click()
            await user.should_see("로그인이 만료되었습니다.", retries=50)
            assert not queue.requests

    asyncio.run(interact())


def test_history_recovery_keeps_submission_feedback(queue, monkeypatch):
    service = TrainingService(("desktop",))
    original = service.history

    def history(worker):
        if queue.requests:
            raise DriveError("작업 이력 조회 실패")
        return original(worker)

    monkeypatch.setattr(service, "history", history)

    async def interact():
        page = partial(dashboard, service, lambda: "member@example.com")
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
            with user:
                [train] = user.find(marker="request-train").elements
                [validate] = user.find(marker="request-validate").elements
                train.set_value(["2024-01"])
                validate.set_value(["2024-02"])
            user.find(kind=ui.button, content="학습 요청 등록").click()
            await user.should_see("작업 이력 조회 실패", retries=50)
            [job_id] = queue.requests
            monkeypatch.setattr(service, "history", original)
            user.find(kind=ui.button, content="이력 새로고침").click()
            await user.should_see("대기 · 0%", retries=50)
            await user.should_not_see("작업 이력 조회 실패")
            await user.should_see(f"등록 완료 · {job_id}")

    asyncio.run(interact())
