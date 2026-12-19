"""Drive 기반 학습 요청 화면과 로컬 학습 모듈 간 경계를 검사한다."""

import asyncio
import json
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
                    "id": uuid4().hex,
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

    def datasets(self, selection=None, *, max_minutes=60):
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
            assert saved.training.max_minutes == 120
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


def test_remote_draft_filters_unavailable_months_without_submitting(queue):
    from ai_backend.ui.tab_state import TabState

    async def scenario():
        page = partial(
            dashboard,
            TrainingService(("desktop", "laptop")),
            lambda: "member@example.com",
            state=TabState(
                "remote.test",
                {
                    "worker": "laptop",
                    "profile": PROFILE,
                    "train": ["2024-01", "2022-03"],
                    "validate": ["2024-03"],
                },
            ),
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
            [worker] = user.find(kind=ui.select, content="실행 PC").elements
            [train] = user.find(marker="request-train").elements
            [validate] = user.find(marker="request-validate").elements
            assert worker.value == "laptop"
            assert train.value == ["2024-01"] and validate.value == ["2024-03"]
            assert not queue.requests

    asyncio.run(scenario())


def test_retry_restores_once_and_requires_replacement_worker(queue, monkeypatch):
    from ai_backend.ui.tab_state import TabState

    service = TrainingService(("desktop",))
    attempts = 0

    def datasets():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise DriveError("조회 지연")
        return {"other": MONTHS, PROFILE: MONTHS}

    monkeypatch.setattr(service, "datasets", datasets)
    state = TabState(
        "remote.test",
        {
            "worker": "removed",
            "profile": PROFILE,
            "train": ["2024-01"],
            "validate": ["2024-03"],
        },
    )

    async def scenario():
        async with user_simulation(
            partial(dashboard, service, lambda: "a@example.com", state=state)
        ) as user:
            await user.open("/")
            await user.should_see("조회 지연")
            refresh = user.find(kind=ui.button, content="학습셋 새로고침")
            refresh.click()
            await user.should_see("피처 조합 2개")
            [worker] = user.find(kind=ui.select, content="실행 PC").elements
            [submit] = user.find(kind=ui.button, content="학습 요청 등록").elements
            [train] = user.find(marker="request-train").elements
            [profile] = user.find(kind=ui.select, content="피처 조합").elements
            assert worker.value is None and not submit.enabled
            assert train.value == ["2024-01"] and profile.value == PROFILE
            with user:
                worker.set_value("desktop")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            assert submit.enabled
            with user:
                train.set_value(["2024-02"])
            refresh.click()
            for _ in range(50):
                await asyncio.sleep(0.02)
                if attempts == 3 and submit.enabled:
                    break
            assert attempts == 3 and train.value == ["2024-02"] and submit.enabled
            assert not queue.requests

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("recovered", "expected_train", "expected_validate"),
    [
        ({PROFILE: MONTHS}, ["2024-02"], ["2024-03"]),
        ({PROFILE: MONTHS[:2]}, ["2024-02"], []),
        ({"features-base": MONTHS}, [], []),
    ],
)
def test_repeated_refresh_failures_keep_latest_selection(
    queue, monkeypatch, recovered, expected_train, expected_validate
):
    from ai_backend.ui.tab_state import TabState

    service = TrainingService(("desktop",))
    responses = iter(
        [{"features-base": MONTHS, PROFILE: MONTHS}, None, None, recovered]
    )

    failures = iter(["첫 조회 실패", "두 번째 조회 실패"])

    def datasets():
        result = next(responses)
        if result is None:
            raise DriveError(next(failures))
        return result

    monkeypatch.setattr(service, "datasets", datasets)
    draft = TabState("remote.test", {"profile": "features-base", "train": ["2024-01"]})

    async def scenario():
        page = partial(dashboard, service, lambda: "member@example.com", state=draft)
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            [profile] = user.find(kind=ui.select, content="피처 조합").elements
            [train] = user.find(marker="request-train").elements
            [validate] = user.find(marker="request-validate").elements
            [submit] = user.find(kind=ui.button, content="학습 요청 등록").elements
            refresh = user.find(kind=ui.button, content="학습셋 새로고침")
            with user:
                profile.set_value(PROFILE)
                train.set_value(["2024-02"])
                validate.set_value(["2024-03"])
            assert submit.enabled
            for message in ("첫 조회 실패", "두 번째 조회 실패"):
                refresh.click()
                await user.should_see(message)
                await user.should_see("이 PC에 등록된 요청이 없습니다.")
                assert not submit.enabled
            refresh.click()
            await user.should_see("피처 조합 1개")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            assert profile.value == next(iter(recovered))
            assert train.value == expected_train and validate.value == expected_validate
            assert submit.enabled == bool(expected_train and expected_validate)
            assert not queue.requests

    asyncio.run(scenario())


def test_lost_publish_response_reopens_by_id_without_resubmission(queue, monkeypatch):
    import json

    from ai_backend.ui.tab_state import TabState

    queue.lose_response = True
    service = TrainingService(("desktop",))
    saved = {
        "worker": "desktop",
        "profile": PROFILE,
        "train": ["2024-01"],
        "validate": ["2024-02"],
    }
    attempts = []
    original = ui.run_javascript

    async def confirm(code, timeout):
        assert timeout == 5
        assert not queue.requests
        if not attempts:
            attempts.append(code)
            raise TimeoutError
        assert code == attempts[0]
        data, _ = json.JSONDecoder().raw_decode(code.split(", ", 1)[1])
        saved.clear()
        saved.update(json.loads(data))
        return True

    def javascript(code, **kwargs):
        if "return sessionStorage.getItem" in code:
            return confirm(code, **kwargs)
        return original(code, **kwargs)

    monkeypatch.setattr(ui, "run_javascript", javascript)

    def page():
        dashboard(
            service, lambda: "member@example.com", state=TabState("test", saved.copy())
        )

    async def scenario():
        async with user_simulation(page) as user:
            client = await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            user.find(kind=ui.button, content="학습 요청 등록").click()
            await user.should_see("게시하지 않았습니다")
            assert not queue.requests
            user.find(kind=ui.button, content="같은 요청 다시 확인").click()
            await user.should_see("응답이 끊겼습니다.")
            [job_id] = queue.requests
            assert saved == {"worker": "desktop", "unconfirmed": job_id}
            client.delete()
            await user.open("/")
            await user.should_see(f"기존 요청 등록 확인 · {job_id}")
            [submit] = user.find(kind=ui.button, content="학습 요청 등록").elements
            assert not submit.enabled and list(queue.requests) == [job_id]

    asyncio.run(scenario())


def test_unknown_request_keeps_form_locked_until_explicit_discard(queue):
    from ai_backend.ui.tab_state import TabState

    state = TabState(
        "test",
        {
            "unconfirmed": "job-missing1234",
            "worker": "desktop",
            "profile": PROFILE,
            "train": ["2024-01"],
            "validate": ["2024-02"],
        },
    )

    async def scenario():
        page = partial(
            dashboard,
            TrainingService(("desktop",)),
            lambda: "member@example.com",
            state=state,
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            await user.should_see("job-missing1234")
            [train] = user.find(marker="request-train").elements
            assert not train.enabled and not train.value
            user.find(kind=ui.button, content="이력 확인 종료 후 빈 양식 열기").click()
            await user.should_see("기존 요청은 취소되지 않습니다")
            assert train.enabled and not train.value and not queue.requests

    asyncio.run(scenario())


def test_unreadable_tab_allows_history_only(queue):
    async def scenario():
        page = partial(
            dashboard,
            TrainingService(("desktop",)),
            lambda: "member@example.com",
            allow_submission=False,
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            await user.should_see("이전 요청을 확인하지 못했습니다")
            [train] = user.find(marker="request-train").elements
            [validate] = user.find(marker="request-validate").elements
            with user:
                train.set_value(["2024-01"])
                validate.set_value(["2024-02"])
            [submit] = user.find(kind=ui.button, content="학습 요청 등록").elements
            assert not submit.enabled and not queue.requests

    asyncio.run(scenario())


@pytest.mark.parametrize("minutes", [60, 120])
def test_outage_edits_survive_reload_with_last_valid_months(queue, monkeypatch, minutes):
    from ai_backend.ui.tab_state import TabState

    service = TrainingService(("desktop", "laptop"))
    outage = False
    saved = {"max_minutes": minutes}
    snapshots = []
    calls = []

    def datasets(max_minutes=60):
        calls.append(max_minutes)
        if outage:
            raise DriveError("학습셋 조회 실패")
        return {"features-base": MONTHS, PROFILE: MONTHS}

    def page():
        dashboard(
            service, lambda: "member@example.com", state=TabState("remote.test", saved)
        )

    monkeypatch.setattr(service, "datasets", datasets)
    monkeypatch.setattr(
        TabState, "track", lambda self, snapshot: snapshots.append(snapshot)
    )

    async def scenario():
        nonlocal outage
        async with user_simulation(page) as user:
            client = await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            with user:
                [profile] = user.find(kind=ui.select, content="피처 조합").elements
                profile.set_value(PROFILE)
                [train] = user.find(marker="request-train").elements
                [validate] = user.find(marker="request-validate").elements
                train.set_value(["2024-02"])
                validate.set_value(["2024-03"])
            outage = True
            user.find(kind=ui.button, content="학습셋 새로고침").click()
            await user.should_see("학습셋 조회 실패")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            with user:
                [worker] = user.find(kind=ui.select, content="실행 PC").elements
                [algorithm] = user.find(kind=ui.select, content="알고리즘").elements
                [title] = user.find(kind=ui.input, content="실행 제목").elements
                worker.set_value("laptop")
                algorithm.set_value("catboost")
                title.set_value("장애 중 수정")
            await asyncio.sleep(0)
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            draft = snapshots[-1]()
            assert draft is not None
            saved.update(draft)
            client.delete()
            outage = False
            await user.open("/")
            await user.should_see("이 PC에 등록된 요청이 없습니다.")
            assert snapshots[-1]() == {
                "worker": "laptop",
                "max_minutes": minutes,
                "algorithm": "catboost",
                "title": "장애 중 수정",
                "profile": PROFILE,
                "train": ["2024-02"],
                "validate": ["2024-03"],
            }
            assert calls == [minutes, minutes, minutes]
            [choice] = user.find(marker="remote-horizon").elements
            with user:
                choice.set_value(30)
            for _ in range(100):
                await asyncio.sleep(0.02)
                if calls[-1] == 30 and snapshots[-1]() is not None:
                    break
            assert calls[-1] == 30
            assert snapshots[-1]()["max_minutes"] == 30
            assert snapshots[-1]()["train"] == snapshots[-1]()["validate"] == []
            assert not queue.requests

    asyncio.run(scenario())


def test_legacy_estimated_history_is_readable_but_not_submittable(monkeypatch):
    from ai_backend.features.profile_versions import LEGACY_ESTIMATED_TARGET_BASIS

    store = Catalog()
    old = PROFILE + "-estimated_zero_v1"
    store.profiles.append({"id": "legacy000001", "name": old, "mimeType": FOLDER})
    assert store.datasets() == {PROFILE: ("2024-03",)}
    params = {
        "algorithm": "lightgbm", "profile": old,
        "training_months": ["2024-01"], "validation_months": ["2024-03"],
    }
    saved = Training.read_saved(json.dumps(params).encode())
    assert saved.profile == old
    with pytest.raises(ValueError, match="추정 0건 v1"):
        saved.check_submission()
    with pytest.raises(ValueError, match="추정 0건 v1"):
        Training.model_validate_json(json.dumps(params))
    with pytest.raises(DriveError, match="추정 0건 v1"):
        TrainingService(("desktop",)).prepare("desktop", "operator", saved)

    # 폴더명만 새 버전으로 바꾼 경우에도 월별 명세에서 걸러낸다.
    renamed = saved.model_copy(update={"profile": PROFILE})
    meta = {"target_basis": LEGACY_ESTIMATED_TARGET_BASIS}
    monkeypatch.setattr(store, "_get", lambda *args, **kwargs: json.dumps(meta).encode())
    with pytest.raises(DriveError, match="2024-03.*v1"):
        store.datasets(renamed)
