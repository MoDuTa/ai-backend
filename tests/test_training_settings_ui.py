"""Exercise the training tab with real monthly inputs and saved Model C bundles."""

import asyncio
import json
from functools import partial
from pathlib import Path
from threading import Event

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation
from test_model_c_training import make_training_fixture

from ai_backend.flows.workflow_state import (
    WorkflowRequest,
    create_workflow,
    list_workflows,
)
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import read_run_export, tracking_client
from ai_backend.training.train_model_c import Progress
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.ui import dashboard as dashboard_ui
from ai_backend.ui import workflow_workspace as workflow_ui
from ai_backend.ui.dashboard import dashboard
from ai_backend.ui.training_job import JOB_BUSY_MESSAGE, TrainingJob


@pytest.fixture
def dashboard_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    return partial(dashboard, drive, datasets, tmp_path / "models", tmp_path / "jobs")


async def select_months(user: User) -> None:
    await user.open("/")
    await user.should_see("Drive 연결됨", retries=50)
    user.find(kind=ui.tab, content="학습").click()
    [choice] = user.find(marker="training-horizon").elements
    assert choice.value == 120
    assert choice.options[120] == "120분 · 모델 6개"
    # 이 테스트용 학습셋은 기존 60분 경로에 있다.
    with user:
        choice.set_value(60)
    await user.should_see(kind=ui.checkbox, content="2024-01", retries=50)
    [start] = user.find(kind=ui.button, content="학습 시작").elements
    assert not start.enabled
    user.find(kind=ui.checkbox, content="2024-01").click()
    for label in ("검증 시작 월", "검증 종료 월"):
        [field] = user.find(kind=ui.select, content=label).elements
        with user:
            field.set_value("2024-02")
    assert start.enabled


def set_field(user: User, name: str, value: str | float) -> None:
    control = user.find(marker=f"setting-{name}")
    [field] = control.elements
    if isinstance(field, ui.input):
        control.clear().type(str(value))
    else:
        with user:
            field.set_value(value)


@pytest.fixture
def training_polls(monkeypatch: pytest.MonkeyPatch):
    polls = []
    timer = ui.timer

    def schedule(interval, callback, *args, **kwargs):
        if getattr(callback, "__name__", "") == "sync_training":
            polls.append(callback)
            return None
        return timer(interval, callback, *args, **kwargs)

    monkeypatch.setattr(ui, "timer", schedule)
    return polls


@pytest.mark.parametrize("first", ["manual", "tune", "resume"])
def test_dashboard_admits_one_training_or_tuning_request_across_sessions(
    dashboard_page, training_polls, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    job = TrainingJob()
    started = asyncio.Event()
    release_tuning = asyncio.Event()
    release_training = Event()
    calls = []
    study = {"study_uuid": "resume-study", "profile": "features-base"}

    def train(*args, progress, **kwargs):
        calls.append("manual")
        loop.call_soon_threadsafe(started.set)
        assert release_training.wait(timeout=10)
        if calls == ["manual"]:
            raise ValueError("학습 실패")
        progress(Progress("done", "학습 완료"))

    async def tune(_self, *args, **kwargs):
        calls.append("tune")
        started.set()
        await release_tuning.wait()

    async def resume(_self, *args, **kwargs):
        calls.append("resume")
        started.set()
        await release_tuning.wait()
        raise ValueError("튜닝 재개 실패")

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)
    monkeypatch.setattr(dashboard_ui.TuningWorkspace, "start", tune)
    monkeypatch.setattr(dashboard_ui.TuningWorkspace, "resume", resume)
    monkeypatch.setattr(
        dashboard_ui.TuningWorkspace, "resumable_study", property(lambda _: study)
    )
    monkeypatch.setattr(
        dashboard_ui,
        "study_dataset_location",
        lambda _study, candidates: next(iter(candidates)),
    )

    async def interact() -> None:
        nonlocal loop
        loop = asyncio.get_running_loop()
        async with user_simulation(partial(dashboard_page, training_job=job)) as user:
            other = User(user.http_client)
            await select_months(user)
            await select_months(other)
            if first != "manual":
                user.find(marker="mode-optuna").click()
            if first == "resume":
                user.find(marker="resume-study").click()
            else:
                user.find(
                    kind=ui.button,
                    content="학습 시작" if first == "manual" else "튜닝 시작",
                ).click()
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                _, poll = training_polls
                with other:
                    await poll()
                manual = other.find(kind=ui.button, content="학습 시작")
                [button] = manual.elements
                assert not button.enabled
                manual.trigger("click")
                other.find(marker="mode-optuna").click()
                other.find(kind=ui.button, content="튜닝 시작").trigger("click")
                resume_action = other.find(marker="resume-study")
                [resume_button] = resume_action.elements
                assert not resume_button.enabled
                resume_action.trigger("click")
                await asyncio.sleep(0)
                assert (
                    sum(
                        JOB_BUSY_MESSAGE in message for message in other.notify.messages
                    )
                    == 3
                )
                assert calls == [first]
            finally:
                release_tuning.set()
                release_training.set()

            for _ in range(100):
                if not job.occupied:
                    break
                await asyncio.sleep(0.01)
            assert not job.occupied
            with other:
                await poll()
            assert button.enabled
            assert resume_button.enabled
            other.find(marker="mode-default").click()
            started.clear()
            manual.click()
            await asyncio.wait_for(started.wait(), timeout=5)
            for _ in range(100):
                if not job.occupied:
                    break
                await asyncio.sleep(0.01)
            assert not job.occupied
            assert calls == [first, "manual"]

    loop: asyncio.AbstractEventLoop
    asyncio.run(interact())


@pytest.mark.parametrize(
    ("first", "reopen"),
    [
        ("manual", False),
        ("new_workflow", False),
        ("resumed_workflow", False),
        ("new_workflow", True),
    ],
)
def test_dashboard_shares_execution_limit_with_new_and_resumed_workflows(
    dashboard_page,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    reopen: bool,
) -> None:
    job = TrainingJob()
    drive, datasets, models, workflows = dashboard_page.args
    existing = create_workflow(
        workflows,
        WorkflowRequest(
            str(drive),
            str(datasets),
            str(models),
            str(tmp_path / "tracking"),
            ("2024-01",),
            "2024-02",
            "2024-02",
            (),
            False,
            1,
        ),
    )
    existing.update(status="failed", attempt=1)
    previous_record = existing.read()
    started = asyncio.Event()
    release = Event()
    calls = []

    def wait_in_worker(kind: str) -> None:
        calls.append(kind)
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10)

    def train(*args, progress, **kwargs):
        progress(Progress("fit", "모델 두 개 학습 완료", fitted=2))
        wait_in_worker("manual")
        progress(Progress("done", "수동 실행 종료"))

    def execute_workflow(record):
        from ai_backend.flows.training_pipeline import WorkflowOutcome

        wait_in_worker(
            "resumed_workflow" if record.id == existing.id else "new_workflow"
        )
        if first == "resumed_workflow":
            raise RuntimeError("워크플로우 재개 실패")
        return WorkflowOutcome(record.id)

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)
    monkeypatch.setattr(workflow_ui, "execute_workflow_result", execute_workflow)

    from ai_backend.flows.monthly_selection import MonthOptions

    monkeypatch.setattr(
        "ai_backend.ui.monthly_selection.inspect_month",
        lambda *_: MonthOptions(frozenset({"month"}), frozenset(), False),
    )

    async def open_workflow(user: User) -> None:
        user.find(kind=ui.tab, content="워크플로우").click()
        for label, month in (
            ("학습 시작 월", "2024-01"),
            ("학습 종료 월", "2024-01"),
            ("검증 시작 월", "2024-02"),
            ("검증 종료 월", "2024-02"),
        ):
            user.find(kind=ui.input, content=label).type(month)
        user.find(marker="workflow-check").click()
        await user.should_see(marker="workflow-feature-month", retries=100)

    async def interact() -> None:
        nonlocal loop
        loop = asyncio.get_running_loop()
        async with user_simulation(partial(dashboard_page, training_job=job)) as user:
            other = User(user.http_client)
            await select_months(user)
            await select_months(other)
            await open_workflow(other)
            if first == "manual":
                user.find(kind=ui.button, content="학습 시작").click()
            else:
                await open_workflow(user)
                user.find(
                    kind=ui.button,
                    content="워크플로우 실행"
                    if first == "new_workflow"
                    else "이어 실행",
                ).click()
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                records = list_workflows(workflows)
                for action in ("워크플로우 실행", "이어 실행"):
                    other.find(kind=ui.button, content=action).trigger("click")
                    await asyncio.sleep(0)
                    await other.should_see(JOB_BUSY_MESSAGE)
                assert calls == [first]
                assert list_workflows(workflows) == records
                assert existing.read() == previous_record
                if first == "manual":
                    client = user.client
                    assert client is not None
                    client.delete()
                    await user.open("/")
                    await user.should_see("모델 두 개 학습 완료", retries=30)
                    await user.should_see("2 / 4")
                else:
                    other.find(kind=ui.tab, content="학습").click()
                    other.find(kind=ui.button, content="학습 시작").trigger("click")
                    await other.should_see(JOB_BUSY_MESSAGE)
                    other.find(marker="mode-optuna").click()
                    other.find(kind=ui.button, content="튜닝 시작").trigger("click")
                    await asyncio.sleep(0)
                    assert (
                        sum(JOB_BUSY_MESSAGE in msg for msg in other.notify.messages)
                        == 2
                    )
                    assert calls == [first]
                    if reopen:
                        assert user.client is not None
                        user.client.delete()
                        await user.open("/")
                        user.find(kind=ui.tab, content="워크플로우").click()
                        [picker] = user.find(marker="workflow-record").elements
                        assert picker.value == job.workflow_id and job.occupied
                        [submit] = user.find(
                            kind=ui.button, content="워크플로우 실행"
                        ).elements
                        assert not submit.enabled
            finally:
                release.set()
            if first == "manual":
                await user.should_see("수동 실행 종료", retries=30)
                resume = other.find(kind=ui.button, content="이어 실행")
                [button] = resume.elements
                for _ in range(100):
                    if button.enabled:
                        break
                    await asyncio.sleep(0.02)
                assert button.enabled
                resume.click()
                await other.should_see("워크플로우 완료", retries=30)
                assert calls == ["manual", "resumed_workflow"]
            else:
                message = (
                    "워크플로우 재개 실패"
                    if first == "resumed_workflow"
                    else "워크플로우 완료"
                )
                if reopen:
                    # 작업 종료 직후 다음 이벤트 루프에서 완료 콜백이 ID를 정리한다.
                    for _ in range(100):
                        if not job.occupied and job.workflow_id is None:
                            break
                        await asyncio.sleep(0.02)
                    assert not job.occupied and job.workflow_id is None
                else:
                    await user.should_see(message, retries=30)
                other.find(marker="mode-default").click()
                other.find(kind=ui.button, content="학습 시작").click()
                await other.should_see("수동 실행 종료", retries=30)
                assert calls == [first, "manual"]

    loop: asyncio.AbstractEventLoop
    asyncio.run(interact())


def test_training_results_and_button_follow_jobs_across_polls(
    dashboard_page, training_polls, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = TrainingJob()
    tasks = []
    start_job = job.start

    def track_start(label, train, *, region, max_minutes):
        assert region == "seoul"
        task = start_job(label, train, region=region, max_minutes=max_minutes)
        assert task is not None
        tasks.append(task)
        return task

    monkeypatch.setattr(job, "start", track_start)
    release = Event()
    outcomes = iter(
        [Progress("done", "첫 작업 완료"), Progress("error", "둘째 작업 실패")]
    )

    def train(*args, progress, **kwargs):
        assert release.wait(timeout=5)
        progress(next(outcomes))

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)

    async def interact() -> None:
        async with user_simulation(partial(dashboard_page, training_job=job)) as user:
            await select_months(user)
            [poll] = training_polls
            start = user.find(kind=ui.button, content="학습 시작")
            [button] = start.elements
            start.click()
            await asyncio.sleep(0)
            assert job.running
            user.find(marker="mode-optuna").click()
            with user:
                await poll()
            release.set()
            await tasks[0]
            with user:
                await poll()
            await user.should_see("첫 작업 완료")

            user.find(marker="mode-default").click()
            assert button.enabled
            start.click()
            await asyncio.sleep(0)
            assert not button.enabled
            await tasks[1]
            # The poll saw the first job finish and missed the second job's running state.
            with user:
                await poll()
            await user.should_see("둘째 작업 실패")
            assert button.enabled

    asyncio.run(interact())


@pytest.mark.parametrize("preflight", ["mismatch", "location_changed", "valid"])
def test_study_preflight_preserves_another_tabs_training_progress(
    dashboard_page,
    training_polls,
    monkeypatch: pytest.MonkeyPatch,
    preflight: str,
) -> None:
    job = TrainingJob()
    apply_trial = []
    workspace = dashboard_ui.TuningWorkspace

    def capture_trial_action(storage, apply, **kwargs):
        apply_trial.append(apply)
        return workspace(storage, apply, **kwargs)

    monkeypatch.setattr(dashboard_ui, "TuningWorkspace", capture_trial_action)
    preflight_result = asyncio.Event()
    io_bound = dashboard_ui.run.io_bound

    async def wait_for_study_result(function, *args, **kwargs):
        if function is dashboard_ui.study_dataset_location:
            await preflight_result.wait()
            return None if preflight == "mismatch" else next(iter(args[1]))
        return await io_bound(function, *args, **kwargs)

    monkeypatch.setattr(dashboard_ui.run, "io_bound", wait_for_study_result)
    monkeypatch.setattr(dashboard_ui, "trial_origin", lambda *_: None)
    release_training = Event()
    calls = []

    def train(*args, progress, **kwargs):
        calls.append("train")
        progress(Progress("fit", "다른 탭에서 모델 학습 중"))
        assert release_training.wait(timeout=10)
        progress(Progress("done", "학습 완료"))

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)

    async def interact() -> None:
        async with user_simulation(partial(dashboard_page, training_job=job)) as user:
            other = User(user.http_client)
            await select_months(user)
            await select_months(other)
            study = {
                "algorithm": "lightgbm",
                "study_id": "preflight",
                "region": "seoul",
                "profile": "features-base",
                "training_months": ["2024-01"],
                "validation_months": ["2024-02"],
                "selection_metric": "mae",
            }
            with user:
                apply_trial[0](
                    study,
                    {
                        "number": 0,
                        "training_settings": resolve_training_settings("lightgbm"),
                    },
                )
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("Study 학습셋 버전 확인 중")
            other.find(kind=ui.button, content="학습 시작").click()
            try:
                [poll, other_poll] = training_polls
                for _ in range(100):
                    if job.status and job.status.active_stage == "fit":
                        break
                    await asyncio.sleep(0.01)
                with user:
                    await poll()
                with other:
                    await other_poll()
                await user.should_see("다른 탭에서 모델 학습 중")
                await other.should_see("다른 탭에서 모델 학습 중")
                if preflight == "location_changed":
                    [region] = user.find(kind=ui.select, content="지역").elements
                    with user:
                        region.set_value("daejeon")
                preflight_result.set()
                error = {
                    "mismatch": "학습셋을 찾지 못했습니다",
                    "location_changed": "데이터 위치가 변경되었습니다.",
                    "valid": JOB_BUSY_MESSAGE,
                }[preflight]
                await user.should_see(error)
                with user:
                    await poll()
                assert user.notify.contains(error)
                assert calls == ["train"]
                if preflight == "location_changed":
                    # 오프라인 대전 화면에는 서울 작업을 섞지 않는다. 서울로 돌아가면 진행률을 다시 본다.
                    assert region.value == "daejeon"
                    await user.should_not_see("다른 탭에서 모델 학습 중")
                    await other.should_see("다른 탭에서 모델 학습 중")
                    with user:
                        region.set_value("seoul")
                await user.should_see("다른 탭에서 모델 학습 중")
                await other.should_see("다른 탭에서 모델 학습 중")
            finally:
                preflight_result.set()
                release_training.set()

    asyncio.run(interact())


def test_switching_algorithms_and_modes_preserves_months_and_validates_settings(
    dashboard_page,
) -> None:
    async def interact() -> None:
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            [start] = user.find(kind=ui.button, content="학습 시작").elements
            user.find(marker="mode-custom").click()
            set_field(user, "objective", "huber")
            await user.should_see(marker="setting-alpha")
            set_field(user, "objective", "regression")
            await user.should_not_see(marker="setting-alpha")

            user.find(marker="algorithm-catboost").click()
            set_field(user, "objective", "Huber")
            await user.should_see(marker="setting-delta")
            user.find(marker="settings-advanced").click()
            set_field(user, "bootstrap_type", "Bernoulli")
            await user.should_see(marker="setting-subsample")
            await user.should_not_see(marker="setting-bagging_temperature")
            set_field(user, "grow_policy", "Depthwise")
            set_field(user, "boosting_type", "Ordered")
            await user.should_see("grow_policy=SymmetricTree")
            assert not start.enabled
            user.find(marker="settings-reset").click()
            assert start.enabled
            await user.should_not_see(marker="setting-delta")

            user.find(marker="algorithm-xgboost").click()
            user.find(marker="mode-default").click()
            await user.should_not_see(marker="setting-rounds")
            [month] = user.find(kind=ui.checkbox, content="2024-01").elements
            assert month.value
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                assert field.value == "2024-02"
            assert start.enabled

    asyncio.run(interact())


@pytest.mark.parametrize(
    ("algorithm", "overrides"),
    [
        ("lightgbm", {}),
        ("xgboost", {"objective": "count:poisson", "rounds": 3, "learning_rate": 0.07}),
        ("catboost", {"objective": "Huber", "delta": 1.5, "rounds": 3}),
        (
            "random_forest",
            {"objective": "absolute_error", "max_samples": 0.4, "rounds": 3},
        ),
    ],
    ids=[
        "lightgbm-default",
        "xgboost-custom",
        "catboost-custom",
        "random-forest-custom",
    ],
)
def test_dashboard_trains_and_shares_the_selected_settings(
    dashboard_page,
    tmp_path: Path,
    algorithm: str,
    overrides: dict,
) -> None:
    title = "서울 1월 / 날씨 비교 👩\u200d💻" if overrides else ""
    description = (
        "강수형태 추가\n출퇴근 시간대 오차 비교" if algorithm != "catboost" else ""
    )

    async def train() -> dict:
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            if title:
                user.find(marker="run-title").type(f"  {title}  ")
            [notes] = user.find(marker="run-description").elements
            with user:
                notes.set_value(f"  {description}  ")
            user.find(marker=f"algorithm-{algorithm}").click()
            [selection_metric] = user.find(
                kind=ui.select, content="모델 선택 지표"
            ).elements
            with user:
                selection_metric.set_value("mse")
            if overrides:
                user.find(marker="mode-custom").click()
                for name, value in overrides.items():
                    set_field(user, name, value)
            [details] = user.find(kind=ui.expansion, content="실제 적용 설정").elements
            with user:
                details.set_value(True)
            [summary] = user.find(marker="effective-settings").elements
            displayed = json.loads(summary.text)
            start = user.find(kind=ui.button, content="학습 시작")
            [button] = start.elements
            start.click()
            # A second click can already be queued before the browser shows "disabled".
            start.trigger("click")
            await asyncio.sleep(0)
            assert not button.enabled
            assert not notes.enabled
            # Windows에서 구간별 워커 4개를 차례로 시작하면 30초를 넘길 수 있다.
            await user.should_see("공유 Drive 게시 완료", retries=900)
            if title:
                await user.should_see(f"학습과 검증 완료 · {title}")
            assert button.enabled
            assert notes.enabled
            user.find(kind=ui.tab, content="성능 검증").click()
            [model_path] = (tmp_path / "models").glob("run-*")
            model = read_model_run(model_path, "로컬")
            marker = f"select-{model.identity}"
            await user.should_see(marker=marker, retries=100)
            user.find(marker=marker).click()
            await user.should_see(f"실행 제목 · {model.title}")
            if description:
                [display] = user.find(marker="model-description").elements
                assert display.text == description
            else:
                await user.should_not_see(marker="model-description")
            # 사용자가 실제 실행 설정을 복사해도 새 모델이 즉시 학습되지는 않는다.
            [saved] = user.find(kind=ui.expansion, content="저장된 학습 설정").elements
            with user:
                saved.set_value(True)
            user.find(marker="reuse-model-settings").click()
            await user.should_see(f"설정 원본 · {model.version}")
            [applied] = user.find(marker="effective-settings").elements
            assert json.loads(applied.text) == displayed
            assert button.enabled
            return displayed

    displayed = asyncio.run(train())
    expected = resolve_training_settings(algorithm, overrides)
    [local_folder] = (tmp_path / "models").glob("run-*")
    shared_folder = tmp_path / "drive" / "models" / algorithm / local_folder.name
    for folder in (local_folder, shared_folder):
        bundle = read_model_run(folder, "대시보드 테스트")
        expected_title = title or bundle.manifest["created_at_kst"][:10]
        assert bundle.title == bundle.manifest["run_title"] == expected_title
        assert bundle.description == description
        assert bundle.version == local_folder.name == bundle.manifest["run_id"]
        assert bundle.label.endswith(expected_title)
        assert bundle.manifest["selection_metric"] == "mse"
        metrics = json.loads(
            (bundle.artifact_dir / "metrics.json").read_text(encoding="utf-8")
        )
        assert (
            metrics["selection_score"] == metrics["target_averages"]["overall"]["mse"]
        )
        assert set(metrics["comparison_context"]["datasets"]) == {"2024-02"}
        assert bundle.algorithm == algorithm
        assert bundle.training_months == ("2024-01",)
        assert bundle.validation_months == ("2024-02",)
        assert set(bundle.files) == set(TARGETS)
        assert bundle.manifest["training_settings"] == displayed == expected
    export = read_run_export(shared_folder)
    local_run = tracking_client(tmp_path / "tracking").get_run(export["info"]["run_id"])
    assert local_run.info.run_name == export["info"]["run_name"] == expected_title
    assert local_run.data.tags["moduta.run_id"] == local_folder.name
    for tags in (local_run.data.tags, export["tags"]):
        assert tags.get("mlflow.note.content", "") == description
    assert local_run.info.status == "FINISHED"
    assert local_run.data.metrics["validation/score"] == metrics["selection_score"]
    assert (
        local_run.data.metrics["validation/four_target_mean/mse"]
        == metrics["selection_score"]
    )
    for params in (local_run.data.params, export["params"]):
        assert params["selection_metric"] == "mse"
        assert params["algorithm"] == algorithm
        assert {key: params[key] for key in expected} == {
            key: str(value) for key, value in expected.items()
        }


def test_horizon_picker_limits_months_and_resumes_selected_models(
    dashboard_page, tmp_path, monkeypatch
):
    import shutil

    profile = tmp_path / "sets/features-base"
    for month in ["2024-01", "2024-02"]:
        shutil.copytree(
            profile / month, tmp_path / "sets/horizon-120m-v2/features-base" / month
        )
    calls = []

    def train(root, models, selection, *, progress, resume, **kwargs):
        calls.append((root, selection.max_minutes, resume))
        progress(Progress("done", "6개 완료", 6, 1, 120))

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)

    async def interact():
        async with user_simulation(dashboard_page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=50)
            user.find(kind=ui.tab, content="학습").click()
            [choice] = user.find(marker="training-horizon").elements
            assert set(choice.options) == {30, 60, 120}
            assert choice.value == 120
            await user.should_see("한 번의 실행 · 모델 6개")
            await user.should_not_see(content="2024-03", kind=ui.checkbox)
            # 두 목록에 모두 있는 1월 대신 60분 전용 3월로 전환 완료를 확인한다.
            with user:
                choice.set_value(60)
            await user.should_see(kind=ui.checkbox, content="2024-03", retries=50)
            await user.should_see("한 번의 실행 · 모델 4개")
            with user:
                choice.set_value(120)
            await user.should_see("한 번의 실행 · 모델 6개")
            await user.should_not_see(content="2024-03", kind=ui.checkbox, retries=50)
            user.find(kind=ui.checkbox, content="2024-01").click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                with user:
                    field.set_value("2024-02")
            user.find(marker="resume-models").click()
            await user.should_see("6 / 6", retries=60)
            assert calls == [(tmp_path / "sets/horizon-120m-v2", 120, True)]

    asyncio.run(interact())
