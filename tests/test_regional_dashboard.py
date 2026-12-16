"""작은 타슈 정제 자료에서 지역 전환과 실제 학습·게시를 확인한다."""

import asyncio
from functools import partial

from nicegui import ui
from nicegui.testing import user_simulation
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_training_settings_ui import set_field

from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.train_model_c import Progress
from ai_backend.ui.dashboard import dashboard
from ai_backend.ui.training_job import TrainingJob, TrainingStatus


async def select_daejeon(user):
    await user.open("/")
    await user.should_see("Drive 연결됨", retries=100)
    [region] = user.find(kind=ui.select, content="지역").elements
    with user:
        region.set_value("daejeon")
    await user.should_see("대전은 NASA", retries=100)
    return region


def test_restore_daejeon_training_after_reconnect(monthly, tmp_path, monkeypatch):
    status = TrainingStatus(
        "대전 실행", Progress("fit", "타슈 모델 학습 중"), "fit", region="daejeon"
    )
    monkeypatch.setattr(TrainingJob, "status", property(lambda self: status))
    page = partial(dashboard, monthly.drive, monthly.datasets, tmp_path / "models")

    async def reconnect():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("타슈 모델 학습 중", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            assert region.value == "daejeon"
            with user:
                region.set_value("seoul")
            await user.should_not_see("타슈 모델 학습 중")

    asyncio.run(reconnect())


def test_daejeon_training_tab(monthly, tmp_path):
    models = tmp_path / "models"
    page = partial(
        dashboard, monthly.drive, monthly.datasets, models, tmp_path / "jobs"
    )

    async def train():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="학습").click()
            await user.should_see("대전 타슈 · 학습")
            await user.should_not_see(marker="mode-optuna")
            user.find(kind=ui.checkbox, content="2025-06").click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                assert field.options == ["2025-07"]
                with user:
                    field.set_value("2025-07")
            user.find(marker="mode-custom").click()
            set_field(user, "rounds", 2)
            start = user.find(kind=ui.button, content="학습 시작")
            assert next(iter(start.elements)).enabled
            start.click()
            await user.should_see("공유 Drive 게시 완료", retries=350)
            [folder] = (models / "regions/daejeon").glob("run-*")
            assert read_model_run(folder, "로컬").region == "daejeon"
            assert (
                monthly.drive / "regions/daejeon/models/lightgbm" / folder.name
            ).is_dir()
            assert not (monthly.drive / "models").exists()
            with user:
                region.set_value("seoul")
            await user.should_see(marker="mode-optuna")
            await user.should_not_see("공유 Drive 게시 완료")
            [button] = user.find(kind=ui.button, content="학습 시작").elements
            assert not button.enabled

    asyncio.run(train())


def test_daejeon_workflow_tab(monthly, tmp_path, monkeypatch):
    from ai_backend.ui import workflow_workspace

    calls = []
    monkeypatch.setattr(workflow_workspace, "execute_workflow", calls.append)
    jobs = tmp_path / "jobs"
    page = partial(
        dashboard, monthly.drive, monthly.datasets, tmp_path / "models", jobs
    )

    async def submit():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="워크플로우").click()
            await user.should_see("대전 타슈 · 정제된 입력")
            await user.should_not_see(marker="workflow-tune")
            await user.should_not_see("누락된 10분 집계")
            for label, month in (
                ("학습 월", "2025-06"),
                ("검증 시작 월", "2025-07"),
                ("검증 종료 월", "2025-07"),
            ):
                user.find(kind=ui.input, content=label).type(month)
            [algorithm] = user.find(marker="workflow-algorithm").elements
            with user:
                algorithm.set_value("random_forest")
            user.find(kind=ui.button, content="워크플로우 실행").click()
            await user.should_see("Random Forest ·", retries=50)
            for _ in range(50):
                if calls:
                    break
                await asyncio.sleep(0.05)
            [job] = calls
            assert job.root == jobs / "regions/daejeon"
            request = job.read()["request"]
            assert request["region"] == "daejeon" and not request["prepare_missing"]
            assert request["algorithm"] == "random_forest"
            with user:
                region.set_value("seoul")
            await user.should_see(marker="workflow-tune")
            await user.should_not_see("Random Forest ·")
            await user.should_see("저장된 실행이 없습니다.")

    asyncio.run(submit())
