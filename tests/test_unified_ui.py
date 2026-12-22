import asyncio
from functools import partial

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_monthly_feature_selection import write_fixture, write_rentals
from test_regional_dashboard import select_daejeon
from test_unified import with_weather

from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.ui.dashboard import dashboard


@pytest.mark.parametrize("city", ["daejeon", "seoul"])
def test_dashboard_common(city, monthly, tmp_path):
    if city == "daejeon":
        plan = with_weather(monthly)
        train, valid = "2025-06", "2025-07"
    else:
        plan = MonthlyPipeline(
            monthly.drive, monthly.datasets, (), city, unified_revision=1
        )
        train, valid = "2024-05", "2024-06"
        write_fixture(plan.drive)
        write_rentals(plan.drive, valid)
    for m in (train, valid):
        plan.generate(m)
    page = partial(
        dashboard, plan.drive, plan.datasets, tmp_path / "models", tmp_path / "jobs"
    )

    async def exercise():
        async with user_simulation(page) as user:
            if city == "daejeon":
                await select_daejeon(user)
            else:
                await user.open("/")
                await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [control] = user.find(marker=marker).elements
                with user:
                    control.set_value(value)

            user.find(kind=ui.tab, content="학습").click()
            set_field("training-horizon", 60)
            await user.should_see(kind=ui.checkbox, content=train, retries=100)
            [choice] = user.find(kind=ui.select, content="피처 조합").elements
            with user:
                choice.set_value(plan.profile)
            await user.should_see("학습·검증 기간을 선택하면", retries=80)
            user.find(kind=ui.checkbox, content=train).click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                with user:
                    field.set_value(valid)
            await user.should_see("피처 보유율 · 피처 행 기준", retries=50)
            set_field("training-feature-mode", "subset")
            [groups] = user.find(marker="training-features").elements
            assert "weather" in groups.options and "weather" not in groups.value
            assert "month" in groups.value and "dc" not in groups.options
            set_field("training-features", ["weather"])
            user.find(kind=ui.tab, content="워크플로우").click()
            await user.should_see(marker="workflow-check")
            set_field("workflow-horizon", 60)
            set_field("workflow-unified", True)
            for kind, value in (("train", train), ("validation", valid)):
                for part in ("start", "end"):
                    set_field(f"workflow-{kind}-{part}", value)
            user.find(marker="workflow-check").click()
            await user.should_see("공통 학습셋 판본 1 · 학습", retries=130)
            set_field("workflow-feature-mode", "subset")
            [pool] = user.find(marker="workflow-training-features").elements
            assert "weather" in pool.options and "weather" not in pool.value
            set_field("workflow-training-features", ["weather"])
            set_field("workflow-tune", True)
            assert pool.value == ["weather"]
            set_field("workflow-feature-mode", "all")
            assert "weather" not in pool.options and "month" in pool.options

    asyncio.run(exercise())


def test_range_build_and_publish(tmp_path):
    from ai_backend.ui.data_workspace import dataset_workspace

    drive = tmp_path / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-06")
    output = tmp_path / "sets"
    finished = []

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, output, region, finished.append, lambda *_: None)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [field] = user.find(marker=f"dataset-{marker}").elements
                with user:
                    field.set_value(value)

            set_field("mode", "range")
            await user.should_see(marker="dataset-check")
            set_field("unified", True)
            for key in ("start", "end"):
                set_field(f"train-{key}", "2024-05")
                set_field(f"validation-{key}", "2024-06")
            user.find(marker="dataset-check").click()
            await user.should_see("월별 입력 준비 상태", retries=150)
            user.find(kind=ui.button, content="선택 기간 데이터셋 생성").click()
            await user.should_see("기간 생성 완료", retries=300)
            for _ in range(200):
                if finished:
                    break
                await asyncio.sleep(0.1)
            [profile] = finished
            assert profile.startswith("features-unified1-")
            for month in ("2024-05", "2024-06"):
                for root in (output, drive / "training_sets"):
                    assert (root / profile / month / "quality.json").is_file()

    asyncio.run(exercise())
