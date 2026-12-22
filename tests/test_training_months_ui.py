"""Exercise month selection through the controls used by the training dashboard."""

import asyncio
import json
from functools import partial
from pathlib import Path

from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.train_model_c import Selection
from ai_backend.ui.training_months import MonthDraft, dataset_panel


def catalog(directory: Path, *months: str) -> dict[str, tuple[Path, Path]]:
    sources = {}
    for month in months:
        folder = directory / month
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({"target_basis": RECORDED_TARGET_BASIS}), encoding="utf-8"
        )
        sources[month] = (folder / "features.parquet", folder / "targets.parquet")
    return sources


def panel(sources, updates):
    return partial(
        dataset_panel,
        sources,
        draft=MonthDraft(),
        on_selection=updates.append,
        profiles={"features-base": "기본"} if sources else {},
        active_profile="features-base" if sources else None,
        on_profile_change=lambda _: None,
        locations={"local": "로컬"},
        active_location="local",
        on_location_change=lambda _: None,
    )


def select_period(user, start, end):
    with user:
        for label, value in (("검증 시작 월", start), ("검증 종료 월", end)):
            [field] = user.find(kind=ui.select, content=label).elements
            field.set_value(value)


def test_year_controls_keep_other_years_and_only_select_available_months(tmp_path):
    sources = catalog(tmp_path, "2022-01", "2022-03", "2023-01", "2023-02", "2024-01")
    updates = []

    async def check():
        async with user_simulation(panel(sources, updates)) as user:
            await user.open("/")
            user.find(kind=ui.checkbox, content="2022-03").click()
            user.find(marker="year-2023").click()
            await user.should_not_see(kind=ui.checkbox, content="2022-03")
            user.find(kind=ui.button, content="연도 전체 선택").click()
            select_period(user, "2024-01", "2024-01")
            await user.should_see("학습 3개월 · 검증 1개월")
            assert updates[-1] == Selection(
                "features-base", ("2022-03", "2023-01", "2023-02"), "2024-01", "2024-01"
            )
            user.find(marker="year-2022").click()
            [march] = user.find(kind=ui.checkbox, content="2022-03").elements
            [january] = user.find(kind=ui.checkbox, content="2022-01").elements
            assert march.value and not january.value
            user.find(kind=ui.button, content="연도 전체 선택").click()
            await user.should_see(kind=ui.button, content="2022년 · 2/2")
            await user.should_see("학습 4개월 · 검증 1개월")
            user.find(marker="year-2023").click()
            user.find(kind=ui.button, content="연도 선택 해제").click()
            await user.should_see(kind=ui.button, content="2023년 · 0/2")
            assert updates[-1] == Selection(
                "features-base", ("2022-01", "2022-03"), "2024-01", "2024-01"
            )
            user.find(marker="year-2022").click()
            user.find(kind=ui.button, content="연도 선택 해제").click()
            await user.should_see("학습할 월을 선택하세요.")
            assert updates[-1] is None

    asyncio.run(check())


def test_invalid_validation_period_clears_previously_valid_selection(tmp_path):
    sources = catalog(tmp_path, "2023-11", "2023-12", "2024-01", "2024-03")
    updates = []

    async def check():
        async with user_simulation(panel(sources, updates)) as user:
            await user.open("/")
            user.find(kind=ui.checkbox, content="2023-11").click()
            select_period(user, "2023-12", "2024-01")
            await user.should_see("학습 1개월 · 검증 2개월")
            assert updates[-1] == Selection(
                "features-base", ("2023-11",), "2023-12", "2024-01"
            )
            select_period(user, "2024-01", "2024-03")
            await user.should_see("선택한 조합에 학습셋이 없는 월이 있습니다. 2024-02")
            assert updates[-1] is None
            select_period(user, "2023-11", "2023-12")
            await user.should_see("학습 월은 검증 시작 월보다 앞서야 합니다.")
            assert updates[-1] is None
            select_period(user, "2024-03", "2024-01")
            await user.should_see("검증 종료 월은 시작 월 이후로 선택하세요.")
            assert updates[-1] is None
            select_period(user, "2024-03", "2024-03")
            await user.should_see("학습 1개월 · 검증 1개월")
            assert updates[-1] == Selection(
                "features-base", ("2023-11",), "2024-03", "2024-03"
            )

    asyncio.run(check())


def test_empty_catalog_clears_selection_and_shows_no_months():
    updates = []

    async def check():
        async with user_simulation(panel({}, updates)) as user:
            await user.open("/")
            await user.should_see("선택할 학습셋이 없습니다.")
            await user.should_not_see(kind=ui.select, content="피처 조합")
            await user.should_not_see(kind=ui.checkbox)
            await user.should_not_see(kind=ui.button, content="연도 전체 선택")
            assert updates and updates[-1] is None

    asyncio.run(check())
