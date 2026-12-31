from types import SimpleNamespace

import pytest
from nicegui.testing.user_simulation import user_simulation

from ai_backend.training.feature_selection import SEOUL_WEATHER
from ai_backend.ui.rl_compatibility import incompatible, preview
from ai_backend.ui.training_features import TrainingFeaturePicker


@pytest.mark.parametrize("city", ["seoul", "daejeon"])
def test_fixed_preview(city):
    assert incompatible(city, ("month", "weather", "custom_unknown")) == ("custom_unknown",)
    assert "2026-01" in preview(city, 120, (), "2025-12", {})
    assert "연계 불가" in preview(city, 60, (), "2025-12", {})
    assert "미확인" in preview(city, 120, None, "2025-12", {})


def test_fixed_picker(tmp_path):
    import asyncio

    state = SimpleNamespace(recommendation=None, copied_model=None)
    period = SimpleNamespace(validation_end="2025-03", max_minutes=120)

    def page():
        def change():
            picker.summarize(state)
            picker.show_compatibility(state, period, "seoul", ("2025-12",))

        picker = TrainingFeaturePicker(change)
        picker.configure(
            "seoul", tmp_path, "profile", ("month", "bus", "weather", "precipitation"), {}
        )
        change()

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_not_see(marker="rl-fixed-only")
            await user.should_see("외부 자료 5묶음")
            await user.should_see("2026-01")
            [mode] = user.find(marker="training-feature-mode").elements
            with user:
                mode.set_value("subset")
            [selected] = user.find(marker="training-features").elements
            with user:
                selected.set_value(list(SEOUL_WEATHER))
            await user.should_see("강화학습 후보 · 외부 자료 4묶음")
            await user.should_not_see("강화학습 연계 불가")

    asyncio.run(exercise())


def test_seoul_weather_options_are_regional():
    groups = tuple(SEOUL_WEATHER)
    assert incompatible("seoul", groups) == ()
    assert incompatible("daejeon", groups) == groups
