"""Check browser edits to an Optuna search draft before starting a study."""

import asyncio

from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.ui.training_settings_form import training_settings_form
from ai_backend.ui.training_settings_state import TrainingSettingsState


def test_search_bounds_objectives_and_trial_budget_update_live():
    state = TrainingSettingsState()

    def page():
        training_settings_form(state, lambda: None)

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(marker="mode-optuna").click()
            assert state.mode == "optuna"
            budget = user.find(marker="tuning-trials").elements.pop()
            slider = user.find(kind=ui.slider).elements.pop()
            with user:
                budget.set_value("0")
            await user.should_see("Trial 횟수는 1 이상의 정수여야 합니다.")
            with user:
                slider.set_value(3)
            await user.should_see("최대 12회 학습")
            assert state.trial_count == 3 and budget.value == "3"

            low = user.find(marker="tuning-rounds-low").elements.pop()
            high = user.find(marker="tuning-rounds-high").elements.pop()
            with user:
                low.set_value("3")
                high.set_value("2")
            await user.should_see("최솟값은 최댓값보다 클 수 없습니다.")
            with user:
                high.set_value("4")
            assert state.tuning_space().ranges["rounds"].high == 4

            user.find(marker="algorithm-catboost").click()
            await user.should_see(marker="tuning-delta-low")
            user.find(marker="tuning-objective-Huber").click()
            await user.should_not_see(marker="tuning-delta-low")
            assert "Huber" not in state.tuning_space().objectives
            assert "delta" not in state.tuning_space().ranges
            user.find(marker="algorithm-random_forest").click()
            await user.should_see("트리 개수 (rounds)")
            await user.should_not_see(marker="tuning-learning_rate-low")
            user.find(marker="tuning-objective-absolute_error").click()
            assert state.tuning_space().objectives == ("squared_error",)
            with user:
                user.find(marker="tuning-max_samples-high").elements.pop().set_value(
                    "0.3"
                )
            assert state.tuning_space().ranges["max_samples"].high == 0.3
            user.find(marker="algorithm-lightgbm").click()
            assert state.tuning_space().ranges["rounds"].low == 3
            assert user.find(marker="tuning-rounds-high").elements.pop().value == "4"
            assert state.trial_count == 3

    asyncio.run(interact())


def test_fast_preset_edits_and_budget_are_restored_per_algorithm():
    state = TrainingSettingsState()
    state.model_count = 6
    state.set_mode("optuna")

    async def interact():
        async with user_simulation(
            lambda: training_settings_form(state, lambda: None)
        ) as user:
            await user.open("/")
            await user.should_see("180,000회")
            assert state.tuning_options()["early_stopping"] is None
            assert state.tuning_options()["pruning"] is None
            user.find(marker="tuning-pruning").click()
            await user.should_see("30분은 보고 전용")
            with user:
                user.find(marker="tuning-pruning-min-references").elements.pop().set_value("4")
            assert state.tuning_options()["pruning"]["min_references"] == 4
            assert state.tuning_options()["early_stopping"] is None
            user.find(marker="tuning-early-stopping").click()
            await user.should_see(marker="tuning-patience")
            with user:
                user.find(marker="tuning-patience").elements.pop().set_value("8")
            with user:
                user.find(marker="tuning-preset").elements.pop().set_value(
                    "lightgbm-fast"
                )
            await user.should_see("9,000회")
            assert (
                state.trial_count == 5
                and state.tuning_options()["tpe_startup_trials"] == 2
            )
            assert state.tuning_space().objectives == ("regression",)
            with user:
                user.find(marker="tuning-rounds-high").elements.pop().set_value("240")
                user.find(marker="tuning-startup").elements.pop().set_value("5")
            await user.should_see("7,200회")
            await user.should_see("적응형 탐색")
            user.find(marker="algorithm-xgboost").click()
            await user.should_not_see(marker="tuning-preset")
            assert state.preset == "standard"
            assert state.tuning_options()["early_stopping"] is None
            user.find(marker="algorithm-lightgbm").click()
            assert state.tuning_options()["tpe_startup_trials"] == 5
            assert state.tuning_space().ranges["rounds"].high == 240
            restored = TrainingSettingsState.from_tab(state.tab_snapshot())
            assert restored.tuning_options()["early_stopping"]["patience"] == 8
            assert restored.tuning_options()["pruning"]["min_references"] == 4
            with user:
                user.find(marker="tuning-startup").elements.pop().set_value("-1")
            await user.should_see("0 이상의 정수")

    asyncio.run(interact())
