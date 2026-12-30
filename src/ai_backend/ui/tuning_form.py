"""Render editable bounds for the current algorithm's shared Model C search space."""

from collections.abc import Callable

from nicegui import ui

from ai_backend.training.tuning_options import (
    FAST,
    search_budget,
)
from ai_backend.ui.training_settings_state import TrainingSettingsState

PRESET_LABELS = {"standard": "기본 탐색", FAST: "LightGBM 빠른 탐색"}


def tuning_form(
    state: TrainingSettingsState,
    on_change: Callable[[], None],
    redraw: Callable[[], None],
) -> None:
    def select_preset(event) -> None:
        state.set_preset({"preset": event.value})
        redraw()
        on_change()

    if state.algorithm == "lightgbm":
        ui.select(
            PRESET_LABELS,
            label="새 Study 탐색 방식",
            value=state.preset,
            on_change=select_preset,
        ).props("outlined dense").classes("w-full").mark("tuning-preset")

    draft = state.tuning_draft
    schema = state.schema

    def change_loss(key: str, checked: bool) -> None:
        chosen = set(draft["objectives"])
        if checked:
            chosen.add(key)
        else:
            chosen.discard(key)
        draft["objectives"] = [key for key in schema.objectives if key in chosen]
        active = state.active_tuning_ranges()
        for name, row in bound_rows.items():
            row.set_visibility(name in active)
        update_cost()
        on_change()

    def change_bound(key: str, side: str, value: str) -> None:
        draft["ranges"][key][side] = value
        update_cost()
        on_change()

    ui.label("손실함수 후보").classes("settings-subtitle")
    with ui.row().classes("w-full items-center gap-x-5 gap-y-1"):
        for key, title in schema.objectives.items():
            ui.checkbox(
                title,
                value=key in draft["objectives"],
                on_change=lambda e, k=key: change_loss(k, e.value),
            ).props("dense").mark(f"tuning-objective-{key}")

    with ui.row().classes("w-full items-center gap-4"):
        trial_input = (
            ui.input("Trial 횟수", value=str(state.trial_input))
            .props("outlined dense inputmode=numeric")
            .classes("w-32")
            .mark("tuning-trials")
        )
        try:
            initial_count = state.trial_count
        except ValueError:
            initial_count = 1
        slider = (
            ui.slider(min=1, max=max(100, initial_count), step=1, value=initial_count)
            .props('label aria-label="Trial 횟수 조절"')
            .classes("flex-1 min-w-40")
        )

    def change_startup(event) -> None:
        state.startup_input = event.value
        update_cost()
        on_change()

    ui.input(
        "TPE 초기 후보 수",
        value=state.startup_input,
        placeholder="Optuna 기본값",
        on_change=change_startup,
    ).props("outlined dense inputmode=numeric").mark("tuning-startup")
    notice = ui.label().classes("text-amber-9").mark("tuning-startup-notice")
    cost = ui.label().classes("subtle").mark("tuning-fit-count")

    def update_cost() -> None:
        notice.set_text("")
        try:
            count = state.trial_count
        except ValueError:
            cost.set_text("Trial 횟수를 입력하면 예상 학습 횟수가 표시됩니다.")
            return
        try:
            controls = state.controls()
            notice.set_text(controls.startup_notice("tpe", count))
            cost.set_text(search_budget(state.tuning_space(), count, state.model_count))
        except ValueError:
            cost.set_text("탐색 설정을 확인하세요.")
        slider.props["max"] = max(100, count)
        slider.set_value(count)

    def change_trials(e) -> None:
        state.trial_input = e.value
        update_cost()
        on_change()

    trial_input.on_value_change(change_trials)
    slider.on_value_change(lambda e: trial_input.set_value(str(int(e.value))))
    update_cost()

    ui.label("파라미터 탐색 범위").classes("settings-subtitle")
    bound_rows = {}
    active = state.active_tuning_ranges()
    for key, interval in draft["ranges"].items():
        rule = schema.numeric[key]
        keyboard = "numeric" if isinstance(rule.default, int) else "decimal"
        with ui.column().classes("w-full gap-1") as row:
            mode = " · 로그 간격" if interval["log"] else ""
            ui.label(f"{rule.label} ({key}){mode}").classes("text-sm font-medium")
            with ui.row().classes("w-full flex-nowrap gap-2"):
                for side, label in (("low", "최솟값"), ("high", "최댓값")):
                    ui.input(
                        label,
                        value=str(interval[side]),
                        on_change=lambda e, k=key, s=side: change_bound(k, s, e.value),
                    ).props(f"outlined dense inputmode={keyboard}").classes(
                        "flex-1 min-w-0"
                    ).mark(f"tuning-{key}-{side}")
        row.set_visibility(key in active)
        bound_rows[key] = row
