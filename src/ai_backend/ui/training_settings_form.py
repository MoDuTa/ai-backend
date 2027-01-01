"""Schema-driven controls for Model C training in the local dashboard."""

from collections.abc import Callable
from functools import partial

from nicegui import ui

from ai_backend.training.training_settings import ALGORITHM_LABELS, TRAINING_ALGORITHMS
from ai_backend.ui.training_settings_state import TrainingSettingsState
from ai_backend.ui.tuning_form import tuning_form
from ai_backend.ui.workspace_elements import workspace_heading

MODE_LABELS = {
    "default": "기본 설정",
    "custom": "사용자 정의",
    "optuna": "Optuna 자동 튜닝",
}
_CHOICE_LABELS = {
    "grow_policy": "트리 성장 방식",
    "bootstrap_type": "부트스트랩 표본 추출 방식",
    "boosting_type": "부스팅 방식",
}
_STYLE = """
.model-settings .settings-algorithms {
    display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px;
}
@media (max-width: 480px) {
    .model-settings .settings-algorithms {grid-template-columns:1fr;}
}
.model-settings .settings-algorithm {
    min-height:46px; padding:7px 10px; background:#fff; color:#405465;
    border:1px solid var(--line); border-radius:10px; font-weight:650;
}
.model-settings .settings-algorithm[aria-pressed="true"] {
    color:#075d50; border-color:#087765; background:var(--mint); box-shadow:inset 0 0 0 1px #087765;
}
.model-settings .settings-modes {
    display:inline-flex; flex-wrap:wrap; gap:3px; padding:3px; align-self:flex-start;
    background:#eef3f4; border-radius:9px;
}
.model-settings .settings-mode {border-radius:7px; color:#435766; min-height:33px;}
.model-settings .settings-mode[aria-pressed="true"] {
    background:#fff; color:#075d50; box-shadow:0 1px 4px #17393220;
}
.model-settings .settings-grid {
    display:grid; grid-template-columns:repeat(auto-fit,minmax(min(190px,100%),1fr)); gap:12px 14px;
}
.model-settings .settings-readout {
    display:flex; justify-content:space-between; gap:12px; align-items:baseline;
    min-width:0; padding:8px 0; border-bottom:1px solid var(--line);
}
.model-settings .settings-readout-value {font-weight:650; overflow-wrap:anywhere;}
.model-settings .settings-subtitle {margin:0; font-size:.95rem; font-weight:700;}
.model-settings .settings-field {min-width:0; width:100%;}
.model-settings .settings-field .q-field__bottom {font-family:ui-monospace,monospace; font-size:.73rem;}
.model-settings .settings-advanced {border-top:1px solid var(--line); border-radius:0;}
.model-settings .settings-advanced .q-item {padding-left:0; padding-right:0;}
.model-settings .settings-advanced .settings-grid {padding:2px 0 10px;}
.model-settings .settings-error {color:#a12921; font-size:.88rem; line-height:1.45;}
"""


def training_settings_form(
    state: TrainingSettingsState, on_change: Callable[[], None]
) -> Callable[[], None]:
    """Update one client's draft while keeping the active input and its cursor intact."""
    ui.add_css(_STYLE)
    numeric_inputs: dict[str, ui.input] = {}

    def update_validation() -> None:
        try:
            if state.mode == "optuna":
                state.tuning_space()
                state.tuning_options()
                _ = state.trial_count
            else:
                state.resolved()
            message = ""
        except ValueError as exc:
            message = str(exc)
        error.set_text(message)
        error.set_visibility(bool(message))

    def update_value(key: str, value: object) -> None:
        state.set_value(key, value)
        if key == "objective" or key in state.schema.choices:
            visible = state.visible_numeric()
            for name, field in numeric_inputs.items():
                field.set_visibility(name in visible)
        fields_changed()

    def fields_changed() -> None:
        update_validation()
        on_change()

    def render_fields(advanced: bool) -> None:
        schema = state.schema
        readonly = state.mode == "default"
        values = state.values
        visible = state.visible_numeric()
        with ui.element("div").classes("settings-grid"):
            selectors = (
                schema.choices if advanced else {"objective": tuple(schema.objectives)}
            )
            for key, choices in selectors.items():
                label = _CHOICE_LABELS[key] if advanced else "손실함수"
                options = (
                    dict(schema.objectives)
                    if key == "objective"
                    else {c: c for c in choices}
                )
                if readonly:
                    readout(label, options[values[key]])
                else:
                    ui.select(
                        options,
                        value=values[key],
                        label=label,
                        on_change=lambda event, name=key: update_value(
                            name, event.value
                        ),
                    ).props(f'outlined dense options-dense hint="{key}"').classes(
                        "settings-field"
                    ).mark(f"setting-{key}")

            for key, rule in schema.numeric.items():
                if rule.advanced != advanced:
                    continue
                if readonly:
                    if key in visible:
                        readout(rule.label, str(values[key]))
                    continue
                # A text input forwards each keystroke, including partial numbers.
                # The shared resolver checks the final value before enabling a run.
                keyboard = "numeric" if isinstance(rule.default, int) else "decimal"
                field = (
                    ui.input(
                        rule.label,
                        value=str(values[key]) if values[key] is not None else "",
                        on_change=lambda event, name=key: update_value(
                            name, event.value
                        ),
                    )
                    .props(f'outlined dense inputmode={keyboard} hint="{key}"')
                    .classes("settings-field")
                    .mark(f"setting-{key}")
                )
                numeric_inputs[key] = field
                field.set_visibility(key in visible)

    def readout(label: str, value: str) -> None:
        with ui.element("div").classes("settings-readout"):
            ui.label(label).classes("subtle")
            ui.label(value).classes("settings-readout-value")

    def render_parameters() -> None:
        numeric_inputs.clear()
        parameters.clear()
        if state.mode == "optuna":
            with parameters:
                tuning_form(state, fields_changed, render_parameters)
            update_validation()
            return
        with parameters:
            render_fields(advanced=False)
            with (
                ui.expansion("고급 설정", icon="tune")
                .classes("w-full settings-advanced")
                .mark("settings-advanced")
            ):
                render_fields(advanced=True)
            if state.mode == "custom":
                ui.button(
                    "기본값으로 초기화", icon="restart_alt", color=None, on_click=reset
                ).props("flat dense no-caps").classes("self-start text-primary").mark(
                    "settings-reset"
                )
        update_validation()

    def select(algorithm: bool, key: str) -> None:
        if algorithm:
            if key == state.algorithm:
                return
            state.set_algorithm(key)
        else:
            if key == state.mode:
                return
            state.set_mode(key)
        redraw()

    def redraw() -> None:
        for name, button in algorithms.items():
            active = name == state.algorithm
            button.props["aria-pressed"] = str(active).lower()
            button.set_icon("check_circle" if active else "radio_button_unchecked")
        for name, button in modes.items():
            button.props["aria-pressed"] = str(name == state.mode).lower()
        render_parameters()
        on_change()

    def reset() -> None:
        state.reset()
        render_parameters()
        on_change()

    with (
        ui.element("section")
        .classes("dashboard-card model-settings")
        .props('aria-label="모델 학습 설정"')
    ):
        with ui.element("div").classes("panel-heading"):
            workspace_heading("모델 설정", "tune")
        ui.html('<h3 class="settings-subtitle">알고리즘</h3>')
        algorithms = {}
        with (
            ui.element("div")
            .classes("settings-algorithms")
            .props('role="group" aria-label="알고리즘"')
        ):
            for key in TRAINING_ALGORITHMS:
                active = state.algorithm == key
                button = (
                    ui.button(
                        ALGORITHM_LABELS[key],
                        color=None,
                        icon="check_circle" if active else "radio_button_unchecked",
                        on_click=partial(select, True, key),
                    )
                    .props("unelevated no-caps")
                    .classes("settings-algorithm")
                    .mark(f"algorithm-{key}")
                )
                button.props["aria-pressed"] = str(active).lower()
                algorithms[key] = button

        ui.html('<h3 class="settings-subtitle">학습 모드</h3>')
        modes = {}
        with (
            ui.element("div")
            .classes("settings-modes")
            .props('role="group" aria-label="학습 모드"')
        ):
            for key, label in MODE_LABELS.items():
                button = (
                    ui.button(label, color=None, on_click=partial(select, False, key))
                    .props("unelevated no-caps")
                    .classes("settings-mode")
                    .mark(f"mode-{key}")
                )
                button.props["aria-pressed"] = str(state.mode == key).lower()
                modes[key] = button
        parameters = ui.column().classes("w-full gap-3 items-stretch")
        error = (
            ui.label()
            .props('role="status" aria-live="polite"')
            .classes("settings-error")
            .mark("settings-error")
        )
        render_parameters()
    return redraw
