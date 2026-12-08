"""Display local Optuna runs and follow the study written by the training workflow."""

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import duckdb
from nicegui import run, ui
from optuna.exceptions import OptunaError
from prefect.exceptions import PrefectException

from ai_backend.flows.tuning_pipeline import NoRankedTrials, run_tuning_flow
from ai_backend.training.run_history import HISTORY_ERRORS, Operator, redact_user_home
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_space import TuningSpace
from ai_backend.ui.tuning_results import TuningResults
from ai_backend.ui.tuning_studies import StudyReader, list_local_studies


class TuningWorkspace:
    def __init__(self, storage: Path, apply_trial: Callable[[dict, dict], None]):
        self.storage = storage
        self.reader: StudyReader | None = None
        self.active_name: str | None = None
        self.snapshot: dict | None = None
        self.visible = False

        self.container = ui.column().classes("w-full items-stretch gap-4")
        with self.container:
            with ui.element("section").classes("dashboard-card"):
                with ui.element("div").classes("panel-heading"):
                    ui.html("<h2>로컬 튜닝 이력</h2>")
                    self.refresh_button = ui.button(
                        "새로고침", icon="refresh", on_click=self.refresh
                    ).props("flat dense no-caps")
                with ui.row().classes("w-full items-center"):
                    self.studies = (
                        ui.select([], label="저장된 Study")
                        .props("outlined dense options-dense use-input")
                        .classes("flex-1 min-w-0")
                        .mark("local-study")
                    )
                    self.open_button = (
                        ui.button("결과 열기", on_click=self.open_selected)
                        .props("outline no-caps")
                        .mark("open-study")
                    )
                self.info = ui.label().classes("subtle").props('role="status"')
            self.panel = TuningResults(apply_trial)
            self.timer = ui.timer(1, self.poll, active=False)
        self.container.set_visibility(False)

    def show(self, visible: bool) -> None:
        if self.visible == visible:
            return
        self.visible = visible
        self.container.set_visibility(visible)
        if visible:
            # Run after the mode-change event. Listing studies does not open their databases.
            ui.timer(0.01, self.refresh, once=True)
        self.timer.active = visible and self.reader is not None

    async def refresh(self) -> None:
        try:
            names = await run.io_bound(list_local_studies, self.storage)
        except (OSError, ValueError) as exc:
            self.info.set_text(redact_user_home(str(exc)))
            return
        chosen = self.active_name or self.studies.value
        self.studies.set_options(
            names, value=chosen if chosen in names else next(iter(names), None)
        )
        self.open_button.set_enabled(bool(names) and not self.active_name)
        self.info.set_text(
            "" if names or self.active_name else "저장된 로컬 Study가 없습니다."
        )

    async def open_selected(self) -> None:
        if self.active_name or not self.studies.value:
            return
        self.reader = StudyReader(self.storage, self.studies.value)
        self.snapshot = None
        self.panel.clear()
        self.info.set_text("저장된 실행을 읽는 중")
        await self.poll()

    async def poll(self) -> None:
        reader = self.reader
        if reader is None:
            return
        try:
            report = await run.io_bound(reader.read)
        except (OSError, ValueError) as exc:
            if self.reader is reader:
                self.info.set_text(redact_user_home(str(exc)))
            return
        # A user can switch studies or the worker can finish while the DB is being read.
        if self.reader is not reader:
            return
        if report is None:
            if not self.active_name:
                self.info.set_text("선택한 Study를 찾을 수 없습니다.")
                self.timer.deactivate()
            return
        self.info.set_text("")
        watching = bool(self.active_name) or report.get("status") in {
            "PREPARING",
            "RUNNING",
        }
        if self.snapshot != report:
            self.panel.update(report, active=bool(self.active_name))
            self.snapshot = report
        self.timer.active = watching and self.visible

    async def start(
        self,
        dataset_dir: Path,
        selection: Selection,
        space: TuningSpace,
        trials: int,
        metric: str,
        operator: Operator,
        tracking_dir: Path,
    ) -> None:
        name = f"study-{uuid4().hex}"
        self.active_name = name
        self.reader = StudyReader(self.storage, name)
        self.snapshot = None
        self.open_button.disable()
        self.studies.disable()
        self.refresh_button.disable()
        self.info.set_text("")
        self.panel.start(name, space.algorithm, metric, trials)
        ui.run_javascript(f"getHtmlElement({self.container.id})?.scrollIntoView()")
        self.timer.activate()
        report = None
        try:
            report = await run.io_bound(
                run_tuning_flow,
                dataset_dir,
                selection,
                space,
                storage_dir=self.storage,
                study_name=name,
                n_trials=trials,
                selection_metric=metric,
                tracking_dir=tracking_dir,
                operator=operator,
            )
        except NoRankedTrials as exc:
            report = exc.summary
        except (
            *HISTORY_ERRORS,
            RuntimeError,
            ValueError,
            duckdb.Error,
            OptunaError,
            PrefectException,
        ) as exc:
            self.panel.error(redact_user_home(str(exc)))
        finally:
            self.reader = None
            self.timer.deactivate()
            await self.refresh()
            self.active_name = None
            self.refresh_button.enable()
            self.studies.enable()
            self.open_button.set_enabled(bool(self.studies.options))
            if name in self.studies.options:
                self.studies.set_value(name)
        if report is not None:
            self.panel.update(report)
