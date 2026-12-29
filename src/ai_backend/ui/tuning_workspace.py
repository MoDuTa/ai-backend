"""Follow local Optuna runs and open or publish completed versions on the team Drive."""

from collections.abc import Awaitable, Callable
from pathlib import Path
from time import monotonic
from uuid import uuid4

import duckdb
from nicegui import run, ui
from optuna.exceptions import OptunaError
from prefect.exceptions import PrefectException

from ai_backend.features import local_data
from ai_backend.features.regions import SEOUL
from ai_backend.flows.tuning_pipeline import NoRankedTrials, run_tuning_flow
from ai_backend.training.run_history import HISTORY_ERRORS, Operator, redact_user_home
from ai_backend.training.study_sharing import (
    list_shared_studies,
    publish_study,
)
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_context import TuningContext
from ai_backend.training.tuning_space import TuningSpace, tuning_space_from_config
from ai_backend.ui.training_job import TrainingJob
from ai_backend.ui.tuning_results import TuningResults
from ai_backend.ui.tuning_studies import StudyReader, list_local_studies


class TuningWorkspace:
    def __init__(
        self,
        storage: Path,
        apply_trial: Callable[[dict, dict], None],
        get_drive: Callable[[], Path | None] = lambda: None,
        *,
        on_resume: Callable[[], Awaitable[None]] | None = None,
        can_resume: Callable[[], bool] = lambda: True,
        region: str = SEOUL,
        job: TrainingJob | None = None,
    ):
        self.context = TuningContext(region)
        self.job = job
        self.get_drive = get_drive
        self.can_resume = can_resume
        self.shared_open = False
        self.sharing = False
        self.request = 0
        self.storage = storage
        self.reader: StudyReader | None = None
        self.active_name: str | None = None
        self.snapshot: dict | None = None
        self.visible = False
        self._retry_until = 0.0

        self.container = ui.column().classes("w-full items-stretch gap-4")
        with self.container:
            with ui.element("section").classes("dashboard-card"):
                with ui.element("div").classes("panel-heading"):
                    ui.html("<h2>튜닝 이력</h2>")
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
                    self.resume_button = (
                        ui.button("이어 실행", icon="play_arrow", on_click=on_resume)
                        .props("outline no-caps")
                        .mark("resume-study")
                    )
                    self.resume_button.set_visibility(on_resume is not None)
                    self.studies.on_value_change(lambda: self._drive_controls())
                self.share_button = (
                    ui.button(
                        "완료 Study를 Drive에 공유",
                        icon="cloud_upload",
                        on_click=self.publish,
                    )
                    .props("outline no-caps")
                    .mark("share-study")
                )
                with ui.row().classes("w-full items-center"):
                    self.shared = (
                        ui.select({}, label="공유 Drive Study")
                        .props("outlined dense options-dense use-input")
                        .classes("flex-1 min-w-0")
                        .mark("shared-study")
                    )
                    self.open_shared_button = (
                        ui.button("공유 결과 열기", on_click=self.open_shared)
                        .props("outline no-caps")
                        .mark("open-shared-study")
                    )
                self.drive_info = ui.label().classes("subtle").props('role="status"')
                self.info = ui.label().classes("subtle").props('role="status"')
            self.panel = TuningResults(apply_trial)
            self.timer = ui.timer(1, self.poll, active=False)
        self.container.set_visibility(False)
        self._drive_controls()

    def show(self, visible: bool) -> None:
        if self.visible == visible:
            return
        self.visible = visible
        self.container.set_visibility(visible)
        if visible:
            # Run after the mode-change event. Listing studies does not open their databases.
            ui.timer(0.01, self.refresh, once=True)
        self.timer.active = visible and self.reader is not None

    @property
    def resumable_study(self) -> dict | None:
        report = self.snapshot
        if (
            report
            and not self.active_name
            and not self.shared_open
            and self.studies.value == report["study_id"]
            and report["status"] != "COMPLETE"
            and report["remaining_trials"] > 0
        ):
            return report
        return None

    def update_resume_button(self) -> None:
        self.resume_button.set_enabled(
            self.can_resume() and self.resumable_study is not None
        )

    def _drive_controls(self) -> None:
        self.update_resume_button()
        connected = self.get_drive() is not None
        self.shared.set_enabled(connected and not self.active_name)
        self.open_shared_button.set_enabled(
            connected and bool(self.shared.options) and not self.active_name
        )
        self.share_button.set_enabled(
            bool(
                connected
                and not self.sharing
                and not self.active_name
                and not self.shared_open
                and self.snapshot
                and not local_data.local_profile(self.snapshot.get("profile", ""))
                and not self.snapshot.get("local_only")
                and self.snapshot.get("status") == "COMPLETE"
            )
        )

    def drive_changed(self) -> None:
        """Drop results read from the previous Drive when the data workspace reconnects."""
        self.request += 1
        self.shared.set_options({}, value=None)
        self.drive_info.set_text("")
        if self.shared_open:
            self.shared_open = False
            self.snapshot = None
            self.panel.clear()
            self.info.set_text("")
        self._drive_controls()
        if self.visible:
            ui.timer(0.01, self.refresh_shared, once=True)

    async def refresh_shared(self) -> None:
        drive = self.get_drive()
        if drive is None:
            self.shared.set_options({}, value=None)
            self.drive_info.set_text(
                "공유 Drive를 연결하면 팀의 Study를 볼 수 있습니다."
            )
        else:
            try:
                options = await run.io_bound(
                    list_shared_studies, drive, region=self.context.region
                )
            except (ValueError, OSError) as exc:
                if drive == self.get_drive():
                    self.shared.set_options({}, value=None)
                    self.drive_info.set_text(redact_user_home(str(exc)))
            else:
                if drive != self.get_drive():
                    return
                previous = self.shared.value
                self.shared.set_options(
                    options,
                    value=previous
                    if previous in options
                    else next(iter(options), None),
                )
                self.drive_info.set_text(
                    "" if options else "Drive에 공유된 Study가 없습니다."
                )
        self._drive_controls()

    async def refresh(self) -> None:
        await self.refresh_local()
        await self.refresh_shared()

    async def refresh_local(self) -> None:
        try:
            names = await run.io_bound(
                list_local_studies, self.storage, region=self.context.region
            )
        except (OSError, ValueError) as exc:
            self.info.set_text(redact_user_home(str(exc)))
            return
        live = self.job.tuning if self.job else None
        follow = (
            live
            and live.region == self.context.region
            and (
                live.status == "RUNNING"
                or (live.status == "FAILED" and self.job.occupied)
            )
            and live.study_id in names
            and not self.shared_open
            and not self.reader
            and not self.snapshot
            and not self.active_name
        )
        chosen = live.study_id if follow else self.active_name or self.studies.value
        self.studies.set_options(
            names, value=chosen if chosen in names else next(iter(names), None)
        )
        self.open_button.set_enabled(bool(names) and not self.active_name)
        if follow:
            await self.open_selected()
        elif (
            self.reader
            and not self.active_name
            and not self.shared_open
            and self.studies.value == self.reader.study_name
        ):
            # Refresh the selected local run even after a previous poll stopped.
            await self.poll()
        elif not self.shared_open:
            self.info.set_text(
                "" if names or self.active_name else "저장된 로컬 Study가 없습니다."
            )

    async def open_selected(self) -> None:
        if self.active_name or not self.studies.value:
            return
        self.request += 1
        self.shared_open = False
        self._retry_until = 0.0
        self.reader = StudyReader(
            self.storage, self.studies.value, region=self.context.region
        )
        self.snapshot = None
        self.panel.clear()
        self._drive_controls()
        self.info.set_text("저장된 실행을 읽는 중")
        await self.poll()

    async def open_shared(self) -> None:
        if self.shared.value:
            await self._open_shared(self.shared.value)

    async def open_origin(self, origin: dict) -> None:
        """Look up a model's exact published revision and show the trial used to fit it."""
        key = f"{origin.get('study_uuid', '')}/{origin.get('share_digest', '')}"
        await self._open_shared(key, origin)

    async def _open_shared(self, key: str, origin: dict | None = None) -> None:
        if self.active_name:
            self.info.set_text("진행 중인 탐색이 완료되면 공유 Study를 열 수 있습니다.")
            return
        drive = self.get_drive()
        self.request += 1
        ticket = self.request
        self.reader = self.snapshot = None
        self.shared_open = True
        self.timer.deactivate()
        self.panel.clear()
        self._drive_controls()
        if drive is None:
            self.info.set_text("공유 Study를 확인할 Drive를 연결하세요.")
            return
        self.info.set_text("공유 Study 파일을 확인하는 중")
        try:
            uuid, digest = key.split("/")
            report = await run.io_bound(self.context.shared, drive, uuid, digest)
            if ticket != self.request or drive != self.get_drive():
                return
            self.panel.update(report)
            if origin is not None:
                if origin.get("study_id") != report["study_id"]:
                    raise ValueError("모델에 기록된 Study 이름이 공유본과 다릅니다.")
                self.panel.show_origin_trial(origin.get("trial_number"))
            # The model-details link may be used before the asynchronous catalog refresh.
            options = dict(self.shared.options)
            options.setdefault(
                key, f"{report['study_id']} · {report['algorithm']} · {digest[:10]}"
            )
            self.shared.set_options(options, value=key)
            self.snapshot = report
            self.info.set_text(f"공유 Study · {report['study_id']} · {digest[:10]}")
        except (ValueError, OSError) as exc:
            if ticket == self.request:
                self.panel.clear()
                message = (
                    "Drive에서 해당 버전의 파일을 찾을 수 없습니다."
                    if isinstance(exc, FileNotFoundError)
                    else redact_user_home(str(exc))
                )
                self.info.set_text(f"공유 Study를 열 수 없습니다. {message}")

    async def publish(self) -> None:
        report, drive = self.snapshot, self.get_drive()
        if (
            not report
            or report.get("status") != "COMPLETE"
            or self.active_name
            or self.shared_open
            or drive is None
            or self.sharing
        ):
            return
        self.sharing = True
        self._drive_controls()
        try:
            self.context.check(report)
            digest = await run.io_bound(publish_study, drive, report)
            if self.snapshot is report and drive == self.get_drive():
                self.reader = None
                self.timer.deactivate()
                self.snapshot = {**report, "share_digest": digest}
                self.panel.update(self.snapshot)
                self.info.set_text(
                    f"Study 공유 완료 · {report['study_id']} · {digest[:10]}"
                )
            await self.refresh_shared()
        except (ValueError, OSError) as exc:
            if self.snapshot is report and drive == self.get_drive():
                self.info.set_text(redact_user_home(str(exc)))
        finally:
            self.sharing = False
            self._drive_controls()

    async def poll(self) -> None:
        reader = self.reader
        if reader is None:
            return
        previous = reader.event
        previous_preparing = reader.timings.get("preparing_attempt")
        try:
            report = await run.io_bound(reader.read)
        except (OSError, ValueError) as exc:
            if self.reader is reader:
                self.info.set_text(redact_user_home(str(exc)))
            return
        # A user can switch studies or the worker can finish while the DB is being read.
        if self.reader is not reader:
            return
        event = reader.event
        live = self.job.tuning if self.job else None
        same_study = (
            live and live.region == reader.region and live.study_id == reader.study_name
        )
        same_run = same_study and event and live.execution_id == event.execution_id
        # Never display a newer attempt with the previous attempt's timings.
        newer_attempt = (
            same_run and not reader.busy_reads and live.attempt > event.attempt
        )
        if same_run and live.attempt == event.attempt and live.seq > event.seq:
            event = live
        self.panel.show_progress(event, reader.timings)
        # A failed Prefect attempt is visible before the next attempt starts.
        if event and event.status != "FAILED":
            self._retry_until = 0.0
        elif (
            event
            and not self._retry_until
            and previous
            and previous.status == "RUNNING"
            and previous.execution_id == event.execution_id
            and previous.attempt == event.attempt
        ):
            # Cover the four-second Prefect delay plus two polling ticks.
            self._retry_until = monotonic() + 6
        retrying = bool(
            (event is None or event.status == "FAILED")
            and not reader.busy_reads
            and (
                monotonic() < self._retry_until
                or (
                    same_study
                    and self.job.occupied
                    and (same_run or (event is None and live.status == "FAILED"))
                )
            )
        )
        preparing = reader.timings.get("preparing_attempt")
        running = bool(
            not reader.busy_reads and (preparing or (event and event.status == "RUNNING"))
        )
        watching = bool(
            self.active_name
            or running
            or retrying
            or newer_attempt
            or reader.retry_progress
        )
        if report is None:
            if reader.busy_reads:
                self.info.set_text("진행 기록 조회 지연")
            elif running:
                self.info.set_text("입력 준비 중")
            elif retrying:
                self.info.set_text("재시도 대기 중")
            elif event:
                self.info.set_text(
                    "입력 준비 실패" if event.status == "FAILED" else "입력 준비 중단"
                )
            elif not self.active_name:
                self.info.set_text("선택한 Study를 찾을 수 없습니다.")
            self.timer.active = watching and self.visible
            return
        message = "재시도 대기 중" if retrying and not preparing else ""
        self.info.set_text("진행 기록 조회 지연" if reader.busy_reads else message)
        active = bool(self.active_name or running)
        pending = report.get("status") in {"PREPARING", "RUNNING"}
        watching = watching or (pending and (event is None or reader.busy_reads > 0))
        if (
            self.snapshot != report
            or self.panel.active != (active or pending)
            or previous_preparing != preparing
        ):
            self.panel.update(report, active=active)
            if preparing:
                self.panel.status.set_text(f"시도 {preparing} · 입력 준비 중")
            self.snapshot = report
            self._drive_controls()
        self.timer.active = watching and self.visible

    async def resume(
        self, report: dict, dataset_dir: Path, operator: Operator, tracking_dir: Path
    ) -> None:
        self.context.check(report)
        from ai_backend.features.target_bundle import policy_for
        validation = report["validation_months"]
        await self.start(
            dataset_dir,
            Selection(
                report["profile"],
                tuple(report["training_months"]),
                validation[0],
                validation[-1],
                report.get("max_minutes", 60), policy_for(report),
            ),
            tuning_space_from_config(report["algorithm"], report["search_space"]),
            report["n_trials"],
            report["selection_metric"],
            operator,
            tracking_dir,
            saved=report,
        )

    async def start(
        self,
        dataset_dir: Path,
        selection: Selection,
        space: TuningSpace,
        trials: int,
        metric: str,
        operator: Operator,
        tracking_dir: Path,
        *,
        saved: dict | None = None,
        training_features: tuple[str, ...] | None = None,
        expected_datasets: dict[str, str] | None = None,
    ) -> None:
        name = saved["study_id"] if saved else f"study-{uuid4().hex}"
        self.request += 1
        self.shared_open = False
        self.active_name = name
        self._retry_until = 0.0
        self._drive_controls()
        reader = self.reader = StudyReader(self.storage, name, region=self.context.region)
        self.panel.show_progress(None, {})
        self.snapshot = None
        self.open_button.disable()
        self.studies.disable()
        self.refresh_button.disable()
        self.info.set_text("")
        resume_options = {}
        if saved:
            training_features = saved.get("training_features")
            resume_options = {
                "resume": True,
                "sampler": saved["sampler"],
                "seed": saved["seed"],
                "timeout_seconds": saved.get("timeout_seconds"),
                "workflow_experiment": saved.get("workflow_experiment"),
            }
            self.panel.update(saved, active=True)
        else:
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
                region=self.context.region,
                storage_dir=self.storage,
                study_name=name,
                on_progress=self.job.tuning_sink() if self.job else None,
                n_trials=trials,
                selection_metric=metric,
                tracking_dir=tracking_dir,
                operator=operator,
                training_features=training_features,
                expected_datasets=expected_datasets,
                **resume_options,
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
            # Recover the persisted trials if the flow stopped before returning its report.
            reader, self.reader = self.reader, None
            error = redact_user_home(str(exc))
            try:
                report = await run.io_bound(reader.read)
            except (OSError, ValueError):
                report = None
            if report is None:
                self.panel.error(error)
            else:
                ui.notify(error, type="warning")
        finally:
            self.reader = None
            self.timer.deactivate()
            await self.refresh_local()
            if report is not None:
                # Keep actions disabled until all asynchronous work has finished.
                await run.io_bound(reader.read_progress, report.get("study_uuid"))
            self.active_name = None
            self.refresh_button.enable()
            self.studies.enable()
            self.open_button.set_enabled(bool(self.studies.options))
            if name in self.studies.options:
                self.studies.set_value(name)
        if report is not None:
            self.snapshot = report
            self.panel.update(report)
            self.panel.show_progress(reader.event, reader.timings)
            if reader.retry_progress:
                self.reader = reader
                self.timer.active = self.visible
        self._drive_controls()
