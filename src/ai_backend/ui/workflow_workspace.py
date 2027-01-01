"""Launch, inspect and resume the local Prefect training workflow."""

from asyncio import shield
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

from nicegui import events, run, ui

from ai_backend.features.custom_features import custom_labels
from ai_backend.features.dataset_catalog import profile_label
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.regions import DAEJEON, SEOUL, regional_output
from ai_backend.flows.training_pipeline import execute_workflow_result
from ai_backend.flows.workflow_state import (
    LABELS,
    ExperimentSpec,
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
    list_workflows,
)
from ai_backend.training import daejeon_policy
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import (
    Operator,
    local_tracking_dir,
    redact_user_home,
)
from ai_backend.training.training_settings import ALGORITHM_LABELS, training_schema
from ai_backend.training.tuning_options import resolve_tuning_options, search_budget
from ai_backend.ui.daejeon_policy import policy_picker
from ai_backend.ui.horizon_picker import DEFAULT_UI_MINUTES, horizon_options
from ai_backend.ui.monthly_selection import MonthlySelection
from ai_backend.ui.training_job import JOB_BUSY_MESSAGE, TrainingJob
from ai_backend.ui.training_months import weight_slider
from ai_backend.ui.training_settings_state import (
    EarlyStoppingDraft,
    PruningDraft,
    startup_value,
)
from ai_backend.ui.tuning_form import (
    PRESET_LABELS,
    early_stopping_fields,
    pruning_fields,
)
from ai_backend.ui.workflow_comparison import WorkflowComparison
from ai_backend.ui.workflow_experiments import ExperimentForm
from ai_backend.ui.workflow_queue_panel import QueuePanel
from ai_backend.ui.workspace_elements import workspace_heading

STATES = {
    "pending": "대기",
    "running": "실행 중",
    "stopping": "중지 예약 중",
    "stopped": "정지 완료",
    "interrupted": "실행 중단 · 이어 실행 가능",
    "completed": "완료",
    "reused": "재사용",
    "failed": "실패",
}


def stop_feedback(
    accepted: bool | None,
    status: str,
    active: bool,
    *,
    stale_attempt: bool = False,
    publishing: bool = False,
) -> str:
    if stale_attempt:
        return "이전 실행 시도에 대한 정지 요청이 적용되지 않았습니다."
    if status == "stopped":
        return "정지 완료"
    if status == "stopping" and active:
        return "작업 중지 예약 완료" if accepted else "이미 중지가 예약되었습니다."
    if status == "completed":
        return "이미 실행이 완료되었습니다."
    if status == "running" and active and publishing and accepted is False:
        return "최종 게시가 시작되어 정지할 수 없습니다."
    if not active or status != "running":
        return "현재 정지할 수 없는 실행입니다."
    return (
        "중지 예약 결과를 확인할 수 없습니다." if accepted is None else "중지 예약 실패"
    )


def stage_title(key: str) -> str:
    stage, _, month = key.partition(":")
    return f"{LABELS[stage]} · {month}" if month else LABELS[stage]


def workflow_workspace(
    workflow_dir: Path,
    output_dir: Path,
    models_dir: Path,
    get_drive: Callable[[], Path | None],
    operator: Operator,
    on_completed: Callable[[], None],
    *,
    training_job: TrainingJob | None = None,
    region: str = SEOUL,
    is_current: Callable[[], bool] = lambda: True,
    is_visible: Callable[[], bool] = lambda: True,
) -> Callable[[], Awaitable[None]]:
    training_job = training_job if training_job is not None else TrainingJob()
    history_root = regional_output(workflow_dir, region)
    daejeon = region == DAEJEON
    last_record = None
    # 조회 실패로 상세 화면을 비워도 이전 회차의 지연 응답은 계속 차단한다.
    latest_attempts: dict[str, int] = {}
    # 새 회차를 처음 읽기 전에도 이어 실행 이전의 중지 응답을 구분한다.
    execution_tokens: dict[str, object] = {}
    resume_from: tuple[str, int] | None = None
    stop_result = None
    stopped_target = None
    pending_stops: set[tuple[str, int]] = set()
    labels = {}
    feature_request = 0
    with ui.element("main").classes("catalog-layout"):
        with ui.element("section").classes("dashboard-card"):
            workspace_heading("워크플로우 실행", "account_tree")
            ui.label(f"실행자 · {operator.label}").classes("subtle")
            if daejeon:
                ui.label(
                    "대전 타슈 · 정제된 입력으로 월별 학습셋을 생성하고 검증 후 공유합니다."
                ).classes("subtle")
                ui.label("학습은 2025년 6월까지, 검증은 2025년 7~12월입니다.").classes(
                    "subtle"
                )
            minutes = (
                ui.select(
                    horizon_options(),
                    value=DEFAULT_UI_MINUTES,
                    label="워크플로우 최대 예측 시간",
                )
                .props("outlined dense")
                .mark("workflow-horizon")
            )
            estimated = ui.checkbox("학습·검증 정답에 추정 0건 포함", value=False)
            estimated.set_visibility(not daejeon)
            policy = policy_picker("workflow-target-policy") if daejeon else None
            if not daejeon:
                ui.label(
                    "선택하면 미리 생성한 서울 0건 판정표 v1을 사용합니다."
                ).classes("subtle")
                weight_panel, weight = weight_slider("workflow")
                weight_panel.bind_visibility_from(estimated, "value")
            prepare = ui.checkbox(
                "누락된 10분 집계와 선택한 S-DoT 정제", value=not daejeon
            )
            prepare.set_visibility(not daejeon)
            picker = MonthlySelection(
                "workflow",
                get_drive,
                lambda: region,
                lambda: PredictionHorizon(minutes.value),
                estimated,
                policy,
                prepare, datasets=output_dir,
            )
            minutes.on_value_change(picker.invalidate)
            ui.separator()
            title = (
                ui.input("실험 제목 (선택)", placeholder="비워 두면 생성일 사용")
                .props("outlined dense")
                .classes("w-full")
                .mark("workflow-title")
            )
            description = (
                ui.textarea("실험 설명 (선택)", placeholder="비교할 조건이나 가설")
                .props("outlined dense autogrow")
                .classes("w-full")
                .mark("workflow-description")
            )
            algorithm = (
                ui.select(ALGORITHM_LABELS, value="lightgbm", label="학습 알고리즘")
                .props("outlined dense")
                .classes("w-full")
                .mark("workflow-algorithm")
            )
            round_values = {
                key: training_schema(key).numeric["rounds"].default
                for key in ALGORITHM_LABELS
            }
            rounds = (
                ui.number(
                    "학습 반복 횟수",
                    value=round_values[algorithm.value],
                    min=1,
                    step=1,
                    precision=0,
                )
                .props("outlined dense")
                .mark("workflow-rounds")
            )

            def change_algorithm(event) -> None:
                round_values[event.previous_value] = rounds.value
                rounds.set_label(
                    "트리 개수" if event.value == "random_forest" else "학습 반복 횟수"
                )
                rounds.set_value(round_values[event.value])

            algorithm.on_value_change(change_algorithm)
            tune = ui.checkbox("Optuna 탐색 후 추천 설정으로 학습").mark(
                "workflow-tune"
            )
            rounds.bind_visibility_from(
                tune, "value", backward=lambda enabled: not enabled
            )
            with (
                ui.column().classes("w-full gap-1").bind_visibility_from(tune, "value")
            ):
                trials = (
                    ui.number("Trial 횟수", value=5, min=1, step=1, precision=0)
                    .props("outlined dense")
                    .mark("workflow-trials")
                )
                preset = ui.select(
                    PRESET_LABELS, label="새 Study 탐색 방식", value="standard"
                ).props("outlined dense").classes("w-full").mark("workflow-preset")
                preset.bind_visibility_from(algorithm, "value", backward=lambda a: a == "lightgbm")
                startup = ui.input(
                    "TPE 초기 후보 수", placeholder="Optuna 기본값"
                ).props("outlined dense inputmode=numeric").mark("workflow-startup")
                budget = ui.label().classes("subtle").mark("workflow-budget")

                early = EarlyStoppingDraft()
                pruning = PruningDraft()

                def controls():
                    return resolve_tuning_options(algorithm.value, {
                        "preset": preset.value,
                        "tpe_startup_trials": startup_value(startup.value),
                        **(early.options() | pruning.options() if algorithm.value == "lightgbm" else {}),
                    }, selection_metric=metric.value)

                def update_budget():
                    try:
                        options = controls()
                        n = int(trials.value or 0)
                        count = PredictionHorizon(minutes.value).model_count
                        budget.set_text(" ".join((
                            search_budget(options.space(algorithm.value), n, count),
                            options.startup_notice("tpe", n),
                        )))
                    except ValueError as exc:
                        budget.set_text(str(exc))

                def select_preset():
                    options = resolve_tuning_options(algorithm.value, {"preset": preset.value})
                    startup.set_value(str(options.tpe_startup_trials or ""))
                    trials.set_value(5)
                    update_budget()

                def early_changed():
                    update_budget()
                    experiments.invalidate()

                early_stopping_fields(early, "workflow", early_changed).bind_visibility_from(
                    algorithm, "value", backward=lambda a: a == "lightgbm"
                )
                pruning_fields(pruning, "workflow", early_changed).bind_visibility_from(
                    algorithm, "value", backward=lambda a: a == "lightgbm"
                )
                preset.on_value_change(select_preset)
                algorithm.on_value_change(lambda: preset.set_value("standard"))
                for field in (algorithm, minutes, trials, startup):
                    field.on_value_change(update_budget)
            metric = ui.select(
                {key: key.upper() for key in SELECTION_METRICS},
                value="mae",
                label="워크플로우 검증 지표",
            ).props("outlined dense")
            metric.on_value_change(update_budget)
            update_budget()
            ui.separator()
            ui.label("학습 피처와 실험 구성").classes("font-bold")
            experiments = ExperimentForm(
                workflow_dir, picker, tune, lambda: form(), is_current
            )
            for field in (title, description, algorithm, rounds, trials, preset, startup, metric):
                field.on_value_change(experiments.invalidate)
            if not daejeon:
                weight.on_value_change(experiments.invalidate)
            with ui.row().classes("w-full items-center gap-2"):
                start_button = ui.button("워크플로우 실행", icon="play_arrow").props(
                    "unelevated no-caps"
                )
                ui.button(
                    "실행 기록 새로고침", icon="refresh", on_click=lambda: reload()
                ).props("flat no-caps")
            feedback = (
                ui.label()
                .classes("subtle break-all")
                .props('role="status" aria-live="polite"')
            )
        with ui.element("section").classes("dashboard-card"):
            queue = QueuePanel(
                workflow_dir,
                region,
                training_job,
                is_current,
                is_visible,
                lambda key: reload(key),
            )
            ui.separator()
            workspace_heading("실행 기록", "history")
            jobs = (
                ui.select({}, label="워크플로우")
                .mark("workflow-record")
                .props("outlined dense")
                .classes("w-full")
            )
            with ui.row().classes("w-full items-center justify-between gap-2"):
                state = ui.label().classes("font-semibold break-all")
                stop = (
                    ui.button("작업 중지 예약", icon="stop_circle")
                    .props("outline no-caps")
                    .disable()
                )
                resume = (
                    ui.button("이어 실행", icon="replay")
                    .props("outline no-caps")
                    .disable()
                )
            ui.label(
                "중지를 예약하면 현재 단계·모델·Trial·검증 월을 마친 뒤 멈춥니다. 강제 종료하면 저장 전 작업은 다시 실행될 수 있습니다."
            ).classes("subtle")
            stop_note = (
                ui.label().props('role="status" aria-live="polite"').classes("subtle")
            )
            overview = ui.label().classes("subtle break-all")
            stages = ui.column().classes("w-full gap-0")
        comparison = WorkflowComparison(queue, models_dir, experiments.labels)

    def reload(selected: str | None = None) -> None:
        options = list_workflows(history_root)
        value = selected or jobs.value
        jobs.set_options(
            options, value=value if value in options else next(iter(options), None)
        )
        draw()

    def set_stop_target(job_id: str | None, attempt: int | None) -> None:
        target_attempt = None if attempt is None else str(attempt)
        if (
            stop.props.get("data-workflow-id") != job_id
            or stop.props.get("data-attempt") != target_attempt
        ):
            with stop.props.suspend_updates():
                stop.props.set_optional("data-workflow-id", job_id)
                stop.props.set_optional("data-attempt", target_attempt)
            stop.update()

    def clear_record(message: str) -> None:
        nonlocal last_record
        state.set_text(message)
        overview.set_text("")
        stages.clear()
        stop_note.set_text("")
        set_stop_target(None, None)
        stop.disable()
        resume.disable()
        last_record = None

    def show_record(record: dict, status_label: str, spec: ExperimentSpec) -> None:
        request = spec.request
        attempt = record["attempt"]
        prefect_runs = record["prefect_runs"]
        steps = record["steps"]
        if (
            type(attempt) is not int
            or attempt < 0
            or not isinstance(prefect_runs, list)
            or not isinstance(steps, dict)
        ):
            raise ValueError("실행 기록 형식을 확인하세요.")
        state.set_text(f"{status_label} · 실행 {attempt}회")
        details = (
            f"{ALGORITHM_LABELS[request.algorithm]} · 최대 {request.max_minutes}분 · "
            + (
                f"정답 정책 {daejeon_policy.TITLES[request.target_policy]} · "
                if daejeon
                else ""
            )
            + f"{profile_label(request.profile, labels, region=request.region)} · 학습 {', '.join(request.training)} · "
            f"검증 {request.start} ~ {request.end}"
        )
        if request.unified_revision and not daejeon:
            details += " · 정답 " + ("T02" if request.include_estimated_zeros else "T01")
        if request.include_estimated_zeros:
            details += f" · 추정 0건 학습 가중치 {request.seoul_weight:.1f}"
        if request.training_features is not None:
            details += f" · 학습 피처 {experiments.labels(request.training_features)}"
        if spec.group_id != spec.experiment_id or request.training_features is not None:
            details += f" · 그룹 {spec.group_id}"
        if request.tuning_trials is not None:
            details += f" · Optuna {request.tuning_trials} Trial"
            if pruning := (request.tuning_options or {}).get("pruning"):
                details += f" · Pruning 최소 비교 {pruning['min_references']}개"
                if request.max_minutes == 30:
                    details += " (보고 전용)"
        if prefect_runs:
            details += f" · Prefect {prefect_runs[-1]}"
        if spec.title:
            details = f"{spec.title} · {details}"
        if spec.description:
            details += f" · {spec.description}"
        overview.set_text(details)
        stages.clear()
        with stages:
            if record.get("resource_summary"):
                ui.label("학습 직전 예상 메모리").classes("font-semibold")
                ui.label(record["resource_summary"]).classes("text-sm whitespace-pre-line")
            for key, step in steps.items():
                with ui.column().classes("w-full gap-0 border-b border-slate-200 py-2"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label(stage_title(key)).classes("font-semibold")
                        label = STATES[step["status"]]
                        if step.get("seconds") is not None:
                            label += f" · {step['seconds']:.2f}초"
                        if step.get("task_attempt", 1) > 1:
                            label += f" · 시도 {step['task_attempt']}"
                        ui.label(label).classes("subtle")
                    if message := step.get("message"):
                        if step["status"] == "failed":
                            message = redact_user_home(message)
                        ui.label(message).classes("text-sm break-all")
            if error := record.get("error"):
                ui.label(redact_user_home(error)).classes(
                    "text-negative text-sm break-all pt-2"
                )

    def draw() -> WorkflowRecord | None:
        nonlocal last_record, stop_result, stopped_target
        occupied = training_job.occupied
        experiments.update()
        queue.update()
        update_controls()
        if jobs.value is None:
            clear_record("저장된 실행이 없습니다.")
            return None
        if stopped_target and stopped_target[0] != jobs.value:
            stopped_target = None
        if stop_result and stop_result[0] != jobs.value:
            stop_result = None
        try:
            job = WorkflowRecord(history_root, jobs.value)
            activity = job.read_activity()
            if activity is None:
                if not last_record or last_record.get("id") != job.id:
                    clear_record("실행 상태 확인 중")
                return None
            record, active = activity
            status = record["status"]
            if not active and status in {"running", "stopping"}:
                status = record["status"] = "interrupted"
                for step in record["steps"].values():
                    if step["status"] == "running":
                        step["status"] = status
            status_label = STATES[status]
            spec = job.experiment(record)
            if spec.request.region != region:
                raise ValueError("선택한 지역과 실행 기록이 다릅니다.")
            # 워커가 회차를 올리기 전에는 새로고침으로 이전 정지 상태를 복원하지 않는다.
            if (
                resume_from
                and resume_from[0] == job.id
                and record["attempt"] <= resume_from[1]
            ):
                clear_record("이어 실행 준비 중")
                return None
            if record != last_record:
                show_record(record, status_label, spec)
                last_record = record
        except (OSError, ValueError, KeyError, TypeError):
            clear_record("선택한 실행 기록을 읽을 수 없습니다.")
            if stopped_target:
                stop_note.set_text(
                    f"{stopped_target[1]}회차 정지 완료 · 최신 상태 확인 불가"
                )
            elif stop_result and stop_result[1] >= latest_attempts.get(jobs.value, 0):
                message = {
                    True: "중지 예약 접수",
                    False: "중지 요청이 적용되지 않았습니다.",
                    None: "중지 예약 결과를 확인할 수 없습니다.",
                }[stop_result[2]]
                stop_note.set_text(
                    f"{stop_result[1]}회차 {message} · 최신 상태 확인 불가"
                )
            return None
        latest_attempts[job.id] = max(latest_attempts.get(job.id, 0), record["attempt"])
        stopped_target = (job.id, record["attempt"]) if status == "stopped" else None
        publishing = bool(record.get("publishing"))
        if stop_result and stop_result[0] == job.id:
            job_id, requested_attempt, accepted, observed_attempt = stop_result
            current_attempt = record["attempt"]
            if observed_attempt is None:
                observed_attempt = (
                    current_attempt
                    if accepted is False and current_attempt != requested_attempt
                    else requested_attempt
                )
                stop_result = (job_id, requested_attempt, accepted, observed_attempt)
            if observed_attempt == current_attempt:
                stale = accepted is False and requested_attempt != current_attempt
                stop_note.set_text(
                    stop_feedback(
                        accepted,
                        status,
                        active,
                        stale_attempt=stale,
                        publishing=publishing,
                    )
                )
            else:
                stop_result = None
                stop_note.set_text("")
        else:
            stop_note.set_text("")
        if (
            active
            and status == "running"
            and not publishing
            and (job.id, record["attempt"]) not in pending_stops
        ):
            set_stop_target(job.id, record["attempt"])
            stop.enable()
        else:
            set_stop_target(None, None)
            stop.disable()
        resumable = (
            job
            if not occupied
            and queue.available
            and job.id not in queue.active
            and status in {"pending", "failed", "stopped", "interrupted"}
            else None
        )
        resume.set_enabled(resumable is not None)
        return resumable

    async def submit(work: Callable[[], Awaitable[None]]) -> None:
        task = training_job.start_task(
            "training-workflow", work, context=ui.context.client
        )
        if task is None:
            feedback.set_text(JOB_BUSY_MESSAGE)
            return
        start_button.disable()
        resume.disable()
        try:
            await shield(task)
        finally:
            if not feedback.is_deleted:
                draw()

    async def execute(job: WorkflowRecord, previous_attempt: int | None = None) -> None:
        nonlocal stopped_target, stop_result, resume_from
        execution_tokens[job.id] = object()
        training_job.workflow_id = job.id
        if previous_attempt is not None:
            resume_from = (job.id, previous_attempt)
        stopped_target = stop_result = None
        try:
            reload(job.id)
            feedback.set_text("Prefect 실행을 준비하는 중")
            result = await run.io_bound(execute_workflow_result, job)
        except (OSError, ValueError, RuntimeError) as exc:
            if not feedback.is_deleted:
                feedback.set_text(f"워크플로우 실패 · {redact_user_home(str(exc))}")
            return
        finally:
            resume_from = None
        if feedback.is_deleted:
            return
        if result.stopped_attempt is not None:
            if (
                jobs.value == job.id
                and latest_attempts.get(job.id, 0) <= result.stopped_attempt
            ):
                latest_attempts[job.id] = result.stopped_attempt
                stopped_target = (job.id, result.stopped_attempt)
                stop_note.set_text("정지 완료")
            feedback.set_text("")
        else:
            feedback.set_text(f"워크플로우 완료 · {result.output or ''}")
            if is_current():
                on_completed()
                if comparison.results:
                    await comparison.refresh()

    async def create_and_execute(
        request: WorkflowRequest, run_title: str, run_description: str
    ) -> None:
        try:
            job = create_workflow(
                workflow_dir, request, title=run_title, description=run_description
            )
        except (OSError, ValueError) as exc:
            feedback.set_text(str(exc))
            return
        await execute(job)

    def form() -> tuple[WorkflowRequest, str, str]:
        drive = get_drive()
        if drive is None:
            raise ValueError("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
        period, features = picker.selection()
        request = WorkflowRequest(
            str(drive.resolve()),
            str(output_dir.resolve()),
            str(models_dir.resolve()),
            str(local_tracking_dir().resolve()),
            period.training,
            period.validation[0],
            period.validation[-1],
            features,
            period.prepare,
            region=region,
            station_identity=picker.identity if daejeon else None,
            training_features=experiments.selected(),
            unified_revision=period.unified_revision,
            pinned_datasets=picker.coverage.datasets if picker.coverage else None,
            rounds=None if tune.value else int(rounds.value or 0),
            operator_id=operator.id,
            operator_name=operator.name,
            algorithm=algorithm.value,
            max_minutes=minutes.value,
            tuning_trials=int(trials.value or 0) if tune.value else None,
            tuning_options=controls().to_dict() if tune.value else None,
            selection_metric=metric.value,
            include_estimated_zeros=period.estimated,
            seoul_weight=weight.value if not daejeon and period.estimated else 1.0,
            target_policy=period.policy,
        )
        return request, title.value or "", description.value or ""

    async def start_workflow() -> None:
        if not is_current() or experiments.comparing or experiments.busy:
            return
        if training_job.occupied:
            feedback.set_text(JOB_BUSY_MESSAGE)
            return
        try:
            values = form()
        except (OSError, ValueError) as exc:
            feedback.set_text(str(exc))
            return
        experiments.invalidate()
        await submit(partial(create_and_execute, *values))

    async def enqueue() -> None:
        if job_id := await experiments.register():
            await queue.refresh()
            if not jobs.is_deleted and is_current():
                reload(job_id)
                group_id = next(
                    (r.group_id for r in queue.entries if r.workflow_id == job_id), None
                )
                await comparison.refresh(group_id)

    async def drain() -> None:
        completed = await queue.execute()
        if jobs.is_deleted:
            return
        if completed:
            # 대기열은 지역 공통이다. 목록은 완료 시점에 사용자가 보고 있는 지역을 읽는다.
            on_completed()
        if not jobs.is_deleted and is_current():
            reload()
            await comparison.refresh()

    async def start_queue() -> None:
        if is_current() and queue.start.enabled:
            await submit(drain)

    async def resume_workflow() -> None:
        if training_job.occupied:
            feedback.set_text(JOB_BUSY_MESSAGE)
            return
        if not is_current() or (job := draw()) is None:
            return
        # 다른 브라우저나 CLI에서 등록한 실행도 직접 이어 실행하지 않는다.
        if not await queue.refresh():
            return
        if is_current() and not jobs.is_deleted and draw() == job:
            await submit(partial(execute, job, last_record["attempt"]))

    def read_labels(drive: Path | None) -> tuple[dict[str, str], dict[str, str]]:
        return read_catalog(drive, region).labels(), {} if daejeon else custom_labels(
            drive
        )

    async def refresh_features() -> None:
        nonlocal labels, last_record, feature_request
        feature_request += 1
        request = feature_request
        await queue.poll()
        # 두 목록을 같은 경로에서 읽고, 조회 중 연결이 바뀌면 새 경로로 다시 읽는다.
        while request == feature_request:
            drive = get_drive()
            try:
                aliases, current = await run.io_bound(read_labels, drive)
            except (OSError, ValueError) as exc:
                if drive != get_drive():
                    continue
                if request == feature_request:
                    picker.invalidate()
                    feedback.set_text(f"피처 목록 확인 실패 · {exc}")
                return
            if drive == get_drive():
                break
        if request != feature_request:
            return
        # 탭을 열 때 시작한 이름 조회가 늦게 끝나도 같은 Drive의 새 검사는 유지한다.
        if picker.checked is not None and picker.checked.drive != drive:
            picker.invalidate()
        if (aliases | current) == labels:
            return
        labels = aliases | current
        picker.labels = labels
        if picker.checked is not None:
            picker.invalidate()
        last_record = None
        draw()

    async def request_stop(event: events.GenericEventArguments) -> None:
        nonlocal stop_result
        args = event.args
        if isinstance(args, dict):
            job_id = args.get("job_id")
            raw_attempt = args.get("attempt")
        elif args is None:
            job_id = stop.props.get("data-workflow-id")
            raw_attempt = stop.props.get("data-attempt")
        else:
            return
        if not job_id or job_id != jobs.value:
            return
        if isinstance(raw_attempt, bool):
            return
        if isinstance(raw_attempt, int):
            attempt = raw_attempt
        elif isinstance(raw_attempt, str) and raw_attempt.isdigit():
            attempt = int(raw_attempt)
        else:
            return
        target = (job_id, attempt)
        if target in pending_stops:
            return
        job = WorkflowRecord(history_root, job_id)
        token = execution_tokens.get(job.id)
        pending_stops.add(target)
        stop.disable()
        try:
            accepted = await run.io_bound(job.request_stop, attempt=attempt)
        except (OSError, ValueError, RuntimeError):
            accepted = None
        finally:
            pending_stops.discard(target)
        if token is not execution_tokens.get(job.id):
            return
        if not feedback.is_deleted and jobs.value == job.id:
            latest = latest_attempts.get(job.id, 0)
            if latest > attempt:
                # 현재 회차에 대한 응답을 덮지 않고, 확인된 이전 클릭 거절만 안내한다.
                if (
                    accepted is False
                    and last_record
                    and last_record["status"] == "running"
                    and last_record["attempt"] == latest
                    and stop_result is None
                ):
                    stop_result = (job.id, attempt, False, latest)
                draw()
                return
            stop_result = (job.id, attempt, accepted, None)
            draw()

    stop.on(
        "click",
        request_stop,
        js_handler=(
            "(evt) => {"
            " const ds = evt?.currentTarget?.dataset;"
            " emit({"
            '   job_id: ds?.workflowId ?? element.props["data-workflow-id"] ?? null,'
            '   attempt: ds?.attempt ?? element.props["data-attempt"] ?? null,'
            " });"
            "}"
        ),
    )

    def update_controls() -> None:
        start_button.set_visibility(not experiments.comparing)
        start_button.set_enabled(
            not training_job.occupied
            and picker.ready()
            and not experiments.busy
            and not experiments.comparing
        )

    def picker_changed() -> None:
        experiments.sync_picker()
        update_controls()

    picker.on_change = picker_changed
    experiments.mode.on_value_change(update_controls)
    experiments.add.on_click(enqueue)
    queue.start.on_click(start_queue)
    start_button.on_click(start_workflow)
    resume.on_click(resume_workflow)
    jobs.on_value_change(draw)
    ui.timer(1, draw)
    reload(training_job.workflow_id)
    return refresh_features
