"""Drive 기반 학습 요청 화면. 로컬 학습 대시보드와 독립적으로 실행한다."""

import argparse
import json
import os
from collections.abc import Callable
from datetime import timedelta, timezone
from functools import partial

from nicegui import app, run, ui
from pydantic import ValidationError

from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import (
    TASK_LABELS,
    Preview,
    Training,
    TrialReference,
    Tune,
    consecutive,
)
from ai_backend.drive.training_requests import TrainingService, worker_ids
from ai_backend.features.registry import FEATURE_LABELS
from ai_backend.training.training_settings import ALGORITHM_LABELS, RUN_TITLE_LIMIT
from ai_backend.ui.platform_tabs import platform_tabs
from ai_backend.ui.remote_auth import RemoteAuth, recovery_emails
from ai_backend.ui.remote_data import data_panel, generation
from ai_backend.ui.remote_jobs import Actions
from ai_backend.ui.training_settings_form import training_settings_form
from ai_backend.ui.training_settings_state import TrainingSettingsState

KST = timezone(timedelta(hours=9))
STATES = {
    "queued": ("대기", "#64748b"),
    "running": ("진행 중", "#1268bd"),
    "failed": ("실패", "#b42318"),
    "succeeded": ("완료", "#087765"),
    "cancelled": ("취소", "#64748b"),
}
STYLE = """
<style>
:root {--line:#dfe8eb;--mint:#e8f7f3}
.remote-card .model-settings h2 {font-size:18px;font-weight:bold;line-height:1.4}
body {background:#eff4f5;color:#142837;font-family:'Malgun Gothic',sans-serif}
.nicegui-content {padding:0;gap:0}
.remote-bar {width:100%;background:white;border-bottom:1px solid #dfe8eb}
.remote-width {width:min(1360px,100%);margin:auto;padding:18px clamp(16px,3vw,32px)}
.remote-grid {width:100%;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-items:start;gap:22px}
.remote-card {background:white;border:1px solid #dfe8eb;border-radius:16px;padding:22px;min-width:0;
              display:flex;flex-direction:column;gap:16px;overflow-wrap:anywhere}
.remote-card .q-field {width:100%;min-width:0}
.remote-pair {display:grid;grid-template-columns:1fr 1fr;gap:12px}
.remote-small {color:#566b78;font-size:13px}
.remote-job {display:flex;flex-direction:column;gap:8px;padding:16px 0;border-top:1px solid #dfe8eb}
@media(max-width:800px){.remote-grid{grid-template-columns:1fr}}
@media(max-width:490px){.remote-pair{grid-template-columns:1fr}}
</style>
"""


def profile_label(name):
    keys = name.removeprefix("features-").split("-")
    return " · ".join(
        FEATURE_LABELS.get(key, "기본 피처" if key == "base" else key) for key in keys
    )


def training_request(settings: TrainingSettingsState, **fields) -> Training:
    """달이나 설정을 바꿔도 튜닝 검증 월은 독립 테스트에서 계속 제외한다."""
    values = settings.resolved() if settings.mode == "custom" else None
    months = ()
    reference = None
    if settings.recommendation:
        source, result = settings.recommendation
        months = source["validation_months"]
        # 이전 이력에는 UUID가 없어 공유본을 특정할 수 없다.
        if (
            "study_uuid" in result
            and settings.algorithm == source["algorithm"]
            and values == result["settings"]
            and all(
                fields[key] == source[key]
                for key in ("metric", "profile", "training_months", "validation_months")
            )
        ):
            reference = TrialReference(
                study_id=result.get("study_id"),
                study_uuid=result["study_uuid"],
                share_digest=result.get("share_digest"),
                trial_number=result["ranking"][0].get("trial"),
            )
    return Training(
        algorithm=settings.algorithm,
        settings=values,
        tuning_months=months,
        tuning_reference=reference,
        **fields,
    )


def history_rows(records, apply_trial, email, cancel):
    if not records:
        ui.label("이 PC에 등록된 요청이 없습니다.").classes("remote-small")
    for request, status in records:
        training = request.training
        state, color = STATES[status.state]
        with ui.element("article").classes("remote-job w-full"):
            with ui.row().classes("items-center justify-between w-full"):
                heading = (
                    (training.title or ALGORITHM_LABELS[training.algorithm])
                    if training
                    else TASK_LABELS[request.operation.action]
                    if request.operation
                    else "연결 확인"
                )
                ui.label(heading).classes("font-bold")
                ui.badge(f"{state} · {status.progress}%").style(f"background:{color}")
            if status.state == "queued" and request.operator_id == email:
                ui.button(
                    "대기 요청 취소",
                    icon="cancel",
                    on_click=partial(cancel, request.worker_id, request.job_id),
                ).props("flat dense color=negative")
            if training:
                ui.label(
                    f"{ALGORITHM_LABELS[training.algorithm]} · 학습 {len(training.training_months)}개월 · 검증 {len(training.validation_months)}개월"
                )
            ui.linear_progress(value=status.progress / 100, show_value=False).props(
                "rounded"
            )
            if status.message:
                ui.label(status.message)
            stamp = status.updated_at.astimezone(KST)
            ui.label(f"{request.operator_id} · {stamp:%Y-%m-%d %H:%M} KST").classes(
                "remote-small"
            )
            with ui.expansion("요청 상세").classes("w-full"):
                ui.label(request.job_id).classes("text-xs")
                if training:
                    ui.label(profile_label(training.profile))
                    ui.label(f"평가 기준 · {training.metric.upper()}")
                    if ref := training.tuning_reference:
                        ui.label(
                            f"원본 Study {ref.study_id} · Trial #{ref.trial_number}"
                        )
                    elif training.tuning_months:
                        ui.label("추천 설정 활용 · 원본 Trial 연결 없음")
                    if training.description:
                        ui.label(training.description)
                    if training.settings:
                        ui.code(str(training.settings))
                    ui.label("학습 · " + ", ".join(training.training_months))
                    ui.label("검증 · " + ", ".join(training.validation_months))
                if request.operation:
                    ui.code(
                        request.operation.model_dump_json(indent=2), language="json"
                    ).classes("w-full")
                if status.result and isinstance(request.operation, Tune):
                    spec = request.operation.training
                    ranking = status.result.get("ranking", [])
                    if ranking:
                        ui.label(
                            f"{spec.algorithm} · {spec.metric.upper()} · 상위 {len(ranking)}개"
                        )
                        ui.table(rows=ranking, row_key="trial", pagination=5).classes(
                            "w-full"
                        )
                        ui.button(
                            "추천 설정 불러오기",
                            on_click=partial(apply_trial, spec, status.result),
                        )
                if status.result:
                    ui.code(
                        json.dumps(status.result, ensure_ascii=False, indent=2),
                        language="json",
                    ).classes("w-full")
                if status.run_id:
                    ui.label(status.run_id)


async def collection_call(io, email, operators, function, *args):
    from ai_backend.collection.public_status import read_public_day
    from ai_backend.ui import recovery_client

    if function is not read_public_day and email not in operators:
        raise ValueError("수집 복구는 지정된 운영자만 실행할 수 있습니다.")
    if function is recovery_client.dispatch:
        start, end = args
        args = (start, end, email, operators)
    elif function is recovery_client.status:
        args = (*args, recovery_client.REMOTE_QUEUE)
    try:
        return await io(function, *args)
    except DriveError as exc:
        raise ValueError(str(exc)) from exc


def dashboard(
    service: TrainingService,
    current_operator: Callable[[], str],
    *,
    operators=frozenset(),
):
    # 세션 만료나 다른 탭의 로그아웃 이후에는 열린 화면에서도 요청할 수 없다.
    email = current_operator()

    async def authorized_io(function, *args):
        if current_operator() != email:
            raise DriveError("계정이 변경되었습니다. 새로 로그인하세요.")
        return await run.io_bound(function, *args)

    ui.colors(primary="#087765")
    ui.add_head_html(STYLE)
    catalog = {}
    busy = False
    pending = None

    def update_form():
        months = catalog.get(profile.value, ())
        can_send = bool(
            worker.value
            and train.value
            and validate.value
            and max(train.value) < min(validate.value)
            and consecutive(sorted(validate.value))
        )
        if not service.workers:
            hint.set_text("실행 PC를 선택하려면 서버의 MODUTA_WORKER_IDS를 설정하세요.")
        elif pending:
            hint.set_text(f"등록 여부를 확인할 요청 · {pending.job_id}")
        elif train.value and validate.value and max(train.value) >= min(validate.value):
            hint.set_text("검증 월은 마지막 학습 월보다 뒤여야 합니다.")
        elif validate.value and not consecutive(sorted(validate.value)):
            hint.set_text("검증 월은 중간에 빠진 달 없이 선택하세요.")
        elif months:
            hint.set_text(
                f"서울 · 사용 가능 {len(months)}개월 · 학습 {len(train.value)}개월 · 검증 {len(validate.value)}개월"
            )
        else:
            hint.set_text("공유 Drive에 있는 학습셋을 선택하세요.")
        submit.set_text(
            "같은 요청 다시 확인"
            if pending
            else "튜닝 요청 등록"
            if settings.mode == "optuna"
            else "학습 요청 등록"
        )
        submit.set_enabled(not busy and (pending is not None or can_send))
        for control in controls:
            control.set_enabled(not busy and pending is None)
        settings_box.props(
            "inert" if busy or pending else "",
            remove="" if busy or pending else "inert",
        )
        reload_data.set_enabled(not busy and pending is None)
        reload_jobs.set_enabled(not busy and bool(worker.value))

    def select_profile():
        options = list(catalog.get(profile.value, ()))
        train.set_options(options, value=[])
        validate.set_options(options, value=[])
        update_form()

    def apply_trial(spec, result):
        if busy or pending:
            return
        try:
            settings.load_trial(
                spec.algorithm, result["settings"], source=(spec.model_dump(), result)
            )
            metric.set_value(spec.metric)
            if spec.profile in catalog:
                profile.set_value(spec.profile)
                select_profile()
                choices = catalog[spec.profile]
                train.set_value([m for m in spec.training_months if m in choices])
                validate.set_value([m for m in spec.validation_months if m in choices])
            redraw()
            feedback.set_text(
                "추천 설정 적용 · 독립 테스트 제외 월 "
                + ", ".join(spec.validation_months)
            )
        except ValueError as exc:
            feedback.set_text(str(exc))

    records = []
    snapshot = 0
    checking = False

    async def cancel(selected, job):
        try:
            await authorized_io(service.cancel, selected, email, job)
        except DriveError as exc:
            feedback.set_text(str(exc))
        await refresh_jobs()

    def render():
        jobs.clear()
        filtered = [
            pair for pair in records if (not mine.value or pair[0].operator_id == email)
        ]
        with jobs:
            history_rows(filtered, apply_trial, email, cancel)

    async def refresh_jobs(*, active_only=False):
        nonlocal records, snapshot, checking
        selected = worker.value
        if not selected:
            return
        if active_only:
            if checking or busy or tabs.value != "training":
                return
            ids = [
                r.job_id
                for r, s in records
                if r.worker_id == selected and s.state in ("queued", "running")
            ][:5]
            if not ids:
                return
        else:
            records = []
            jobs.clear()
            with jobs:
                ui.spinner()
        snapshot += 1
        current = snapshot
        checking = True
        try:
            if active_only:
                updates = await authorized_io(service.progress, selected, ids)
                changed = {r.job_id: (r, s) for r, s in updates}
                result = [changed.get(r.job_id, (r, s)) for r, s in records]
            else:
                result = await authorized_io(service.history, selected)
            if current == snapshot and selected == worker.value:
                # 변경 없는 자동 갱신도 성공이므로 직전 이력 오류만 지운다.
                history_error.set_text("")
                if not active_only or result != records:
                    records = result
                    render()
        except (DriveError, ValidationError) as exc:
            if current == snapshot and selected == worker.value:
                if not active_only:
                    jobs.clear()
                history_error.set_text(
                    str(exc)
                    if isinstance(exc, DriveError)
                    else "저장된 요청 형식을 확인하세요."
                )
        finally:
            if current == snapshot:
                checking = False

    async def refresh(*, datasets=False):
        nonlocal busy, catalog
        if busy:
            return
        busy = True
        update_form()
        try:
            if datasets:
                connection.set_text("공유 학습셋 확인 중")
                try:
                    catalog = await authorized_io(service.datasets)
                    connection.set_text(
                        f"Google Drive · 피처 조합 {len(catalog)}개"
                        if catalog
                        else "선택할 공유 학습셋이 없습니다."
                    )
                except DriveError as exc:
                    catalog = {}
                    connection.set_text(str(exc))
                options = {key: profile_label(key) for key in catalog}
                selected = (
                    profile.value
                    if profile.value in options
                    else next(iter(options), None)
                )
                profile.set_options(options, value=selected)
                select_profile()
            await refresh_jobs()
        finally:
            busy = False
            update_form()

    async def send():
        nonlocal busy, pending
        if busy or not submit.enabled:
            return
        busy = True
        update_form()
        submit.props("loading")
        try:
            if pending is None:
                training = training_request(
                    settings,
                    profile=profile.value,
                    description=description.value,
                    metric=metric.value,
                    training_months=tuple(sorted(train.value)),
                    validation_months=tuple(sorted(validate.value)),
                    title=title.value,
                )
                if settings.mode == "optuna":
                    task = Tune(
                        training=training,
                        trials=settings.trial_count,
                        space=settings.tuning_space().to_dict(),
                    )
                    pending = await authorized_io(
                        service.prepare_task, worker.value, email, task
                    )
                else:
                    pending = await authorized_io(
                        service.prepare, worker.value, email, training
                    )
            await authorized_io(service.publish, pending)
            feedback.set_text(f"등록 완료 · {pending.job_id}")
            pending = None
            train.set_value([])
            validate.set_value([])
            title.set_value("")
            description.set_value("")
            await refresh_jobs()
        except ValidationError:
            feedback.set_text("제목과 설명, 학습·검증 월, 설정을 확인하세요.")
        except (ValueError, DriveError) as exc:
            feedback.set_text(str(exc))
        finally:
            submit.props(remove="loading")
            busy = False
            update_form()

    with (
        ui.element("header").classes("remote-bar"),
        ui.row().classes("remote-width items-center justify-between"),
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("directions_bike", size="30px", color="primary")
            ui.label("모두타 학습 관리").classes("text-xl font-bold")
        with ui.row().classes("items-center gap-3"):
            ui.label(email).classes("remote-small")
            ui.html(
                '<form method="post" action="/logout"><button type="submit" '
                'style="cursor:pointer;color:#087765;font-weight:600">로그아웃</button></form>',
                sanitize=False,
            )
    with ui.element("nav").classes("remote-width flex items-center gap-3"):
        worker = ui.select(
            list(service.workers),
            value=next(iter(service.workers), None),
            label="실행 PC",
        ).props("outlined dense")
        with ui.tabs().props("align=left no-caps").classes("flex-1 min-w-0") as tabs:
            menu = platform_tabs()
    panels = {}
    with (
        ui.tab_panels(tabs, value=menu[1])
        .classes("w-full bg-transparent")
        .props("keep-alive")
    ):
        for item in menu:
            with ui.tab_panel(item).classes("p-0"):
                panels[item.props["name"]] = ui.column().classes("remote-width")
    with panels["training"], ui.element("main").classes("remote-width remote-grid"):
        with ui.element("section").classes("remote-card"):
            with ui.row().classes("items-center justify-between"):
                ui.label("새 학습 요청").classes("text-lg font-bold")
                reload_data = ui.button(
                    "학습셋 새로고침",
                    icon="refresh",
                    on_click=lambda: refresh(datasets=True),
                ).props("flat dense")
            connection = ui.label("공유 학습셋 확인 중").classes("remote-small")
            with ui.element("div").classes("remote-pair"):
                title = ui.input("실행 제목 (선택)").props(
                    f"outlined dense maxlength={RUN_TITLE_LIMIT}"
                )
            profile = ui.select({}, label="피처 조합").props("outlined dense")
            train = (
                ui.select([], label="학습 월", multiple=True)
                .mark("request-train")
                .props("outlined dense use-chips clearable")
            )
            validate = (
                ui.select([], label="검증 월", multiple=True)
                .mark("request-validate")
                .props("outlined dense use-chips clearable")
            )
            description = ui.textarea("실행 설명").props("outlined dense maxlength=500")
            metric = ui.select(
                {key: key.upper() for key in ("mae", "rmse", "mse")},
                value="mae",
                label="평가 기준",
            ).props("outlined dense")
            settings = TrainingSettingsState()
            with ui.column().classes("w-full items-stretch") as settings_box:
                redraw = training_settings_form(settings, update_form)
            hint = ui.label().classes("remote-small")
            submit = ui.button("학습 요청 등록", icon="send", on_click=send).classes(
                "w-full"
            )
            feedback = ui.label().classes("text-sm font-medium")
            ui.label(
                "요청은 Drive에 저장됩니다. 선택한 PC에서 Worker가 실행되어야 학습이 시작됩니다."
            ).classes("remote-small")
        with ui.element("section").classes("remote-card"):
            with ui.row().classes("items-center justify-between"):
                ui.label("선택한 PC의 작업 이력").classes("text-lg font-bold")
                reload_jobs = ui.button(
                    "이력 새로고침", icon="refresh", on_click=refresh
                ).props("flat dense")
            mine = ui.checkbox("내 작업만 보기", on_change=lambda: render())
            ui.label("진행 중인 최근 5건은 학습 탭에서 30초마다 갱신합니다.").classes(
                "remote-small"
            )
            history_error = ui.label().classes("text-negative text-sm")
            jobs = ui.column().classes("w-full gap-0")
            if not service.workers:
                ui.label("등록된 실행 PC가 없습니다.").classes("remote-small")
    actions = Actions(service, authorized_io, worker, email, refresh_jobs)
    from .collection_workspace import collection_workspace
    from .remote_simulation import RemoteSimulation
    from .remote_validation import validation_panel
    from .remote_workflow import workflow_panel
    from .simulation_workspace import simulation_workspace

    with panels["collection"]:
        refresh_collection = collection_workspace(
            io=partial(collection_call, authorized_io, email, operators),
            can_recover=email in operators,
        )
    with panels["simulation"]:
        ui.label(
            "서울 · 정책 비교 최대 31일 · 실행 PC에서 계산 후 재생 자료를 Drive에 공유합니다."
        ).classes("remote-small")
        enter, pause, reset = simulation_workspace(
            lambda: worker.value, remote=RemoteSimulation(actions)
        )

    async def tab_changed(e):
        if e.value == "simulation":
            enter()
        else:
            pause()
        if e.value == "collection":
            await refresh_collection()

    tabs.on_value_change(tab_changed)
    worker.on_value_change(reset)
    with panels["workflow"]:
        workflow_panel(actions)
    with panels["validation"]:
        validation_panel(actions)
    with panels["catalog"]:
        region, _labels, files, file_actions, _build_actions = data_panel(authorized_io)
        with file_actions:
            actions.button(
                "첫 파일 한 행 미리보기",
                lambda: Preview(region=region.value, file=(files.value or [""])[0]),
            )
    generation(actions, region, _labels, files, file_actions, _build_actions)
    with panels["catalog"]:
        from .remote_data import monthly_panel

        monthly_panel(actions)
    controls = [worker, title, profile, train, validate, metric, description]
    worker.on_value_change(refresh)
    profile.on_value_change(select_profile)
    for field in (train, validate):
        field.on_value_change(update_form)
    update_form()
    ui.timer(0.01, lambda: refresh(datasets=True), once=True)
    ui.timer(30, lambda: refresh_jobs(active_only=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=os.getenv("PORT", "8081"))
    args = parser.parse_args()
    try:
        auth = RemoteAuth.load(args.port)
        operators = recovery_emails(
            os.getenv("MODUTA_RECOVERY_ALLOWED_EMAILS", ""), auth.emails
        )
        workers = worker_ids(os.getenv("MODUTA_WORKER_IDS", ""))
    except DriveError as exc:
        parser.error(str(exc))
    auth.install(app)
    service = TrainingService(workers)

    def page():
        dashboard(
            service,
            partial(auth.operator, ui.context.client.request),
            operators=operators,
        )

    ui.run(
        page,
        host="0.0.0.0" if auth.secure else "127.0.0.1",
        access_log=False,
        port=args.port,
        title="모두타 학습 관리",
        show=False,
        reload=False,
    )


if __name__ == "__main__":
    main()
