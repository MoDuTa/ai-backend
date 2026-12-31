"""Drive 기반 학습 요청 화면. 로컬 학습 대시보드와 독립적으로 실행한다."""

import argparse
import os
from collections.abc import Callable
from datetime import timedelta, timezone
from functools import partial
from hashlib import sha256

from nicegui import app, run, ui
from pydantic import ValidationError

from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import Training, consecutive
from ai_backend.drive.training_requests import TrainingService, worker_ids
from ai_backend.features.profile_versions import POLICY_LABELS
from ai_backend.features.registry import FEATURE_LABELS
from ai_backend.training.training_settings import ALGORITHM_LABELS, RUN_TITLE_LIMIT
from ai_backend.ui.connection import RECONNECT_SECONDS, logger, watch_connection
from ai_backend.ui.horizon_picker import DEFAULT_UI_MINUTES, horizon_options
from ai_backend.ui.remote_auth import RemoteAuth
from ai_backend.ui.tab_state import TabState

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
body {background:#eff4f5;color:#142837;font-family:'Malgun Gothic',sans-serif}
.nicegui-content {padding:0;gap:0}
.remote-bar {width:100%;background:white;border-bottom:1px solid #dfe8eb}
.remote-width {width:min(1120px,100%);margin:auto;padding:18px clamp(16px,3vw,32px)}
.remote-grid {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-items:start;gap:22px}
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
    names = FEATURE_LABELS | POLICY_LABELS | {"base": "기본 피처"}
    return " · ".join(
        f"피처 조합 {key[4:16]}" if key.startswith("set_")
        else names.get(key, key)
        for key in keys
    )


def history_rows(records):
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
                    else "연결 확인"
                )
                ui.label(heading).classes("font-bold")
                ui.badge(f"{state} · {status.progress}%").style(f"background:{color}")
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
                    ui.label(
                        f"{profile_label(training.profile)} · {training.max_minutes}분"
                    )
                    ui.label("학습 · " + ", ".join(training.training_months))
                    ui.label("검증 · " + ", ".join(training.validation_months))
                if status.run_id:
                    ui.label(status.run_id)


def dashboard(
    service: TrainingService,
    current_operator: Callable[[], str],
    *,
    state: TabState | None = None,
    allow_submission: bool = True,
):
    # 세션 만료나 다른 탭의 로그아웃 이후에는 열린 화면에서도 요청할 수 없다.
    email = current_operator()

    async def authorized_io(function, *args):
        if current_operator() != email:
            raise DriveError("계정이 변경되었습니다. 새로 로그인하세요.")
        return await run.io_bound(function, *args)

    watch_connection()
    ui.colors(primary="#087765")
    ui.add_head_html(STYLE)
    catalog = {}
    busy = False
    pending = None
    unconfirmed = state.string("unconfirmed") if state else ""
    restore_draft = (
        (state.string("profile"), state.months("train"), state.months("validate"))
        if state and not unconfirmed
        else None
    )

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
        elif unconfirmed:
            hint.set_text(f"등록 여부 확인 중 · {unconfirmed} · 이력을 새로고침하세요.")
        elif pending:
            hint.set_text(f"등록 여부를 확인할 요청 · {pending.job_id}")
        elif not worker.value:
            hint.set_text(
                "저장한 실행 PC를 사용할 수 없습니다. 실행 PC를 다시 선택하세요."
            )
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
        submit.set_text("같은 요청 다시 확인" if pending else "학습 요청 등록")
        submit.set_enabled(
            allow_submission
            and not busy
            and not unconfirmed
            and (pending is not None or can_send)
        )
        discard.set_visibility(bool(unconfirmed))
        discard.set_enabled(not busy)
        for control in controls:
            control.set_enabled(not busy and not unconfirmed and pending is None)
        reload_data.set_enabled(not busy and pending is None)
        reload_jobs.set_enabled(not busy and bool(worker.value))

    def select_profile():
        options = list(catalog.get(profile.value, ()))
        train.set_options(options, value=[])
        validate.set_options(options, value=[])
        update_form()

    def discard_check():
        nonlocal unconfirmed
        if busy or not unconfirmed:
            return
        feedback.set_text(f"확인 종료 · {unconfirmed} · 기존 요청은 취소되지 않습니다.")
        unconfirmed = ""
        update_form()

    async def refresh_jobs():
        nonlocal unconfirmed
        selected = worker.value
        if not selected:
            return
        jobs.clear()
        with jobs:
            ui.spinner()
        try:
            records = await authorized_io(service.history, selected)
            if selected == worker.value:
                jobs.clear()
                with jobs:
                    history_rows(records)
                if unconfirmed and any(
                    req.job_id == unconfirmed
                    and req.worker_id == selected
                    and req.operator_id == email
                    and req.kind == "train"
                    for req, _ in records
                ):
                    feedback.set_text(f"기존 요청 등록 확인 · {unconfirmed}")
                    unconfirmed = ""
        except (DriveError, ValidationError) as exc:
            if selected == worker.value:
                jobs.clear()
                with jobs:
                    ui.label(
                        str(exc)
                        if isinstance(exc, DriveError)
                        else "저장된 요청 형식을 확인하세요."
                    ).classes("text-negative")

    async def refresh(*, datasets=False):
        nonlocal busy, catalog, restore_draft
        if busy:
            return
        busy = True
        update_form()
        try:
            if datasets:
                # 연속 실패 시 비워진 폼으로 마지막 유효한 선택을 덮어쓰지 않는다.
                if restore_draft is None:
                    restore_draft = (
                        profile.value,
                        list(train.value or []),
                        list(validate.value or []),
                    )
                connection.set_text("공유 학습셋 확인 중")
                try:
                    catalog = await authorized_io(
                        service.datasets,
                        *([minutes.value] if minutes.value != 60 else []),
                    )
                    connection.set_text(
                        f"Google Drive · 피처 조합 {len(catalog)}개"
                        if catalog
                        else "선택할 공유 학습셋이 없습니다."
                    )
                except DriveError as exc:
                    logger.warning("원격 Drive 학습셋 조회 실패")
                    catalog = {}
                    profile.set_options({}, value=None)
                    select_profile()
                    connection.set_text(str(exc))
                    await refresh_jobs()
                    return
                options = {key: profile_label(key) for key in catalog}
                previous, training, validation = restore_draft
                restore_draft = None
                selected = (
                    previous if previous in options else next(iter(options), None)
                )
                profile.set_options(options, value=selected)
                select_profile()
                if selected and selected == previous:
                    for field, months in ((train, training), (validate, validation)):
                        field.set_value(sorted(set(months).intersection(field.options)))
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
                training = Training(
                    profile=profile.value,
                    max_minutes=minutes.value,
                    algorithm=algorithm.value,
                    training_months=tuple(sorted(train.value)),
                    validation_months=tuple(sorted(validate.value)),
                    title=title.value,
                )
                pending = await authorized_io(
                    service.prepare, worker.value, email, training
                )
            if state and not await state.save_confirmed(
                {"worker": pending.worker_id, "unconfirmed": pending.job_id}
            ):
                feedback.set_text(
                    "요청 ID 저장을 확인하지 못해 게시하지 않았습니다. 다시 확인하세요."
                )
                return
            await authorized_io(service.publish, pending)
            feedback.set_text(f"등록 완료 · {pending.job_id}")
            pending = None
            train.set_value([])
            validate.set_value([])
            title.set_value("")
            await refresh_jobs()
        except ValidationError:
            feedback.set_text("제목과 학습·검증 월을 확인하세요.")
        except DriveError as exc:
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
    with ui.element("main").classes("remote-width remote-grid"):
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
                worker = ui.select(
                    list(service.workers),
                    value=next(iter(service.workers), None),
                    label="실행 PC",
                ).props("outlined dense")
                title = ui.input("실행 제목 (선택)").props(
                    f"outlined dense maxlength={RUN_TITLE_LIMIT}"
                )
            minutes = (
                ui.select(
                    horizon_options(),
                    value=state.horizon_minutes() if state else DEFAULT_UI_MINUTES,
                    label="최대 예측 시간",
                )
                .props("outlined dense")
                .classes("w-44")
                .mark("remote-horizon")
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
            algorithm = ui.select(
                ALGORITHM_LABELS, value="lightgbm", label="알고리즘 · 기본 설정"
            ).props("outlined dense")
            hint = ui.label().classes("remote-small")
            submit = ui.button("학습 요청 등록", icon="send", on_click=send).classes(
                "w-full"
            )
            discard = ui.button(
                "이력 확인 종료 후 빈 양식 열기", on_click=discard_check
            ).props("flat")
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
            jobs = ui.column().classes("w-full gap-0")
            if not service.workers:
                ui.label("등록된 실행 PC가 없습니다.").classes("remote-small")
    controls = [worker, title, minutes, profile, train, validate, algorithm]
    if not allow_submission:
        feedback.set_text(
            "탭의 이전 요청을 확인하지 못했습니다. 이력을 확인하고 페이지를 새로고침하세요."
        )
    if state:
        if "worker" in state.values:
            saved_worker = state.string("worker")
            worker.set_value(saved_worker if saved_worker in service.workers else None)
        if state.string("algorithm") in ALGORITHM_LABELS:
            algorithm.set_value(state.string("algorithm"))
        title.set_value(state.string("title")[:RUN_TITLE_LIMIT])

        def snapshot():
            if busy or pending or unconfirmed:
                return None
            # 조회 실패로 비워진 선택 대신 재조회용 초안과 현재 편집값을 함께 저장한다.
            selected, training, validation = restore_draft or (
                profile.value,
                train.value,
                validate.value,
            )
            return {
                "worker": worker.value,
                "max_minutes": minutes.value,
                "algorithm": algorithm.value,
                "title": title.value,
                "profile": selected,
                "train": training,
                "validate": validation,
            }

        state.track(snapshot)

    def change_horizon():
        nonlocal restore_draft
        # 피처 이름과 월이 같아도 예측 시간이 다르면 별도 학습셋이다.
        restore_draft = (profile.value, [], [])
        train.set_value([])
        validate.set_value([])
        return refresh(datasets=True)

    worker.on_value_change(refresh)
    minutes.on_value_change(change_horizon)
    profile.on_value_change(select_profile)
    for field in (train, validate):
        field.on_value_change(update_form)
    update_form()
    ui.timer(0.01, lambda: refresh(datasets=True), once=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=os.getenv("PORT", "8081"))
    args = parser.parse_args()
    try:
        auth = RemoteAuth.load(args.port)
        workers = worker_ids(os.getenv("MODUTA_WORKER_IDS", ""))
    except DriveError as exc:
        parser.error(str(exc))
    auth.install(app)
    service = TrainingService(workers)

    @ui.page("/", reconnect_timeout=RECONNECT_SECONDS)
    async def page():
        operator = partial(auth.operator, ui.context.client.request)
        email = operator()
        state = await TabState.read("remote." + sha256(email.encode()).hexdigest())
        if not ui.context.client.is_deleted and operator() == email:
            dashboard(
                service, operator, state=state, allow_submission=state is not None
            )

    ui.run(
        host="0.0.0.0" if auth.secure else "127.0.0.1",
        access_log=False,
        port=args.port,
        title="모두타 학습 요청",
        show=False,
        reload=False,
    )


if __name__ == "__main__":
    main()
