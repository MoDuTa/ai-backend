"""하루 검증 설정과 로컬 기록 목록. 재생은 해당 지역 지도의 시간 조작을 공유한다."""

from datetime import date
from queue import Empty, SimpleQueue
from threading import Lock

from nicegui import run, ui

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.engine.mileage import DEFAULT_MONTHLY_BUDGET
from ai_backend.rebalancing.evaluation.recording import read_diagnostics, saved_options
from ai_backend.rebalancing.evaluation.scenarios import regional_presets
from ai_backend.rebalancing.evaluation.validation import Settings, validate_day
from ai_backend.rebalancing.fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    ROUTING_PRESETS,
    SPLIT_MODES,
    DispatchCadence,
    DispatchSettings,
)
from ai_backend.rebalancing.regions import get_region

from . import rl_runs, rl_training
from .experiment_settings import (
    RESPONSE_INTERCEPT,
    ExperimentPanel,
    describe,
    purpose_field,
    response_field,
)
from .independent_workspace import independent_workspace
from .policy_diagnostics import show_diagnostics
from .rl_dispatch import saved_dispatch_label
from .routing_workspace import routing_workspace

SLOTS = Lock()
LABELS = {
    "A": "A · 미지급 / 트럭 없음",
    "B": "B · 미지급 / 규칙 배차",
    "C": "C · 과거 평균 / 규칙 지급",
    "D": "D · 모델 C / 규칙 지급",
    "E": "E · 마일리지 정책 E",
    "F": "F · 공동 정책 F",
    "G": "G · 정책 E / 5분 배차",
}


def _default_validation_day(region):
    """실행 가이드의 예시 월에서 첫 등록 검증일을 고른다."""
    days = load_registered_split(region).dates(DateRole.VALIDATION)
    if not days:
        return ""
    month = {SEOUL: 7, DAEJEON: 5}.get(region)
    return next((day for day in days if day.month == month), days[0]).isoformat()


def _models(models_dir, drive, region):
    return rl_runs.prediction_models(models_dir, drive, region)


def _validate(*args, baseline_dispatch=None):
    if not SLOTS.acquire(blocking=False):
        raise ValueError("이미 다른 시나리오를 검증 중입니다.")
    try:
        return validate_day(*args, baseline_dispatch=baseline_dispatch)
    finally:
        SLOTS.release()


def scenario_workspace(get_drive, models_dir, open_saved, *, region):
    area = get_region(region)
    presets = regional_presets(area)
    revision = 0
    models = {}
    policies = {}
    busy = False
    messages = SimpleQueue()

    def baseline_choice():
        if interval.value and presets[preset.value][1] in ("none", "rule"):
            return DispatchSettings(
                algorithm.value, cadence.value, split_mode=split_mode.value
            )
        return None

    def update_label():
        choice = baseline_choice()
        baseline_panel.set_visibility(choice is not None)
        try:
            settings = read_settings()
            label = settings.label
            if choice and choice != DEFAULT_DISPATCH:
                label = f"사용자 설정 ({settings.preset} 기반)"
            description.set_text(
                f"{label} · {area.label} 전역 · 모의 센터 {area.centers}곳 · 144회"
            )
        except (ValueError, TypeError) as exc:
            description.set_text(str(exc))
        model.set_visibility(predictor.value == "model-c")

    def read_settings():
        return Settings(
            preset.value,
            date.fromisoformat(day.value or ""),
            predictor.value,
            interval.value,
            int(seed.value),
            RESPONSE_INTERCEPT[response.value],
            int(budget.value),
            region=region,
            experiment=panel.read(),
            purpose=purpose.value,
        )

    def apply_preset():
        source, kind, minutes = presets[preset.value]
        predictor.set_value(source)
        interval.set_value(minutes)
        interval.set_enabled(not area.mileage_only and kind != "F")
        # 시나리오만 바꿔 비교할 때 시민 반응과 예산을 유지한다.
        policy.set_visibility(kind in ("E", "F"))
        update_policies()
        update_label()

    def refresh_saved(selected=None):
        entries, errors = saved_options(region)
        key = selected or saved.value
        saved.set_options(
            entries, value=key if key in entries else next(iter(entries), None)
        )
        play.set_enabled(bool(entries))
        note.set_text(
            f"이 PC에 저장한 검증 {len(entries)}건 · 읽을 수 없는 기록 {errors}건"
        )

    def reset():
        nonlocal revision, messages
        revision += 1
        reset_routing()
        reset_independent()
        messages = SimpleQueue()
        models.clear()
        policies.clear()
        model.set_options({}, value=None)
        policy.set_options({}, value=None)
        status.set_text("")
        diagnostics.clear()

    def tick():
        try:
            while True:
                status.set_text(messages.get_nowait())
        except Empty:
            pass

    def read_inputs():
        settings = read_settings()
        chosen = None
        checkpoint = None
        if settings.predictor == "model-c":
            if model.value not in models:
                raise ValueError("목록을 새로고침하고 120분 모델 C를 선택하세요.")
            chosen = models[model.value], model.value
        if presets[settings.preset][1] in ("E", "F"):
            if policy.value not in policies:
                raise ValueError("목록을 새로고침하고 저장 정책을 선택하세요.")
            if not rl_training.available():
                raise ValueError(f"강화학습 의존성이 필요합니다. {rl_training.INSTALL}")
            checkpoint = policies[policy.value][2]
        return settings, chosen, checkpoint

    async def execute(refresh=False):
        nonlocal busy
        if busy:
            return
        drive = get_drive()
        current = revision
        busy = True
        for control in (start, refresh_button, play):
            control.disable()
        try:
            if refresh:
                refresh_saved()
                play.disable()
                status.set_text("모델 확인 중…")
                runs, errors = rl_runs.list_runs(region)
                labels, paths = await run.io_bound(_models, models_dir, drive, region)
                if current != revision:
                    return
                models.clear()
                models.update(paths)
                model.set_options(
                    labels, value=model.value if model.value in labels else None
                )
                policies.clear()
                for r in runs:
                    if r.policy not in ("E", "F"):
                        continue
                    routing = saved_dispatch_label(r)
                    policies[r.run_id] = (
                        f"{r.run_id} · {r.steps:,}단계 · {routing} · 학습 {r.budget_label} · {describe(r.experiment, r.intercept)}",
                        r.policy,
                        (r.run_id, r.steps, r.checksum),
                        r.spec["purpose"],
                    )
                update_policies()
                status.set_text(
                    f"120분 모델 {len(paths)}개 · 정책 {len(policies)}개 · 정책 오류 {len(errors)}건"
                )
                return
            if not drive:
                raise ValueError("새 검증에는 공유 Drive 연결이 필요합니다.")
            settings, chosen, checkpoint = read_inputs()
            status.set_text("검증 준비 중…")
            key = await run.io_bound(
                _validate,
                drive,
                settings,
                chosen,
                checkpoint,
                messages.put,
                baseline_dispatch=baseline_choice(),
            )
            if current == revision and key:
                tick()
                refresh_saved(key)
                status.set_text(
                    f"{settings.day} · {settings.preset} 검증 기록 저장 완료"
                )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            ImportError,
            RuntimeError,
            EOFError,
        ) as exc:
            if current == revision:
                tick()
                status.set_text(f"실행할 수 없습니다. {exc}")
        finally:
            busy = False
            start.enable()
            refresh_button.enable()
            play.set_enabled(bool(saved.value))

    def update_policies():
        kind = presets[preset.value][1]
        options = {
            key: label
            for key, (label, p, _, use) in policies.items()
            if p == kind and use == purpose.value
        }
        policy.set_options(
            options, value=policy.value if policy.value in options else None
        )

    async def inspect_result():
        selected, current = saved.value, revision
        if not selected or busy:
            return
        diagnostics.clear()
        try:
            values = await run.io_bound(read_diagnostics, selected, region)
            if selected == saved.value and current == revision:
                diagnostics.clear()
                with diagnostics:
                    show_diagnostics(*values)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if selected == saved.value and current == revision:
                status.set_text(f"진단 조회 실패 · {exc}")

    async def open_result():
        if saved.value and not busy:
            await open_saved(saved.value)

    with ui.column().classes("dashboard-card w-full gap-3"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"{area.label} 하루 검증").classes("text-lg font-bold")
            refresh_button = ui.button(
                "모델·기록 새로고침", icon="refresh", on_click=lambda: execute(True)
            ).props("outline")
        if area.mileage_only:
            ui.label(
                "B 미지급 · C 규칙 지급은 E 학습 정책과 같은 예측기와 배차 조건으로 비교하세요."
            ).classes("subtle")
        ui.label(
            area.assumptions
            or f"{area.label} 모의 실험은 거치대 수를 넘어도 시민 반납을 허용합니다. 반납 실패율과 거치대 초과 반납 건수를 함께 확인하세요."
        ).classes("subtle")
        ui.label(
            "공유 날짜표를 사용하면 등록된 검증일을 선택하세요. 독립 시험일은 일반 검증에 사용할 수 없습니다."
        ).classes("subtle")
        with ui.row().classes("w-full items-center"):
            preset = ui.select(
                {k: LABELS[k] for k in presets},
                value="B" if area.mileage_only else "A",
                label="기본 시나리오",
            ).classes("w-60")
            purpose = purpose_field().classes("w-36")
            day = ui.input(
                "검증일 (KST)",
                value=_default_validation_day(region),
            ).props("type=date outlined dense")
            seed = ui.number("시민 시드", value=42, min=0, precision=0).classes("w-28")
            predictor = ui.select(
                {"average": "과거 평균", "model-c": "모델 C · 120분"},
                value="average",
                label="예측기",
            ).classes("w-44")
            # 대전도 정책을 학습할 때 선택한 예측기를 그대로 검증에 사용한다.
            interval = ui.select(
                {0: "사용 안 함", 10: "정기 배차", 5: "5분 중간 점검"},
                value=0,
                label="FieldOps 배차",
            ).classes("w-36")
            response = response_field()
            budget = ui.number(
                "월 예산 (P)", value=DEFAULT_MONTHLY_BUDGET, min=0, precision=0
            ).classes("w-36")
        with ui.row().classes("w-full items-center") as baseline_panel:
            algorithm = ui.select(
                list(ROUTING_PRESETS),
                value=DEFAULT_DISPATCH.routing_preset,
                label="기준 정책 배차 알고리즘",
            ).classes("w-52")
            cadence = ui.select(
                {
                    c.value: f"{c.value} · {c.minutes}분"
                    + (" + 긴급 점검" if c == DispatchCadence.R5 else "")
                    for c in DispatchCadence
                },
                value=DEFAULT_DISPATCH.cadence.value,
                label="기준 정책 배차 주기",
            ).classes("w-60")
            split_mode = ui.select(
                dict(SPLIT_MODES),
                value=DEFAULT_DISPATCH.split_mode,
                label="기준 정책 작업 분할",
            ).classes("w-52")
        ui.label(
            "정기 배차 시 E·F는 학습 당시 알고리즘과 주기, 분할 방식을 사용합니다. 5분 중간 점검은 R1에서만 가능합니다."
        ).classes("subtle")
        panel = ExperimentPanel()
        model = ui.select({}, label="120분 모델 C · 동적 추론").classes("w-full")
        policy = ui.select({}, label="저장 정책 · 로컬 체크포인트").classes("w-full")
        purpose.on_value_change(update_policies)
        with ui.row().classes("w-full items-center"):
            start = ui.button(
                "검증 실행 및 저장", icon="play_arrow", on_click=lambda: execute()
            )
            description = ui.label().classes("subtle")
        status = ui.label().props('role="status"')
        reset_independent = independent_workspace(
            region, get_drive, open_saved, SLOTS, refresh_saved
        )
        reset_routing = routing_workspace(region, get_drive, read_inputs, SLOTS)
        ui.separator()
        ui.label("저장 결과").classes("text-lg font-bold")
        with ui.row().classes("items-center w-full"):
            saved = ui.select({}, label="이 PC의 검증 기록").classes("flex-1 min-w-64")
            play = ui.button("저장 결과 재생", icon="map", on_click=open_result)
            ui.button(
                "적용률·예산 진단", icon="analytics", on_click=inspect_result
            ).bind_enabled_from(saved, "value", bool)
        diagnostics = ui.column().classes("w-full gap-2")
        saved.on_value_change(lambda: diagnostics.clear())
        note = ui.label().classes("subtle")
        ui.label(
            "저장된 결과는 Drive 연결 없이 하루 재생 지도에서 열립니다. 새 검증은 기존 결과를 덮어쓰지 않습니다."
        ).classes("subtle")
    preset.on_value_change(apply_preset)
    for control in (
        day,
        seed,
        predictor,
        interval,
        algorithm,
        cadence,
        split_mode,
        response,
        budget,
        *panel.controls.values(),
    ):
        control.on_value_change(update_label)
    apply_preset()
    try:
        refresh_saved()
    except (OSError, ValueError) as exc:
        note.set_text(str(exc))
        play.disable()
    ui.timer(0.5, tick)
    return reset
