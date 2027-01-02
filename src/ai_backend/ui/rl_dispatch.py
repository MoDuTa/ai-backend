"""강화학습 화면의 FieldOps 설정. OR-Tools와 학습 라이브러리를 불러오지 않는다."""

from datetime import datetime, timedelta
from functools import cache

from nicegui import ui

from ai_backend.rebalancing.fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    ROUTING_PRESETS,
    SPLIT_MODES,
    T08,
    DispatchCadence,
    DispatchSettings,
)
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS


def _preset_label(key, settings):
    title = {
        "R01": "FieldOps 초안",
        "R02": "기본",
        "R03": "시간 확대",
        "R04": "탐색 확대",
        T08: "FieldOps · 고정 5대",
    }.get(key)
    if title is None:
        title = f"전체 후보 {settings.candidate_limit or '무제한'}"
    return f"{key} · {title} · {settings.full_ms:,}/{settings.partial_ms:,}ms"


def _cadence_label(cadence):
    extra = " + 10분마다 긴급 점검" if cadence == DispatchCadence.R5 else ""
    return f"{cadence.value} · {cadence.minutes}분{extra}"


def split_selector(algorithm, label):
    # T08로 전환해도 다른 프리셋에서 쓰던 분할 선택은 보존한다.
    selector = ui.select(
        dict(SPLIT_MODES), value=DEFAULT_DISPATCH.split_mode, label=label
    ).bind_visibility_from(algorithm, "value", lambda key: key != T08)
    ui.label("T08 · 신규 작업은 5대씩 나누고 잔량은 별도로 배정합니다.").classes(
        "subtle"
    ).bind_visibility_from(algorithm, "value", lambda key: key == T08)
    return selector


def selected_dispatch(algorithm, cadence, split_mode):
    return DispatchSettings(
        algorithm.value,
        cadence.value,
        split_mode=None if algorithm.value == T08 else split_mode.value,
    )


def dispatch_label(dispatch):
    return f"배차 알고리즘 {dispatch.routing_preset or '직접 설정'} · 배차 주기 {_cadence_label(dispatch.cadence)} · {SPLIT_MODES[dispatch.split_mode]} 분할"


def saved_dispatch_label(model):
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import saved_dispatch

    try:
        choice = saved_dispatch(model.spec)
        return dispatch_label(choice) if choice else "차량 엔진 미사용"
    except (KeyError, TypeError, ValueError):
        return "배차 설정 확인 필요"


@cache
def _daily_rounds(region, cadence, operating=False):
    from ai_backend.rebalancing.fieldops.shifts import tashu_schedule

    schedule = tashu_schedule() if operating else REGIONAL_SHIFTS[region]
    # 지역 기본 근무표에서 정기 회차만 센다. 차량·작업 수와 무관하다.
    times = (datetime(2000, 1, 1) + timedelta(minutes=i) for i in range(0, 1440, 10))
    return sum(
        cadence.due(at, bool(schedule and schedule.opens(at)))
        for at in times
        if schedule is None or schedule.operating(at)
    )


class DispatchPanel:
    def __init__(self):
        with ui.column().classes("w-full gap-2"):
            ui.label("FieldOps 배차").classes("text-sm font-semibold")
            self.algorithm = (
                ui.select(
                    {
                        key: _preset_label(key, cfg)
                        for key, cfg in ROUTING_PRESETS.items()
                    },
                    value=DEFAULT_DISPATCH.routing_preset,
                    label="배차 알고리즘 · 전체/부분 탐색 상한",
                )
                .props("outlined dense options-dense")
                .classes("w-full")
                .mark("rl-routing-preset")
            )
            self.cadence = (
                ui.select(
                    {item.value: _cadence_label(item) for item in DispatchCadence},
                    value=DEFAULT_DISPATCH.cadence.value,
                    label="배차 주기",
                )
                .props("outlined dense")
                .classes("w-full")
                .mark("rl-dispatch-cadence")
            )
            self.split_mode = (
                split_selector(self.algorithm, "신규 작업 분할")
                .props("outlined dense")
                .classes("w-full")
                .mark("rl-split-mode")
            )
            self.summary = ui.label().classes("text-sm font-medium text-primary")
            self.hint = ui.label().classes("subtle")
            self.warning = ui.label().classes("text-sm text-amber-900")
            self.warning.set_visibility(False)

    def read(self):
        if self.algorithm.value not in ROUTING_PRESETS:
            raise ValueError("배차 알고리즘을 선택하세요.")
        return selected_dispatch(self.algorithm, self.cadence, self.split_mode)

    def preview(self, region, policy, operating=False):
        if region not in REGIONAL_SHIFTS:
            return
        choice = self.read()
        cfg = choice.routing
        rounds = _daily_rounds(region, choice.cadence, operating)
        full = cfg.candidate_limit_for(True) or "무제한"
        partial = cfg.candidate_limit_for(False) or "무제한"
        self.summary.set_text(
            f"하루 정기 배차 {rounds}회 · 전체/부분 후보 상한 {full}/{partial}"
        )
        notes = [
            "새 학습에 적용합니다. 정책은 10분마다 결정하며 기존 차량은 계속 이동합니다."
        ]
        if choice.cadence == DispatchCadence.R5:
            notes.append(
                "정기 배차 사이에는 재고 0대 또는 거치율 400% 이상인 미배정 지점에 유휴 차량만 추가 배정합니다."
            )
        if policy in ("T", "F") and choice.cadence != DispatchCadence.R1:
            notes.append(
                "배차가 없는 회차의 트럭 개입 목표는 다음 회차로 이월하지 않습니다."
            )
        self.hint.set_text(" ".join(notes))
        if choice.routing_preset == "R01":
            self.warning.set_text(
                "센터마다 한 번에 최대 10초를 탐색해 학습 시간이 길어질 수 있습니다."
            )
        elif cfg.candidate_limit is None:
            self.warning.set_text(
                "전체 배차 후보 수에 제한이 없어 메모리와 계산량이 늘어날 수 있습니다."
            )
        self.warning.set_visibility(cfg.candidate_limit is None)
