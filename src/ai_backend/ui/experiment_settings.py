"""강화학습과 하루 검증에서 같은 입력 단위와 기본값을 사용한다."""

from dataclasses import asdict

from nicegui import ui

from ai_backend.rebalancing.engine.citizens import PROFILES
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.version import DEVELOPMENT

PURPOSE_LABELS = {DEVELOPMENT: "개발", "main": "본 실험"}


def purpose_field():
    return ui.select(PURPOSE_LABELS, label="실행 용도", value=DEVELOPMENT).props(
        "outlined dense"
    )


LABELS = {
    "lead_minutes": "관측 마감",
    "trucks_per_center": "센터별 트럭 수",
    "speed_kmh": "운행 속도 (km/h)",
    "service_seconds": "대당 상하차 (초)",
    "failures": "첫 실패 (건)",
    "abandonments": "최종 포기 (건)",
    "empty_minutes": "고갈 (개소·분)",
    "excess_minutes": "과잉 (개소·분)",
    "handling_minutes": "차량 상하차 (분)",
    "approved_points": "지급액 (P)",
    "distance_km": "차량 거리 (km)",
    "detour_minutes": "시민 우회 (분)",
}


RESPONSE_INTERCEPT = {name: value for value, (name, _) in PROFILES.items()}


def response_field():
    return ui.select(
        {
            "R0": "R0 · 인지 없음 (지급 유지)",
            "R1": "R1 · 10% / −2.5",
            "R2": "R2 기본 · 30% / −1.5",
            "R3": "R3 · 50% / −0.5",
        },
        value="R2",
        label="시민 반응 (인지율 / 절편)",
    ).classes("w-56")


def describe(experiment, intercept):
    profile = PROFILES[intercept][0] if intercept in PROFILES else f"절편 {intercept:g}"
    return (
        f"시민 반응 {profile} · 센터별 트럭 {experiment.trucks_per_center}대 · "
        f"{experiment.speed_kmh:g}km/h · 대당 {experiment.service_seconds}초"
        f" · 관측 {experiment.lead_minutes}분 전"
    )


class ExperimentPanel:
    defaults = asdict(Experiment())

    def __init__(self):
        self.controls = {}
        self.controls["lead_minutes"] = ui.select(
            {0: "적용 직전 (개발용)", 2: "2분 전 (과거 수신 시각 가정)"},
            label=LABELS["lead_minutes"],
            value=0,
        ).classes("w-full")
        with ui.expansion("트럭 조건과 보상 가중치", icon="tune").classes("w-full"):
            for title, keys in (
                ("모의 트럭 · 적재 한도 15대", tuple(self.defaults)[:3]),
                (
                    "단위당 감점 · 값이 클수록 해당 비용을 줄이는 데 집중합니다.",
                    tuple(Experiment().weights),
                ),
            ):
                ui.label(title).classes("subtle")
                with ui.row().classes("w-full"):
                    for key in keys:
                        integer = key in {"trucks_per_center", "service_seconds"}
                        self.controls[key] = ui.number(
                            LABELS[key],
                            value=self.defaults[key],
                            min=1 if integer else 0,
                            step=1 if integer else 0.0001,
                        ).classes("w-36")
            ui.button("트럭·가중치 기본값 복원", on_click=self.reset).props(
                "flat dense"
            )

    def reset(self):
        for key, field in self.controls.items():
            if field.enabled:
                field.set_value(self.defaults[key])

    def read(self):
        values = {}
        for key, field in self.controls.items():
            value = field.value
            if value is None:
                raise ValueError(f"{LABELS[key]}을 입력하세요.")
            if key in {"trucks_per_center", "service_seconds"}:
                if not float(value).is_integer():
                    raise ValueError(f"{LABELS[key]}은 정수로 입력하세요.")
                value = int(value)
            values[key] = value
        return Experiment(**values)
