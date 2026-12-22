"""데이터셋 일괄 생성과 Prefect 실행에서 쓰는 기간·공통 피처 선택기."""

from collections.abc import Callable
from pathlib import Path

import duckdb
from nicegui import run, ui

from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.flows.monthly_selection import Period, inspect_month
from ai_backend.flows.workflow_state import month_range, workflow_months
from ai_backend.training.prediction_horizons import PredictionHorizon


class MonthlySelection:
    def __init__(
        self,
        prefix: str,
        drive: Callable[[], Path | None],
        region: Callable[[], str],
        horizon: Callable[[], PredictionHorizon],
        estimated: ui.checkbox,
        policy: ui.radio | None,
        prepare: ui.checkbox | None = None,
    ):
        self.prefix = prefix
        self.drive, self.region, self.horizon = drive, region, horizon
        self.estimated, self.policy, self.prepare = estimated, policy, prepare
        self.checked: Period | None = None
        self.on_change: Callable[[], None] = lambda: None
        self.identity = False
        self.revision = 0
        self.boxes = {}
        self.labels = {}
        self.enabled = True

        def field(label, key):
            return (
                ui.input(label)
                .props("type=month stack-label outlined dense")
                .classes("flex-1 min-w-[150px]")
                .mark(f"{prefix}-{key}")
            )

        with ui.row().classes("w-full gap-2"):
            self.first = field("학습 시작 월", "train-start")
            self.last = field("학습 종료 월", "train-end")
        self.include_validation = None
        if prepare is None:
            self.include_validation = ui.checkbox(
                "검증 기간도 함께 생성", value=True
            ).mark(f"{prefix}-include-validation")
        with ui.row().classes("w-full gap-2") as validation:
            self.start = field("검증 시작 월", "validation-start")
            self.end = field("검증 종료 월", "validation-end")
        if self.include_validation is not None:
            validation.bind_visibility_from(self.include_validation, "value")
        self.fields = [
            f
            for f in (
                self.first,
                self.last,
                self.start,
                self.end,
                self.include_validation,
                estimated,
                policy,
                prepare,
            )
            if f is not None
        ]
        for control in self.fields:
            control.on_value_change(self.invalidate)
        self.check = (
            ui.button("공통 피처 확인", icon="checklist", on_click=self.scan)
            .props("outline no-caps")
            .mark(f"{prefix}-check")
        )
        self.note = ui.label().classes("subtle break-words").props('role="status"')
        self.options = ui.column().classes("w-full gap-1")
        self.invalidate()

    def period(self) -> Period:
        root = self.drive()
        if root is None:
            raise ValueError("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
        region = self.region()
        training = month_range(self.first.value, self.last.value, "학습")
        validation = ()
        if self.include_validation is None or self.include_validation.value:
            training, validation = workflow_months(
                training, self.start.value or "", self.end.value or "", region
            )
        return Period(
            root,
            region,
            self.horizon(),
            training,
            validation,
            bool(self.prepare is not None and self.prepare.value),
            self.estimated.value,
            self.policy.value if region == DAEJEON else None,
        )

    def invalidate(self):
        # 조회 중 조건이 바뀌면 이전 결과와 사용자가 체크한 값이 남지 않도록 한다.
        self.revision += 1
        self.checked = None
        if self.include_validation is not None:
            name = "학습" if self.include_validation.value else "생성"
            self.first.set_label(f"{name} 시작 월")
            self.last.set_label(f"{name} 종료 월")
        self.options.clear()
        self.boxes.clear()
        self.check.set_enabled(self.enabled)
        self.note.set_text("시작·종료 월을 포함한 모든 달의 입력을 확인합니다.")
        self.on_change()

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        for field in (*self.fields, self.check, *self.boxes.values()):
            field.set_enabled(enabled)

    def ready(self):
        try:
            return self.checked is not None and self.checked == self.period()
        except ValueError:
            return False

    def selection(self):
        if not self.ready():
            raise ValueError("현재 기간의 공통 피처를 먼저 확인하세요.")
        return self.checked, tuple(key for key, box in self.boxes.items() if box.value)

    async def scan(self):
        if not self.enabled or not self.check.enabled:
            return
        self.invalidate()
        revision = self.revision
        self.check.disable()
        month = ""
        try:
            period = self.period()
            results = {}
            months = period.months
            for index, month in enumerate(months, 1):
                self.note.set_text(f"입력 확인 중 · {index} / {len(months)} · {month}")
                result = await run.io_bound(inspect_month, period, month)
                if self.note.is_deleted or self.revision != revision or result is None:
                    return
                if (
                    self.drive() != period.drive
                    or self.region() != period.region
                    or self.horizon() != period.horizon
                ):
                    self.invalidate()
                    return
                results[month] = result
            if len({r.identity for r in results.values()}) != 1:
                raise ValueError("대전 대여소 내부 ID 적용 기준이 월마다 다릅니다.")
            self.identity = results[months[0]].identity
            common = set.intersection(*(set(r.available) for r in results.values()))
            auto = set().union(*(r.automatic for r in results.values()))
            names = DAEJEON_LABELS if period.region == DAEJEON else FEATURE_LABELS
            names = names | {
                k: self.labels[k]
                for k in self.labels
                if k in names or k.startswith("custom_")
            }
            duration = (
                f"학습 {len(period.training)}개월 · 검증 {len(period.validation)}개월"
                if period.validation
                else f"생성 {len(months)}개월"
            )
            self.note.set_text(
                f"{duration} · 공통 피처 {len(common.intersection(names))}개"
            )
            with self.options:
                ui.label("추가 피처").classes("font-bold")
                ui.label(
                    "필수 입력은 자동 포함됩니다. 모든 월에 같은 피처를 적용합니다."
                ).classes("subtle")
                if auto:
                    ui.label(
                        "자동 정제 항목은 실행할 때 원본을 정제한 뒤 다시 검사합니다."
                    ).classes("subtle")
                for key, label in names.items():
                    if key in common:
                        text = label + (" · 자동 정제" if key in auto else "")
                        self.boxes[key] = (
                            ui.checkbox(text)
                            .props("dense")
                            .mark(f"{self.prefix}-feature-{key}")
                        )
                if excluded := names.keys() - common:
                    with ui.expansion(
                        f"선택 불가 · {len(excluded)}개", icon="info_outline"
                    ).classes("w-full"):
                        for key, label in names.items():
                            if key in excluded:
                                missing = [
                                    m
                                    for m, r in results.items()
                                    if key not in r.available
                                ]
                                detail = (
                                    "전체 기간"
                                    if len(missing) == len(results)
                                    else ", ".join(missing)
                                )
                                ui.label(f"{label} · 입력 부족 {detail}").classes(
                                    "subtle break-words"
                                )
            self.checked = period
            self.on_change()
        except (OSError, ValueError, duckdb.Error) as exc:
            if self.revision == revision and not self.note.is_deleted:
                self.note.set_text(f"{month} 입력 확인 실패 · {exc}".strip())
        finally:
            if self.revision == revision and not self.check.is_deleted:
                self.check.set_enabled(self.enabled)
