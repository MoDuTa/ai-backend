"""데이터셋 일괄 생성과 Prefect 실행에서 쓰는 기간·공통 피처 선택기."""

from collections.abc import Callable
from pathlib import Path

import duckdb
from nicegui import run, ui

from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.flows.monthly_selection import Period, inspect_month
from ai_backend.flows.workflow_state import month_range, workflow_months
from ai_backend.training.feature_coverage import period_report
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.ui.training_features import render_coverage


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
        datasets: Path | None = None,
    ):
        self.prefix = prefix
        self.datasets = datasets
        self.coverage = None
        self.common_groups = ()
        self.common = ui.checkbox("월별 공통 학습셋").mark(f"{prefix}-unified")
        self.version = ui.number(
            "공통 학습셋 판본", value=1, min=1, max=999999, precision=0
        ).props("outlined dense")
        self.version.bind_visibility_from(self.common, "value")
        if datasets is None:
            ui.label("기록 정답을 먼저 만들고, 근거가 있는 월은 추정 정답도 함께 만듭니다. 정답 정책은 학습할 때 선택합니다.").classes("subtle").bind_visibility_from(self.common, "value")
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
                self.common,
                self.version,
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
        self.policy_options = dict(policy.options) if policy is not None else {}
        for control in self.fields:
            if self.datasets is not None and control in (estimated, policy):
                control.on_value_change(self.change_policy)
            else:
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
        if self.common.value and not self.version.value:
            raise ValueError("공통 학습셋 판본을 입력하세요.")
        return Period(
            root,
            region,
            self.horizon(),
            training,
            validation,
            bool(self.prepare is not None and self.prepare.value),
            self.estimated.value if region != DAEJEON and not (self.common.value and self.datasets is None) else False,
            ("A" if self.common.value and self.datasets is None else self.policy.value) if region == DAEJEON else None,
            int(self.version.value) if self.common.value else None,
        )

    def change_policy(self):
        refresh = self.checked is not None and self.common.value
        self.invalidate()
        if refresh:
            return self.scan()

    def invalidate(self):
        # 조회 중 조건이 바뀌면 이전 결과와 사용자가 체크한 값이 남지 않도록 한다.
        self.revision += 1
        self.checked = None
        if self.datasets is not None and self.enabled:
            if self.policy is not None and self.policy.options != self.policy_options:
                self.policy.set_options(self.policy_options)
            if self.policy is None:
                self.estimated.enable()
        if self.include_validation is not None:
            name = "학습" if self.include_validation.value else "생성"
            self.first.set_label(f"{name} 시작 월")
            self.last.set_label(f"{name} 종료 월")
        self.options.clear()
        self.boxes.clear()
        self.common_groups = ()
        self.coverage = None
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
        return self.checked, self.common_groups or tuple(
            key for key, box in self.boxes.items() if box.value
        )

    def _plan(self, period, identity=None):
        return MonthlyPipeline(
            period.drive,
            self.datasets or Path("."),
            (),
            period.region,
            station_identity=identity,
            target_policy=period.policy,
            horizon=period.horizon,
            include_estimated_zeros=period.estimated,
            unified_revision=period.unified_revision,
        )

    def _existing(self, period):
        plan = self._plan(period)
        if all(plan.folder(m).is_dir() for m in period.months):
            from ai_backend.features.target_bundle import period_summary
            summary, missing = period_summary(plan.output / plan.profile, period.training, period.validation, plan.selected_policy)
            if missing and plan.selected_policy in ("T02", "B", "C"):
                raise ValueError("추정 정답 준비 불가 · " + missing)
            return plan, period_report(
                plan.output / plan.profile, period.training, period.validation, plan.selected_policy
            ), summary, missing
        return None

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
            names = DAEJEON_LABELS if period.region == DAEJEON else FEATURE_LABELS
            names = names | {
                k: self.labels[k]
                for k in self.labels
                if k in names or k.startswith("custom_")
            }
            if period.unified_revision and self.datasets is not None:
                saved = await run.io_bound(self._existing, period)
                if (
                    self.note.is_deleted
                    or self.revision != revision
                    or self.period() != period
                ):
                    return
                if saved:
                    plan, self.coverage, summary, missing = saved
                    if missing:
                        if self.policy is not None:
                            self.policy.set_options({"A": self.policy_options["A"]})
                        else:
                            self.estimated.disable()
                    self.common_groups = plan.features
                    self.identity = bool(plan.station_identity)
                    self.note.set_text(
                        f"공통 학습셋 판본 {period.unified_revision} · 학습 {len(period.training)}개월 · 검증 {len(period.validation)}개월"
                    )
                    with self.options:
                        ui.label(summary)
                        if missing:
                            ui.label("추정 정답 준비 불가 · " + missing).classes("text-warning")
                        render_coverage(self.coverage, names)
                    self.checked = period
                    self.on_change()
                    return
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
            duration = (
                f"학습 {len(period.training)}개월 · 검증 {len(period.validation)}개월"
                if period.validation
                else f"생성 {len(months)}개월"
            )
            if period.unified_revision:
                plan = self._plan(period, self.identity)
                self.common_groups = plan.features
                self.note.set_text(
                    f"{duration} · 공통 학습셋 {len(plan.features)}개 묶음 · 판본 {period.unified_revision}"
                )
                with self.options:
                    ui.label(
                        "모든 지원 열을 저장합니다. 없는 선택 입력은 NULL로 유지합니다."
                    )
                    with ui.expansion("월별 입력 준비 상태").classes("w-full"):
                        for key in plan.features:
                            absent = [
                                m for m, r in results.items() if key not in r.available
                            ]
                            automatic = [
                                m for m, r in results.items() if key in r.automatic
                            ]
                            ui.label(
                                names.get(key, key)
                                + (
                                    " · 입력 없음 " + ", ".join(absent)
                                    if absent
                                    else " · 준비"
                                )
                                + (
                                    " · 자동 정제 " + ", ".join(automatic)
                                    if automatic
                                    else ""
                                )
                            )
                    if self.datasets is not None:
                        ui.label(
                            "생성 후 실제 보유율로 자동 선택합니다. 직접 선택과 조합 비교는 데이터 목록·생성에서 먼저 생성하세요."
                        )
                self.checked = period
                self.on_change()
                return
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
