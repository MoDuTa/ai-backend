"""월별 학습셋과 실험별 피처를 나눠 선택하고 검토한 명세만 대기열에 넣는다."""

import sqlite3
from collections.abc import Callable
from pathlib import Path

from nicegui import run, ui

from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.flows.feature_experiments import (
    enqueue_feature_experiments,
    plan_feature_experiments,
    plan_summary,
)
from ai_backend.flows.rolling_validation import (
    enqueue_rolling,
    fold_count,
    plan_rolling,
)
from ai_backend.flows.workflow_queue import WorkflowQueue, queue_error_message
from ai_backend.flows.workflow_state import (
    WorkflowPlan,
    WorkflowRequest,
    prepare_workflow_request,
)
from ai_backend.training.run_history import redact_user_home
from ai_backend.ui.monthly_selection import MonthlySelection
from ai_backend.ui.resource_preview import ResourcePreview
from ai_backend.ui.rl_compatibility import preview

MODES = {
    "single": "단일 실험 · 전체 피처",
    "rolling": "시계열 교차검증",
    "subset": "단일 실험 · 선택 피처",
    "drop-one": "비교 · 하나씩 제외",
    "add-one": "비교 · 하나씩 추가",
    "all": "비교 · 모든 조합",
}
HINTS = {
    "rolling": "첫 검증 기간 길이만큼 이동합니다. 서울은 학습 기간도 이동하고 대전은 학습 기간을 고정합니다. 튜닝을 끄고 미리보기에서 마지막 검증 월을 확인하세요. 독립 시험 월은 포함하지 마세요.",
    "single": "월별 학습셋의 모든 피처로 학습합니다.",
    "subset": "목록을 비우면 필수 입력만 사용합니다.",
    "drop-one": "전체 학습 피처로 시작해 비교 대상만 하나씩 뺍니다.",
    "add-one": "고정 피처로 시작해 비교 대상만 하나씩 더합니다.",
    "all": "비교 대상의 모든 조합을 만듭니다. 최대 6개 피처, 64개 실험입니다.",
}
Form = tuple[WorkflowRequest, str, str]


class ExperimentForm:
    def __init__(
        self,
        root: Path,
        picker: MonthlySelection,
        tune: ui.checkbox,
        get_form: Callable[[], Form],
        is_current: Callable[[], bool],
    ):
        self.root, self.picker, self.tune = root, picker, tune
        self.get_form, self.is_current = get_form, is_current
        self.busy = False
        self.revision = 0
        self.plans: tuple[WorkflowPlan, ...] = ()
        self.names = {}
        self.defaults = DAEJEON_LABELS if picker.region() == DAEJEON else FEATURE_LABELS
        self.mode = (
            ui.select({k: v for k, v in MODES.items() if k != "rolling"}, value="single", label="실험 방식")
            .props("outlined dense")
            .classes("w-full")
            .mark("workflow-feature-mode")
        )
        self.hint = ui.label(HINTS["single"]).classes("subtle")
        self.pool = (
            ui.select({}, value=[], multiple=True, label="학습에 사용할 피처")
            .props("outlined dense use-chips options-dense clearable")
            .classes("w-full")
            .mark("workflow-training-features")
        )
        self.vary = (
            ui.select({}, value=[], multiple=True, label="비교할 피처")
            .props("outlined dense use-chips options-dense clearable")
            .classes("w-full")
            .mark("workflow-vary-features")
        )
        self.fixed = ui.label().classes("subtle break-words")
        self.folds = ui.number("검증 횟수", value=3, min=2, max=12, step=1).mark("workflow-folds")
        self.folds.on_value_change(self.invalidate)
        self.mode.on_value_change(self.mode_changed)
        self.pool.on_value_change(self.pool_changed)
        self.vary.on_value_change(self.invalidate)
        tune.on_value_change(lambda: self.mode_changed(refresh=False))
        self.resources = ResourcePreview("workflow-memory-estimate")
        self.preview = (
            ui.button("실험 미리보기", icon="preview", on_click=self.build)
            .props("outline no-caps")
            .mark("workflow-preview")
        )
        self.message = ui.label().classes("subtle break-words").props('role="status"')
        with ui.column().classes("training-state w-full gap-2") as self.panel:
            self.summary = (
                ui.label().classes("font-semibold").mark("workflow-plan-count")
            )
            self.rows = ui.column().classes("w-full gap-1 max-h-72 overflow-y-auto")
            self.add = (
                ui.button("대기열에 등록", icon="playlist_add")
                .props("unelevated no-caps")
                .mark("workflow-enqueue")
            )
        self.mode_changed()

    @property
    def comparing(self):
        return self.mode.value not in ("single", "subset")

    def selected(self):
        if self.mode.value == "single":
            return self.picker.coverage.automatic if self.picker.coverage else None
        if self.picker.common_groups and not self.picker.coverage:
            raise ValueError("직접 선택과 자동 조합은 공통 학습셋 생성 후 가능합니다.")
        return tuple(self.pool.value or ())

    def labels(self, groups):
        names = self.defaults | self.picker.labels
        return ", ".join(names.get(k, k) for k in groups) or "필수 입력만"

    def sync_picker(self):
        # 공통 피처 확인 때마다 체크박스가 새로 만들어진다.
        for box in self.picker.boxes.values():
            box.on_value_change(self.dataset_changed)
        modes = dict(MODES)
        if not self.picker.coverage:
            modes.pop("rolling")
        if self.picker.common_groups:
            modes["single"] = "단일 실험 · 자동 선택"
            if not self.picker.coverage:
                modes = {"single": modes["single"]}
        self.mode.set_options(modes, value=self.mode.value if self.mode.value in modes else "single")
        self.mode_changed()
        self.dataset_changed()

    def dataset_changed(self):
        names = self.defaults | self.picker.labels
        self.names = {
            k: names.get(k, k) for k, box in self.picker.boxes.items() if box.value
        }
        selected = list(self.names)
        if report := self.picker.coverage:
            choices = report.automatic if self.comparing else report.selectable
            self.names = {k: names.get(k,k) for k in choices}
            selected = list(report.automatic)
        self.pool.set_options(self.names, value=selected)
        self.pool_changed()

    def pool_changed(self):
        options = {k: self.names[k] for k in self.pool.value or () if k in self.names}
        self.vary.set_options(options, value=list(options))
        self.invalidate()

    def mode_changed(self, *, refresh=True):
        if refresh and self.picker.coverage:
            self.dataset_changed()
        notice = (
            " 조합마다 별도 Study로 탐색하고 추천 설정으로 다시 학습합니다."
            if self.tune.value and self.comparing and self.mode.value != "rolling"
            else ""
        )
        hint = HINTS[self.mode.value]
        if self.picker.common_groups and self.mode.value == "single":
            hint = "학습·검증 모두 사용 가능한 묶음만 자동 선택합니다."
        self.hint.set_text(hint + notice)
        self.pool.set_visibility(self.mode.value != "single")
        rolling = self.mode.value == "rolling"
        self.folds.set_visibility(rolling)
        self.vary.set_visibility(self.comparing and not rolling)
        self.fixed.set_visibility(self.comparing and not rolling)
        self.invalidate()

    def invalidate(self):
        self.revision += 1
        self.plans = ()
        self.panel.set_visibility(False)
        self.message.set_text("")
        varied = set(self.vary.value or ())
        fixed = [k for k in self.pool.value or () if k not in varied]
        self.fixed.set_text("고정 피처 · " + self.labels(fixed))
        if self.mode.value == "subset" and (report := self.picker.coverage):
            absent = [key for key in self.pool.value or () if key in report.groups
                      and not report.groups[key].validation.valid]
            if absent:
                self.message.set_text("검증 자료 없음 · " + self.labels(absent))
        inputs = None
        if self.picker.ready() and not self.comparing and self.is_current():
            try:
                inputs = self.get_form()[0].estimate_input()
            except (ValueError, OSError, TypeError):
                pass  # 설정이 완성되기 전에는 이전 예상량을 표시하지 않는다.
        self.resources.select(inputs)
        self.update()

    def update(self):
        ready = self.picker.ready()
        self.preview.set_enabled(ready and not self.busy)
        self.add.set_enabled(ready and not self.busy and bool(self.plans))
        if self.plans and not ready:
            self.invalidate()

    def plan(self, form, mode, vary, count=None):
        request, title, description = form
        if mode == "rolling":
            if not isinstance(count, (float, int)) or not 2 <= count <= 12 or int(count) != count:
                raise ValueError("검증 횟수는 2~12 사이의 정수여야 합니다.")
            return plan_rolling(self.root, request, int(count), title, description)
        if mode in ("single", "subset"):
            return (
                WorkflowPlan.from_prepared(
                    self.root,
                    prepare_workflow_request(request),
                    title=title,
                    description=description,
                ),
            )
        return plan_feature_experiments(
            self.root,
            request,
            mode=mode,
            vary=vary,
            title=title,
            description=description,
        )

    async def build(self):
        if self.busy or not self.is_current():
            return
        self.invalidate()
        revision = self.revision
        self.busy = True
        self.update()
        try:
            form = self.get_form()
            plans = await run.io_bound(
                self.plan, form, self.mode.value, tuple(self.vary.value or ()), self.folds.value
            )
            if (
                not plans
                or revision != self.revision
                or self.panel.is_deleted
                or not self.is_current()
                or not self.picker.ready()
            ):
                return
            self.plans = plans
            self.snapshot = form
            variants = tuple(p.spec.request.training_features for p in plans)
            self.resources.select(form[0].estimate_input(variants))
            summary = plan_summary(form[0], len(plans))
            if self.mode.value == "rolling":
                summary += " · 메모리 예상은 첫 회차 기준"
            if form[0].unified_revision:
                summary += f" · 정답 {form[0].monthly.selected_policy}"
            if form[0].include_estimated_zeros:
                summary += f" · 추정 0건 학습 가중치 {form[0].seoul_weight:.1f}"
            self.summary.set_text(summary)
            self.rows.clear()
            with self.rows:
                for plan in plans:
                    groups = plan.spec.request.training_features
                    with ui.column().classes(
                        "gap-0 w-full py-1 border-b border-slate-200"
                    ):
                        ui.label(plan.spec.title).classes("font-medium break-all")
                        ui.label(
                            self.labels(form[0].features if groups is None else groups)
                        ).classes("subtle break-all")
                        request = plan.spec.request
                        # 생성 전에는 기간별 자동 선택 결과가 아직 없다.
                        planned = (
                            request.features
                            if groups is None and request.unified_revision is None
                            else groups
                        )
                        ui.label(preview(
                            request.region, request.max_minutes, planned,
                            request.end, self.defaults | self.picker.labels,
                        )).classes("subtle break-words").mark("workflow-rl-status")
            self.panel.set_visibility(True)
        except (ValueError, OSError, RuntimeError) as exc:
            if revision == self.revision and not self.message.is_deleted:
                self.message.set_text(redact_user_home(str(exc)))
        finally:
            self.busy = False
            if not self.panel.is_deleted:
                self.update()

    def _register(self, plans):
        # enqueue_many가 등록 잠금 아래 대상 지역의 미완료 그룹만 복구한다.
        queue = WorkflowQueue(self.root, recover_groups=False)
        if len(plans) == 1:
            return [queue.enqueue(plans[0].save())]
        if fold_count(plans[0].spec.group_id):
            return enqueue_rolling(queue, plans)
        return enqueue_feature_experiments(queue, plans)

    async def register(self):
        if self.busy or not self.plans or not self.is_current():
            return None
        self.busy = True
        self.update()
        plans = self.plans
        try:
            if self.get_form() != self.snapshot:
                raise ValueError("입력이 바뀌었습니다. 다시 미리보기 하세요.")
            self.invalidate()
            entries = await run.io_bound(self._register, plans)
            if entries and not self.panel.is_deleted:
                self.message.set_text(
                    f"실험 {len(entries)}개 등록 완료 · {entries[0].group_id}"
                )
                return entries[0].workflow_id
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
            if not self.panel.is_deleted:
                self.invalidate()
                self.message.set_text(
                    f"대기열 등록 실패 · {queue_error_message(exc)}"
                )
        finally:
            self.busy = False
            if not self.panel.is_deleted:
                self.update()
        return None
