"""월별 원본과 분리해 학습에 사용할 피처 묶음만 선택한다."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nicegui import ui

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.training.feature_selection import (
    SEOUL_TRAINING_LABELS,
    SEOUL_WEATHER,
    WEATHER_DATA_GROUPS,
    seoul_weather_selected,
    training_groups,
)
from ai_backend.ui.rl_compatibility import preview
from ai_backend.ui.training_settings_state import CopiedSettings, TrainingSettingsState


def render_coverage(report, labels):
    if report.monthly:
        from ai_backend.ui.quality_matrix import quality_matrix

        quality_matrix(report.monthly, labels)
    ui.label("피처 보유율 · 피처 행 기준, 묶음 중 하나라도 유효한 행").classes(
        "font-semibold"
    )
    ui.label(
        "학습·검증 모두 완전한 묶음을 기본 선택합니다. 일부 결측과 검증 자료 없음은 직접 선택하세요."
    ).classes("subtle")
    for key, stats in report.groups.items():
        title = f"{labels.get(key, key)} · {stats.status} · 학습 {stats.training.label} · 검증 {stats.validation.label}"
        with ui.expansion(title).classes("w-full").props("dense"):
            if not stats.training.valid:
                ui.label("학습 기간에 이 묶음의 유효값이 없습니다.").classes("subtle")
            for name, pair in stats.columns.items():
                ui.label(
                    f"{name} · 학습 {pair[0].label} · 검증 {pair[1].label}"
                ).classes("break-all")
                for role, rate in zip(("학습", "검증"), pair, strict=True):
                    missing = tuple(
                        d for d in rate.missing if d[:7] not in rate.missing_months
                    )
                    for kind, days in (
                        ("전체 결측 월", rate.missing_months),
                        ("전체 결측일", missing),
                        ("일부 결측", rate.partial),
                    ):
                        if days:
                            ui.label(f"{role} {kind} · {', '.join(days)}").classes(
                                "subtle break-words"
                            )


@dataclass(frozen=True)
class CopiedFeatureDraft:
    """같은 화면에서 알고리즘 전환이나 Drive 복구 후 원본과 편집값을 다시 연결한다."""

    source: CopiedSettings
    groups: tuple[str, ...] | None
    missing: tuple[str, ...] = ()
    automatic: bool = False


@dataclass(frozen=True)
class SharedFeatureDraft:
    """일시적인 Drive 장애 동안 같은 화면에서만 보관하는 피처 선택."""

    scope: tuple[str, Path, str | None]
    current: CopiedFeatureDraft | tuple[str, ...] | None
    paused: tuple[CopiedFeatureDraft, ...]

    @property
    def groups(self) -> tuple[str, ...] | None:
        return self.current.groups if isinstance(self.current, CopiedFeatureDraft) else self.current


class TrainingFeaturePicker:
    def __init__(self, on_change: Callable[[], None]):
        self._scope = None
        self._source: CopiedSettings | None = None
        self._paused: dict[str, CopiedFeatureDraft] = {}
        self._missing: tuple[str, ...] = ()
        self.coverage = None
        self.error = ""
        self._updating = False
        self._labels = {}
        self._automatic: tuple[str, ...] = ()
        self._legacy_weather: tuple[str, ...] = ()
        with ui.element("section").classes("dashboard-card") as self.card:
            with ui.row().classes("panel-heading w-full items-center justify-between"):
                ui.html("<h2>학습 피처</h2>")
                self.restore = (
                    ui.button("원본 피처로 되돌리기", icon="undo", on_click=self.restore_source)
                    .props("flat dense no-caps").mark("restore-model-features")
                )
                self.mode = (
                    ui.toggle({"all": "전체 피처", "subset": "직접 선택"}, value="all")
                    .props("no-caps unelevated")
                    .mark("training-feature-mode")
                )
            self.hint = ui.label().classes("subtle")
            self.accept = (
                ui.button("사용 가능한 피처만 적용", on_click=self.accept_available)
                .props("outline dense no-caps").mark("accept-available-features")
            )
            self.groups = (
                ui.select({}, multiple=True, value=[], label="학습에 사용할 피처")
                .props("outlined dense use-chips options-dense clearable")
                .classes("w-full")
                .mark("training-features")
            )

        with self.card:
            self.rl_hint = ui.label().classes("subtle break-words").mark("rl-feature-hint")
            self.details = ui.column().classes("w-full gap-1 max-h-96 overflow-auto")

        def changed():
            if not self._updating:
                self._missing = ()
                on_change()

        self.mode.on_value_change(changed)
        self.groups.on_value_change(changed)
        self.card.set_visibility(False)
        self._on_change = on_change

    def show_compatibility(self, settings, selection, region, prior_months):
        self.rl_hint.set_text("")
        if not selection or not self.allowed(settings):
            return
        groups = self.selected(settings)
        if groups is None:
            groups = tuple(self.coverage.groups if self.coverage else self.groups.options)
            if not groups and (not self._scope or self._scope[2] != "features-base"):
                groups = None
        self.rl_hint.set_text(preview(
            region, selection.max_minutes, groups,
            max((selection.validation_end, *prior_months)), self._labels,
        ))

    def configure(
        self,
        region: str,
        root: Path,
        profile: str | None,
        available: tuple[str, ...],
        labels: dict[str, str],
        restored: object = None,
        coverage=None,
        error="",
        *,
        copied_draft: CopiedSettings | None = None,
    ) -> None:
        scope = (region, root, profile)
        self.details.clear()
        self.coverage, self.error = coverage, error
        with self.details:
            if error:
                ui.label(error).classes(
                    "subtle" if error.startswith("학습·검증 기간") else "text-negative"
                )
            elif coverage:
                render_coverage(
                    coverage,
                    (DAEJEON_LABELS if region == DAEJEON else FEATURE_LABELS) | labels,
                )
        self.mode.set_enabled(not error)
        self.groups.set_enabled(not error)
        if error and scope == self._scope:
            return
        if coverage:
            available = coverage.selectable
        automatic = coverage.automatic if coverage else ()
        self._legacy_weather = ()
        if region == SEOUL:
            self._legacy_weather = tuple(key for key in available if key in WEATHER_DATA_GROUPS)
            # 이전 모델과 저장한 화면이 사용했던 날씨 묶음도 복원할 수 있게 한다.
            prior = set(copied_draft.training_features or ()) if copied_draft else set()
            if isinstance(restored, (CopiedFeatureDraft, SharedFeatureDraft)):
                prior.update(restored.groups or ())
            elif isinstance(restored, (list, tuple)):
                prior.update(key for key in restored if isinstance(key, str))
            if self._scope == scope and self.draft is not None:
                prior.update(self.draft)
            weather = (
                coverage.weather_options() if coverage else tuple(
                    key for key, parts in SEOUL_WEATHER.items()
                    if set(parts).issubset(available)
                )
            )
            available = (
                *(key for key in available if key not in WEATHER_DATA_GROUPS or key in prior),
                *weather,
            )
            if coverage:
                automatic = (
                    *(key for key in automatic if key not in WEATHER_DATA_GROUPS),
                    *coverage.weather_options(automatic=True),
                )
        self._automatic = automatic
        try:
            training_groups(available, region)
        except ValueError:
            # 이전 형식의 알 수 없는 조합은 기존 전체 열 학습만 제공한다.
            available = ()
        changed = self._scope != scope or tuple(self.groups.options) != available
        if self._scope != scope:
            self._paused.clear()
            self._source = None
            self._missing = ()
        if isinstance(restored, SharedFeatureDraft):
            shared = restored
            restored = None
            if shared.scope == scope:
                self._paused = {item.source.algorithm: item for item in shared.paused}
                restored = shared.current
        recovery = None
        if isinstance(restored, CopiedFeatureDraft):
            if restored.source is copied_draft:
                recovery = restored
            else:
                # 장애 중 알고리즘을 바꿨다면 복귀할 때 원본 객체가 같은지 다시 확인한다.
                self._paused[restored.source.algorithm] = restored
            restored = None
        if (
            changed
            and self._scope == scope
            and restored is None
            and self.mode.value == "subset"
            and self.draft is not None
        ):
            requested = self.draft + self._missing
            restored = tuple(key for key in requested if key in available)
            if self._source:
                self._missing = tuple(key for key in requested if key not in available)
            elif restored != self.draft:
                ui.notify("선택한 월에 없는 피처를 제외했습니다.", type="warning")
        self._scope = scope
        self._updating = True
        try:
            self._set_modes()
            if self.mode.value == "original" and self._source:
                values = list(available)
            elif changed or restored is not None:
                try:
                    selected = training_groups(restored, region, available)
                except ValueError:
                    selected = None
                    ui.notify(
                        "저장된 피처를 확인할 수 없어 전체 피처로 열었습니다.",
                        type="warning",
                    )
                self.mode.set_value("all" if selected is None else "subset")
                values = list(
                    (automatic if coverage else available)
                    if selected is None
                    else selected
                )
            elif coverage and self.mode.value == "all":
                values = list(automatic)
            else:
                values = list(self.groups.value or [])
            self._labels = DAEJEON_LABELS if region == DAEJEON else SEOUL_TRAINING_LABELS
            self.relabel(labels, available, values)
        finally:
            self._updating = False
        if recovery and not error:
            self._apply_draft(recovery)

    def _set_modes(self):
        modes = {"all": "자동 선택" if self.coverage else "전체 피처", "subset": "직접 선택"}
        if self.coverage and self._source and self._source.training_features is None:
            modes["original"] = "원본 전체 피처"
        if self.mode.value not in modes:
            self.mode.set_value("all")
        self.mode.set_options(modes)

    def relabel(self, labels, available=None, values=None):
        self._labels = self._labels | labels
        keys = self.groups.options if available is None else available
        self.groups.set_options(
            {key: self._labels.get(key, key) for key in keys},
            value=self.groups.value if values is None else values,
        )

    @property
    def draft(self) -> tuple[str, ...] | None:
        # 페이지 저장에는 직접 고른 묶음만 남긴다. 복사 원본은 같은 화면에서만 유지한다.
        if self.mode.value != "subset":
            return None
        return tuple(sorted(self.groups.value or []))

    def shared_draft(self) -> SharedFeatureDraft | None:
        if self._scope is None:
            return None
        # 임시 로컬 학습셋을 표시하면 _paused가 비워지므로 값만 따로 보관한다.
        return SharedFeatureDraft(self._scope, self.recovery_draft(), tuple(self._paused.values()))

    def recovery_draft(self) -> CopiedFeatureDraft | tuple[str, ...] | None:
        if self._source is None:
            return self.draft
        return CopiedFeatureDraft(
            self._source, self.draft, self._missing,
            automatic=self.mode.value == "all",
        )

    def _apply_source(self, source: CopiedSettings) -> None:
        # 월을 고르기 전에 모델을 불러올 수도 있다. 가용 목록이 완성된 뒤에만 복사한다.
        self._apply_draft(CopiedFeatureDraft(source, source.training_features))

    def _apply_draft(self, draft: CopiedFeatureDraft) -> None:
        self._source = draft.source
        # 같은 기간에서 설정만 복사해도 해당 월에 있는 기존 기상 묶음을 복원한다.
        requested = (draft.groups or ()) + draft.missing
        options = {
            **self.groups.options,
            **{key: self._labels[key] for key in self._legacy_weather if key in requested},
        }
        self._missing = ()
        if draft.groups is None:
            # 공통 학습셋에서 원본 전체 열(None)은 기간별 자동 선택과 다르다.
            mode = "original" if self.coverage and not draft.automatic else "all"
            values = list(
                self._automatic if self.coverage and draft.automatic else options
            )
        else:
            mode = "subset"
            self._missing = tuple(k for k in requested if k not in options)
            values = [k for k in requested if k in options]
        self._updating = True
        try:
            self._set_modes()
            self.mode.set_value(mode)
            self.groups.set_options(options, value=values)
        finally:
            self._updating = False

    def restore_source(self):
        if self.restore.visible and self._source:
            self._apply_source(self._source)
            self._on_change()

    def accept_available(self):
        if self.accept.visible:
            self._missing = ()
            self._on_change()

    def selected(self, settings: TrainingSettingsState) -> tuple[str, ...] | None:
        if settings.recommendation:
            return settings.training_features
        if self.coverage and self.mode.value == "all":
            return tuple(sorted(self._automatic))
        return self.draft

    def allowed(self, settings):
        if self.error or (settings.copied_model and self._missing):
            return False
        if self.coverage:
            groups = self.selected(settings)
            if groups is not None:
                try:
                    self.coverage.check(groups)
                except ValueError:
                    return False
        return True

    def summarize(self, settings: TrainingSettingsState) -> str | None:
        locked = bool(settings.recommendation)
        source = settings.copied_model
        # 기본 설정·Optuna에서는 원본이 비활성화될 뿐, 같은 초안의 편집값은 유지한다.
        if self._source is not None and self._source is not settings.copied_draft:
            if self._source.algorithm != settings.algorithm:
                draft = self.recovery_draft()
                if isinstance(draft, CopiedFeatureDraft):
                    self._paused[self._source.algorithm] = draft
            self._source = None
            self._missing = ()
            self._updating = True
            try:
                self._set_modes()
            finally:
                self._updating = False
        if source is not None and self._source is None and not self.error:
            draft = self._paused.pop(settings.algorithm, None)
            # 같은 모델도 다시 복사하면 새 초안이다. 복귀 시에는 현재 기간으로 누락을 다시 판정한다.
            if draft is not None and draft.source is source:
                self._apply_draft(draft)
            else:
                self._apply_source(source)
        missing = self._missing if source and not self.error else ()
        edited = source is not None and (
            self.draft != source.training_features
            or (self.coverage is not None and self.mode.value == "all")
        )
        self.restore.set_visibility(edited and not missing and not self.error)
        self.accept.set_visibility(bool(missing))
        groups = self.selected(settings)
        self.card.set_visibility(
            bool(self.groups.options or self.error or self.coverage or (self._scope and self._scope[2]))
        )
        self.mode.set_visibility(not locked and bool(self.groups.options or self.coverage))
        self.groups.set_visibility(not locked and self.mode.value == "subset")
        summary = "원본 전체 피처" if self.mode.value == "original" and not locked else None
        if groups is not None:
            names = " + ".join(self._labels.get(key, key) for key in groups)
            summary = (
                f"{len(groups) + 1}개 · 기본 + {names}" if names else "필수 입력만"
            )
        if locked:
            hint = f"불러온 설정의 피처를 유지합니다. {summary or '전체 피처'}"
        elif source and edited:
            hint = "피처를 변경했습니다. 새 학습에만 적용됩니다."
        elif source and groups is not None:
            hint = "원본 모델의 피처를 불러왔습니다. 새 학습에 사용할 피처를 변경할 수 있습니다."
        elif self.mode.value == "original":
            hint = "원본처럼 결측 열을 포함한 전체 피처를 사용합니다. 자동 선택은 기간별 보유율을 적용합니다."
        elif groups is None:
            hint = "선택한 월별 학습셋의 모든 입력을 사용합니다. 다시 생성하지 않고 일부만 선택할 수 있습니다."
        else:
            hint = "대여소 식별자 등 필수 입력은 유지됩니다. 선택을 모두 지우면 필수 입력만 학습합니다."
        if self.error:
            hint = ""
        elif missing:
            self.card.set_visibility(True)
            names = ", ".join(self._labels.get(k, k) for k in missing)
            hint = f"선택한 학습셋에서 사용할 수 없는 피처가 있습니다. {names} · 기간을 바꾸거나 피처 선택을 확인하세요."
        elif self.coverage and not self.allowed(settings):
            hint = "저장된 피처에 학습 불가 항목이 있습니다. 기간을 확인하세요."
        elif self.coverage and not locked and self.mode.value == "all":
            hint = "학습·검증 모두 사용 가능한 묶음만 자동 선택합니다."
        if self.coverage and groups:
            covered = set(self.coverage.groups) | set(self.coverage.weather_options())
            warned = [
                self._labels.get(k, k)
                for k in groups
                if k in covered and not self.coverage.has_validation(k)
            ]
            if warned:
                hint += " 검증 자료 없음 · " + ", ".join(warned)
        if self._scope and self._scope[0] == SEOUL and groups is not None and not self.error:
            if seoul_weather_selected(groups):
                hint += " 기상 격자 번호(nx, ny)를 입력에 자동으로 포함합니다."
            elif not locked:
                hint += " 기상 피처를 선택하면 기상 격자 번호(nx, ny)도 자동으로 들어갑니다."
        self.hint.set_text(hint)
        return summary
