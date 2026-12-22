"""월별 원본과 분리해 학습에 사용할 피처 묶음만 선택한다."""

from collections.abc import Callable
from pathlib import Path

from nicegui import ui

from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.training.feature_selection import training_groups
from ai_backend.ui.training_settings_state import TrainingSettingsState


class TrainingFeaturePicker:
    def __init__(self, on_change: Callable[[], None]):
        self._scope = None
        self._updating = False
        self._labels = {}
        with ui.element("section").classes("dashboard-card") as self.card:
            with ui.row().classes("w-full items-center justify-between"):
                ui.html("<h2>학습 피처</h2>")
                self.mode = (
                    ui.toggle({"all": "전체 피처", "subset": "직접 선택"}, value="all")
                    .props("no-caps unelevated")
                    .mark("training-feature-mode")
                )
            self.hint = ui.label().classes("subtle")
            self.groups = (
                ui.select({}, multiple=True, value=[], label="학습에 사용할 피처")
                .props("outlined dense use-chips options-dense clearable")
                .classes("w-full")
                .mark("training-features")
            )

        def changed():
            if not self._updating:
                on_change()

        self.mode.on_value_change(changed)
        self.groups.on_value_change(changed)
        self.card.set_visibility(False)

    def configure(
        self,
        region: str,
        root: Path,
        profile: str | None,
        available: tuple[str, ...],
        labels: dict[str, str],
        restored: object = None,
    ) -> None:
        scope = (region, root, profile)
        try:
            training_groups(available, region)
        except ValueError:
            # 이전 형식의 알 수 없는 조합은 기존 전체 열 학습만 제공한다.
            available = ()
        changed = self._scope != scope or tuple(self.groups.options) != available
        if changed and self._scope == scope and restored is None and self.draft is not None:
            restored = tuple(key for key in self.draft if key in available)
            if restored != self.draft:
                ui.notify("선택한 월에 없는 피처를 제외했습니다.", type="warning")
        self._scope = scope
        self._updating = True
        try:
            if changed:
                try:
                    selected = training_groups(restored, region, available)
                except ValueError:
                    selected = None
                    ui.notify(
                        "저장된 피처를 확인할 수 없어 전체 피처로 열었습니다.",
                        type="warning",
                    )
                self.mode.set_value("all" if selected is None else "subset")
                values = list(available if selected is None else selected)
            else:
                values = list(self.groups.value or [])
            self._labels = DAEJEON_LABELS if region == DAEJEON else FEATURE_LABELS
            self.relabel(labels, available, values)
        finally:
            self._updating = False

    def relabel(self, labels, available=None, values=None):
        self._labels = self._labels | labels
        keys = self.groups.options if available is None else available
        self.groups.set_options(
            {key: self._labels.get(key, key) for key in keys},
            value=self.groups.value if values is None else values,
        )

    @property
    def draft(self) -> tuple[str, ...] | None:
        # None은 전체 열, 빈 튜플은 필수 열만 학습한다.
        if self.mode.value == "all" or not self.groups.options:
            return None
        return tuple(sorted(self.groups.value or []))

    def selected(self, settings: TrainingSettingsState) -> tuple[str, ...] | None:
        if settings.recommendation or settings.copied_model:
            return settings.training_features
        return self.draft

    def summarize(self, settings: TrainingSettingsState) -> str | None:
        locked = bool(settings.recommendation or settings.copied_model)
        groups = self.selected(settings)
        self.card.set_visibility(bool(self.groups.options))
        self.mode.set_visibility(not locked)
        self.groups.set_visibility(not locked and groups is not None)
        summary = None
        if groups is not None:
            names = " + ".join(self._labels.get(key, key) for key in groups)
            summary = (
                f"{len(groups) + 1}개 · 기본 + {names}" if names else "필수 입력만"
            )
        if locked:
            hint = f"불러온 설정의 피처를 유지합니다. {summary or '전체 피처'}"
        elif groups is None:
            hint = "선택한 월별 학습셋의 모든 입력을 사용합니다. 다시 생성하지 않고 일부만 선택할 수 있습니다."
        else:
            hint = "대여소 식별자 등 필수 입력은 유지됩니다. 선택을 모두 지우면 필수 입력만 학습합니다."
        self.hint.set_text(hint)
        return summary
