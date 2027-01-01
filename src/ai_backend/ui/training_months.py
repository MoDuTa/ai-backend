"""Select real monthly datasets for one Model C training run."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from nicegui import ui

from ai_backend.features import target_bundle
from ai_backend.features.daejeon_periods import check_training_periods, split
from ai_backend.features.data_versions import dataset_checksum
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.training import daejeon_policy
from ai_backend.training.model_c_data import validate_target_basis, validation_months
from ai_backend.training.seoul_weight import ESTIMATED_TARGET_BASIS
from ai_backend.training.train_model_c import Selection
from ai_backend.ui.workspace_elements import workspace_heading


@dataclass
class MonthDraft:
    """Selections belong to a single dataset location and feature combination."""

    checked: set[str] = field(default_factory=set)
    year: str | None = None
    start: str | None = None
    end: str | None = None
    policy: str | None = None
    seoul_weight: float = 1.0


def weight_slider(prefix: str, value: float = 1.0):
    """서울 학습과 워크플로우에서 동일한 눈금과 안내를 사용한다."""
    with ui.column().classes("w-full gap-1") as panel:
        caption = ui.label().classes("text-sm font-medium")
        slider = (
            ui.slider(min=0.1, max=1.0, step=0.1, value=value)
            .props('label markers aria-label="추정 0건 학습 가중치"')
            .classes("w-full max-w-xs")
            .mark(f"{prefix}-seoul-weight")
        )
        caption.bind_text_from(slider, "value", lambda v: f"추정 0건 학습 가중치 {v:.1f}")
        ui.label(
            "추정 0건이 한 칸이라도 있는 구간에만 적용합니다. "
            "실측·확인 구간은 1.0이며 검증 점수에는 가중치를 적용하지 않습니다."
        ).classes("subtle")
    return panel, slider


def study_dataset_location(
    study: dict, candidates: dict[str, dict[str, tuple[Path, Path]]]
) -> str | None:
    """Return the first location containing the exact training and validation files."""
    refs = {(ref["name"], ref["context"]): ref["sha256"] for ref in study["datasets"]}
    expected = {
        month: refs.get((f"{study['profile']}/{month}", context))
        for context in ("training", "validation")
        for month in study[f"{context}_months"]
    }
    if not expected or not all(expected.values()):
        return None
    for location, months in candidates.items():
        if not expected.keys() <= months.keys():
            continue
        try:
            selected = target_bundle.select_sources(months, expected, target_bundle.policy_for(study))
            if all(
                dataset_checksum(selected[m]) == digest for m, digest in expected.items()
            ):
                return location
        except (OSError, ValueError):
            # A Drive file can disappear between listing the catalog and reading it.
            continue
    return None


def dataset_panel(
    sources: dict[str, tuple[Path, Path]],
    *,
    draft: MonthDraft,
    region: str = SEOUL,
    on_selection: Callable[[Selection | None], None],
    profiles: dict[str, str],
    active_profile: str | None,
    on_profile_change: Callable[[str], None],
    locations: dict[str, str],
    active_location: str | None,
    on_location_change: Callable[[str], None],
) -> ui.select | None:
    months = sorted(sources)
    validation = months
    if region == DAEJEON:
        validation = [m for m in months if split(m) == "validation"]
        months = [m for m in months if split(m) == "train"]
    years = sorted({month[:4] for month in months})
    draft.checked.intersection_update(months)
    if draft.start not in validation:
        draft.start = None
    if draft.end not in validation:
        draft.end = None
    if draft.year not in years:
        draft.year = years[0] if years else None

    with ui.element("section").classes("dashboard-card"):
        with ui.element("div").classes("panel-heading"):
            workspace_heading("월별 데이터", "calendar_month")
        if region == DAEJEON:
            ui.label("대전 타슈 · 학습은 2025년 6월까지, 검증은 2025년 7~12월입니다.").classes("subtle")
            if sources and (not months or not validation):
                ui.label("이 조합에 학습 월과 검증 월이 모두 필요합니다. 다른 조합이나 위치를 선택하세요.")
        if not sources and not profiles:
            ui.label(
                "선택할 학습셋이 없습니다. 데이터 목록·생성 탭에서 월별 학습셋을 생성하거나 공유 Drive를 연결하세요."
            ).classes("subtle")
            on_selection(None)
            return None

        with ui.element("div").classes("period-form"):
            ui.select(
                locations,
                value=active_location,
                label="학습셋 위치",
                on_change=lambda e: on_location_change(e.value),
            ).props("outlined dense options-dense").classes("period-field")
            profile_picker = (
                ui.select(
                    profiles,
                    value=active_profile,
                    label="피처 조합",
                    on_change=lambda e: on_profile_change(e.value),
                )
                .props("outlined dense options-dense")
                .classes("period-field")
            )

        if not sources:
            ui.label("학습할 피처 조합을 선택하세요.").classes("subtle")
            on_selection(None)
            return profile_picker

        ui.label("학습 월").classes("font-semibold")
        year_bar = ui.row().classes("items-center gap-2")
        month_box = ui.element("div").classes("training-month-grid")
        with ui.row().classes("items-center gap-2"):
            ui.button("연도 전체 선택", on_click=lambda: select_year(True)).props(
                "flat dense no-caps"
            )
            ui.button("연도 선택 해제", on_click=lambda: select_year(False)).props(
                "flat dense no-caps"
            )
        with ui.element("div").classes("period-form"):
            start = (
                ui.select(validation, value=draft.start, label="검증 시작 월")
                .props("outlined dense options-dense")
                .classes("period-field")
            )
            end = (
                ui.select(validation, value=draft.end, label="검증 종료 월")
                .props("outlined dense options-dense")
                .classes("period-field")
            )
        split_targets = (active_profile or "").startswith(target_bundle.PREFIX)
        picker = None
        if split_targets:
            if draft.policy not in target_bundle.policies(region):
                draft.policy = target_bundle.policies(region)[0]
            if region == DAEJEON:
                picker = ui.radio(daejeon_policy.TITLES, value=draft.policy).props("dense").mark("training-target-policy")
            else:
                picker = ui.checkbox("정답에 추정 0건 포함", value=draft.policy == "T02").mark("training-estimated")
            detail = ui.label().classes("subtle").mark("training-target-samples")
            warning = ui.label().classes("text-warning")
        if region == SEOUL:
            panel, slider = weight_slider("training", draft.seoul_weight)
            panel.set_visibility(False)
        summary = ui.label().classes("subtle").props('aria-live="polite"')

    selection = None

    def adjust_weight() -> None:
        # 가중치만 바뀌면 월별 파일을 다시 읽거나 선택한 피처를 초기화하지 않는다.
        nonlocal selection
        if not panel.visible:
            return
        draft.seoul_weight = slider.value
        if selection is not None:
            selection = replace(selection, seoul_weight=slider.value)
            on_selection(selection)

    def summarize() -> None:
        nonlocal selection
        estimated = False
        draft.start, draft.end = start.value, end.value
        if picker is not None:
            draft.policy = picker.value if region == DAEJEON else ("T02" if picker.value else "T01")
            detail.set_text("")
            warning.set_text("")
        chosen = tuple(sorted(draft.checked))
        selection = None
        if not chosen:
            message = "학습할 월을 선택하세요."
        elif not draft.start or not draft.end:
            message = "검증 기간을 선택하세요."
        else:
            try:
                valid = validation_months(chosen, draft.start, draft.end, set(sources))
                if region == DAEJEON:
                    check_training_periods(chosen, valid)
                policy = draft.policy if split_targets else None
                if split_targets:
                    text, unavailable = target_bundle.period_summary(sources[chosen[0]][0].parent.parent, chosen, valid, policy)
                    detail.set_text(text)
                    if unavailable:
                        warning.set_text(("B·C" if region == DAEJEON else "T02") + " 준비 불가 · " + unavailable)
                    if region == DAEJEON:
                        options = {k: v for k, v in daejeon_policy.TITLES.items()
                                   if not unavailable or k in ("A", policy)}
                        if options != picker.options:
                            picker.set_options(options)
                    else:
                        picker.set_enabled(not unavailable or policy == "T02")
                    if unavailable and policy in ("B", "C", "T02"):
                        raise ValueError("선택한 정답이 모든 월에 준비되어야 합니다.")
                basis = validate_target_basis(sources, (*chosen, *valid), policy)
                estimated = region == SEOUL and basis == ESTIMATED_TARGET_BASIS
                if region == DAEJEON:
                    daejeon_policy.metadata(basis)
            except (ValueError, OSError, KeyError) as exc:
                message = str(exc)
            else:
                message = f"학습 {len(chosen)}개월 · 검증 {len(valid)}개월"
                if region == DAEJEON:
                    message += f" · 정답 정책 {daejeon_policy.label(basis)}"
                if active_profile:
                    selection = Selection(
                        active_profile, chosen, draft.start, draft.end, policy=policy,
                        seoul_weight=draft.seoul_weight if estimated else 1.0,
                    )
        if region == SEOUL:
            panel.set_visibility(draft.policy == "T02" if split_targets else estimated)
        summary.set_text(message)
        on_selection(selection)

    def choose_month(month: str, checked: bool) -> None:
        if checked:
            draft.checked.add(month)
        else:
            draft.checked.discard(month)
        render_years()
        summarize()

    def select_year(checked: bool) -> None:
        visible = [month for month in months if month[:4] == draft.year]
        if checked:
            draft.checked.update(visible)
        else:
            draft.checked.difference_update(visible)
        render_grid()
        render_years()
        summarize()

    def switch_year(year: str) -> None:
        draft.year = year
        render_grid()
        render_years()

    def render_years() -> None:
        year_bar.clear()
        with year_bar:
            for year in years:
                total = sum(m[:4] == year for m in months)
                count = sum(m[:4] == year for m in draft.checked)
                active = year == draft.year
                ui.button(
                    f"{year}년 · {count}/{total}",
                    on_click=lambda _, y=year: switch_year(y),
                ).props(
                    f'{"unelevated" if active else "outline"} dense no-caps aria-pressed="{str(active).lower()}"'
                ).mark(f"year-{year}")

    def render_grid() -> None:
        month_box.clear()
        with month_box:
            for month in months:
                if month[:4] != draft.year:
                    continue
                with ui.element("div").classes("training-month"):
                    ui.checkbox(
                        month,
                        value=month in draft.checked,
                        on_change=lambda e, m=month: choose_month(m, e.value),
                    ).props("dense")
                    if draft.start and draft.end and draft.start <= month <= draft.end:
                        ui.label("검증").classes("training-validation-month")

    def change_period() -> None:
        summarize()
        render_grid()

    if region == SEOUL:
        slider.on_value_change(adjust_weight)
    if picker is not None:
        picker.on_value_change(summarize)
    start.on_value_change(change_period)
    end.on_value_change(change_period)
    render_years()
    render_grid()
    summarize()
    return profile_picker
