"""Manage monthly datasets, model training and evaluation in the local dashboard."""

import argparse
import json
from asyncio import Task, shield
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path

import psutil
from nicegui import run, ui

from ai_backend.core import settings as storage_settings
from ai_backend.features import local_data
from ai_backend.features.custom_features import custom_labels
from ai_backend.features.dataset_catalog import (
    output_profiles,
    profile_groups,
    profile_label,
    shared_training_dir,
)
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.regions import (
    DAEJEON,
    REGION_LABELS,
    SEOUL,
    platform_region_options,
    regional_output,
)
from ai_backend.features.registry import DAEJEON_LABELS
from ai_backend.features.target_bundle import policy_for
from ai_backend.flows.workflow_state import DEFAULT_WORKFLOWS_DIR, month_range
from ai_backend.rebalancing.regions import supported as rl_supported
from ai_backend.scratch import scratch_status
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.period_evidence import optuna_period_evidence
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.resource_estimate import EstimateInput
from ai_backend.training.run_history import (
    RUN_DESCRIPTION_LIMIT,
    Operator,
    local_tracking_dir,
)
from ai_backend.training.seoul_weight import (
    ESTIMATED_TARGET_BASIS,
    WEIGHTS,
    saved_weight,
)
from ai_backend.training.train_model_c import (
    DEFAULT_MODELS_DIR,
    Selection,
    train_model_c,
)
from ai_backend.training.training_settings import RUN_TITLE_LIMIT
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.ui.collection_workspace import collection_workspace
from ai_backend.ui.connection import RECONNECT_SECONDS, logger, watch_connection
from ai_backend.ui.data_workspace import dataset_workspace
from ai_backend.ui.horizon_picker import DEFAULT_UI_MINUTES, horizon_options
from ai_backend.ui.model_c_results import progress_panel, training_failure_history
from ai_backend.ui.model_validation import validation_workspace
from ai_backend.ui.regional_map import MAPS
from ai_backend.ui.resource_preview import ResourcePreview
from ai_backend.ui.rl_workspace import rl_workspace
from ai_backend.ui.simulation_workspace import simulation_workspace
from ai_backend.ui.tab_state import TabState
from ai_backend.ui.training_features import SharedFeatureDraft, TrainingFeaturePicker
from ai_backend.ui.training_job import JOB_BUSY_MESSAGE, TrainingJob, TrainingStatus
from ai_backend.ui.training_months import (
    MonthDraft,
    dataset_panel,
    study_dataset_location,
)
from ai_backend.ui.training_settings_form import (
    ALGORITHM_LABELS,
    MODE_LABELS,
    training_settings_form,
)
from ai_backend.ui.training_settings_state import TrainingSettingsState
from ai_backend.ui.tuning_workspace import TuningWorkspace
from ai_backend.ui.workflow_workspace import workflow_workspace

TITLE = "모두타 학습 관리"
PRIMARY = "#087765"
STYLE = """
<style>
    :root { --ink: #142837; --muted: #5b6d7b; --line: #e2ebee; --mint: #e8f6f1; }
    body { background: #eff4f5; color: var(--ink); font-family: 'Noto Sans KR', 'Malgun Gothic', sans-serif; }
    .nicegui-content { padding: 0; gap: 0; }
    .dashboard-header {
        display: flex; gap: 16px; align-items: center; justify-content: space-between;
        width: 100%; padding: 16px clamp(14px, 3vw, 38px);
        background: #fff; border-bottom: 1px solid var(--line);
    }
    .dashboard-brand, .dashboard-actions, .panel-heading {
        display: flex; gap: 10px; align-items: center;
    }
    .dashboard-brand, .dashboard-actions { flex-wrap: wrap; }
    .dashboard-brand h1 {
        margin: 0; font-size: clamp(1.05rem, 2vw, 1.45rem); font-weight: 750;
        line-height: 1.3; letter-spacing: -.035em;
    }
    .brand-mark, .step-icon {
        background: var(--mint); color: #087765; display: inline-flex;
        align-items: center; justify-content: center; border-radius: 10px;
    }
    .brand-mark { width: 38px; height: 38px; }
    .dashboard-card {
        min-width: 0; background: #fff; border: 1px solid #dfe8eb; border-radius: 16px;
        padding: clamp(14px, 1.6vw, 23px); box-shadow: 0 3px 18px #153a4510;
        display: flex; flex-direction: column; gap: 17px;
    }
    .panel-heading { justify-content: space-between; min-height: 32px; }
    .panel-heading h2 {
        margin: 0; font-size: 1.3rem; font-weight: 700;
        line-height: 1.35; letter-spacing: -.04em;
    }
    .subtle { color: var(--muted); font-size: .83rem; }
    .period-form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .period-field { width: 100%; min-width: 0; }
    .steps { display: flex; flex-direction: column; }
    .step-row {
        width: 100%; display: flex; flex-wrap: nowrap; align-items: center; gap: 10px;
        min-height: 62px; border-top: 1px solid var(--line);
    }
    .step-row:last-child { border-bottom: 1px solid var(--line); }
    .step-icon { width: 35px; height: 35px; flex: 0 0 35px; }
    .step-name { flex: 1; min-width: 0; font-weight: 650; }
    .training-state { background: #f3f8f7; border-radius: 10px; padding: 12px; }
    .metrics-row {
        display: grid; grid-template-columns: minmax(0, 1.1fr) repeat(2, minmax(0, 1fr));
        align-items: center; gap: 8px; padding: 8px 0; border-top: 1px solid var(--line);
    }
    .metrics-value { font-weight: 700; color: #09665b; }
    .dashboard-tabs { background: #fff; border-bottom: 1px solid var(--line); }
    .dashboard-panels, .dashboard-panels .q-tab-panel { background: transparent; padding: 0; }
    .catalog-layout {
        width: 100%; max-width: 1580px; margin: 0 auto; display: grid;
        padding: clamp(12px, 2.6vw, 34px); gap: 20px;
        grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr); align-items: start;
    }
    .validation-layout { grid-template-columns: minmax(220px, .8fr) minmax(0, 1.55fr); }
    .training-layout { max-width: 1360px; grid-template-columns: minmax(0, 2fr) minmax(290px, 1fr); }
    /* This tab scrolls with the page. Quasar's inner scroll container otherwise traps sticky positioning. */
    @media (min-width: 851px) {
        .dashboard-panels > .q-panel:has(.training-layout) { overflow: visible; }
    }
    .training-column { display: grid; grid-template-columns: minmax(0, 1fr); min-width: 0; gap: 18px; }
    .training-aside { position: sticky; top: 16px; align-self: start; max-height: calc(100vh - 32px); overflow-y: auto; }
    .training-results { grid-column: 1; }
    .training-month-grid, .training-target-grid {
        display: grid; gap: 8px; grid-template-columns: repeat(auto-fit, minmax(min(132px, 100%), 1fr));
    }
    .training-month, .training-target {
        display: flex; align-items: center; justify-content: space-between; gap: 4px;
        border: 1px solid var(--line); border-radius: 8px; padding: 8px;
    }
    .training-target { flex-direction: column; align-items: start; }
    .training-validation-month { color: #07594b; font-size: .76rem; }
    .training-summary-line { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
    .training-summary-line > :last-child { text-align: right; overflow-wrap: anywhere; }
    .training-config-json { max-height: 200px; overflow: auto; white-space: pre-wrap; font: .8rem monospace; }
    @media (max-width: 850px) { .training-aside { position: static; max-height: none; } }
    .catalog-title h2 { margin: 0; font-size: 1.28rem; font-weight: 700; letter-spacing: -.04em; }
    .catalog-list { border: 1px solid var(--line); border-radius: 11px; overflow: hidden; }
    .catalog-list-row {
        width: 100%; display: grid; grid-template-columns: minmax(0, 1.5fr) 3.2rem minmax(0, 1.2fr) 2.4rem;
        align-items: center; gap: 6px; min-height: 44px; padding: 4px 10px;
    }
    .catalog-list-row + .catalog-list-row, .preview-row { border-top: 1px solid var(--line); }
    .catalog-list-head { background: #f4f7f8; font-weight: 650; }
    .preview-row {
        width: 100%; display: grid; grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr);
        gap: 10px; padding: 8px 0; font-size: .85rem;
    }
    @media (max-width: 1000px) {
        .comparison-card { grid-column: 1 / -1; }
    }
    @media (max-width: 850px) {
        .catalog-layout { grid-template-columns: minmax(0, 1fr); }
    }
    @media (max-width: 610px) {
        .dashboard-header { flex-wrap: wrap; }
    }
</style>
"""


async def _checked_study_location(study, candidates, selection_state) -> str:
    # 헤더의 예측 시간은 체크섬 조회 중에도 바뀔 수 있다. 다른 목록에 이전 결과를 적용하지 않는다.
    before = selection_state()
    if study.get("max_minutes", 60) != before[0]:
        raise ValueError("상단에서 Study와 같은 최대 예측 시간을 선택하세요.")
    path = await run.io_bound(study_dataset_location, study, candidates)
    if before != selection_state():
        raise ValueError(
            "조회 중 예측 시간이나 학습셋 목록이 변경되었습니다. 다시 선택하세요."
        )
    if path is None:
        raise ValueError(
            "Study에 기록된 모든 학습·검증 월의 데이터 버전(SHA-256)과 일치하는 "
            "학습셋을 찾지 못했습니다. Drive 동기화 후 학습셋을 새로고침하세요."
        )
    return path


def dashboard(
    drive: Path | None,
    output_dir: Path,
    models_dir: Path,
    workflow_dir: Path = DEFAULT_WORKFLOWS_DIR,
    tuning_dir: Path = storage_settings.OPTUNA,
    *,
    training_job: TrainingJob | None = None,
    state: TabState | None = None,
) -> None:
    training_job = training_job if training_job is not None else TrainingJob()
    watch_connection()
    ui.colors(primary=PRIMARY)
    ui.add_head_html(STYLE)
    configured = str(drive or "")
    if state and state.string("configured") != configured:
        state.values.clear()
    initial_status = training_job.status
    running_region = initial_status.region if initial_status and initial_status.running else None
    # 실행 화면은 임시로 열고, 저장한 지역의 제목·설정·월 선택은 그대로 둔다.
    saved_draft = None
    if state and running_region and state.string("region", running_region) != running_region:
        saved_draft = state.values
        view = saved_draft.get("running_view")
        state = copy(state)
        if isinstance(view, dict) and view.get("region") == running_region:
            state.values = view
        else:
            state.values = {
                key: saved_draft[key] for key in ("drive", "max_minutes", "tab") if key in saved_draft
            }
            state.values["region"] = running_region
    if state and isinstance(state.values.get("drive"), str):
        drive = Path(state.string("drive")) if state.string("drive") else None
    source_root = drive
    initial_horizon = PredictionHorizon(
        state.horizon_minutes() if state else DEFAULT_UI_MINUTES
    )
    selected_dataset_root = initial_horizon.dataset_root(output_dir.resolve())
    selection: Selection | None = None
    selected_profile: str | None = None
    display_profile = "미선택"
    profile_picker: ui.select | None = None
    label_request = 0
    dataset_sources: dict[str, dict[str, dict[str, tuple[Path, Path]]]] = {}
    month_draft = MonthDraft()
    group_count = 1
    active_region = SEOUL
    # 첫 Drive 조회 전에는 서울 패널이 보이지만 설정은 저장했던 지역에 속한다.
    settings_region = state.string("region", SEOUL) if state else SEOUL
    # 초기 서울 목록이 먼저 그려져도 저장한 지역의 첫 조회에서만 초안을 소비한다.
    restore_region = settings_region if state else None
    pending_shared: tuple[Path, str, MonthDraft, object] | None = None

    def saved_months(tab: TabState) -> MonthDraft:
        weight = tab.values.get("seoul_weight")
        return MonthDraft(
            set(tab.months("checked")),
            tab.string("year"),
            tab.string("start"),
            tab.string("end"), tab.string("target_choice"),
            weight if type(weight) in (int, float) and weight in WEIGHTS else 1.0,
        )

    def shared_selection():
        if month_draft.checked or month_draft.start or month_draft.end:
            return None  # 장애 중 선택한 로컬 월을 우선한다.
        return pending_shared

    try:
        settings = TrainingSettingsState.from_tab(state.values if state else {})
    except (TypeError, ValueError, OverflowError):
        logger.warning("학습 설정 복원 실패")
        settings = TrainingSettingsState()
        ui.notify(
            "저장한 학습 설정이 유효하지 않아 기본값으로 열었습니다.", type="warning"
        )
    settings.model_count = initial_horizon.model_count
    if state and state.values.get("reload_model"):
        ui.notify("저장 모델 설정은 성능 검증에서 다시 불러와 주세요.", type="warning")
    if state and state.values.get("reload_trial"):
        ui.notify("추천 설정은 원본 Study에서 Trial을 다시 선택하세요.", type="warning")
    busy = False
    displayed_job_busy = False
    submitted_training: Task[None] | None = None
    operator = Operator.configured()
    tracking_dir = local_tracking_dir()

    def read_training_labels(root: Path | None, region: str) -> dict[str, str]:
        labels = custom_labels(root, region=region)
        defaults = DAEJEON_LABELS if region == DAEJEON else {}
        try:
            return defaults | read_catalog(root, region).labels() | labels
        except (OSError, ValueError):
            return defaults | labels

    def apply_training_labels(labels: dict[str, str]) -> None:
        nonlocal display_profile
        if profile_picker is None or selected_profile is None:
            return
        if active_region == DAEJEON:
            labels = DAEJEON_LABELS | labels
        # 이름만 바뀌면 기존 학습 월과 검증 기간을 선택한 상태로 유지한다.
        profiles = dataset_sources.get(str(selected_dataset_root), {})
        names = {
            key: profile_label(key, labels, region=active_region, months=profiles.get(key))
            for key in profile_picker.options
        }
        feature_picker.relabel(labels)
        if names != profile_picker.options:
            profile_picker.set_options(names, value=selected_profile)
            display_profile = names[selected_profile]

    def select_region() -> None:
        # 최초 조회나 Drive 장애로 인한 자동 변경은 기존 초안을 폐기하지 않는다.
        nonlocal saved_draft
        saved_draft = None

    def update_policy_tabs(region: str) -> None:
        # 지도학습, 정책 학습용 입력, 지도 재생은 지역별로 준비 시점이 다르다.
        rl_tab.set_enabled(rl_supported(region))
        simulation_tab.set_enabled(region in MAPS)
        if not tab_supported(tabs.value):
            tabs.set_value("catalog")

    def tab_supported(name: str) -> bool:
        if name == "rl":
            return rl_tab.enabled
        if name == "simulation":
            return simulation_tab.enabled
        return True

    def set_source(
        root: Path | None, region: str, labels: dict[str, str] | None
    ) -> None:
        nonlocal active_region, settings, selected_profile, month_draft, selection, tuning_view
        nonlocal source_root, label_request, pending_shared, settings_region, restore_region
        if root is None and labels is not None:
            current = catalog_snapshot()
            horizon = PredictionHorizon(minutes.value)
            if current is not None and current.get("drive") == "":
                pending_shared = None  # 사용자가 직접 연결 해제
            elif (
                source_root
                and selected_profile
                and selected_dataset_root != regional_output(horizon.dataset_root(output_dir.resolve()), active_region)
            ):
                pending_shared = (
                    selected_dataset_root, selected_profile, month_draft,
                    feature_picker.shared_draft(),
                )
            elif source_root and state and current is None:
                # 장애 중 페이지까지 다시 열면 공유 목록이 처음부터 비어 있을 수 있다.
                path = horizon.dataset_root(shared_training_dir(source_root, region).resolve())
                if state.string("location") == str(path) and state.string("profile"):
                    pending_shared = (
                        path,
                        state.string("profile"),
                        saved_months(state),
                        state.values.get("training_features"),
                    )
        label_request += 1
        switched = region != active_region
        changed = root != source_root or switched
        source_root = root
        if region != settings_region:
            restore_region = None
            settings_region = region
            settings = TrainingSettingsState()
            settings.model_count = PredictionHorizon(minutes.value).model_count
            settings_panel.refresh()
            run_title.set_value("")
            run_description.set_value("")
        if switched:
            pending_shared = None
            tuning_view.show(False)
            active_region = region
            tuning_view = tuning_views[region]
            selection = selected_profile = None
            month_draft = MonthDraft()
            for key, panel in result_panels.items():
                panel.set_visibility(key == region)
            if tabs.value == "training":
                ui.timer(0, failure_refreshers[region], once=True)
        if changed:
            reset_simulation()
            for view in tuning_views.values():
                view.drive_changed()
            training_datasets.refresh(None, None)
        elif labels is not None:
            apply_training_labels(labels)
        if not busy:
            update_summary()
        update_policy_tabs(region)
        if tabs.value == "simulation":
            enter_simulation(region)
        if tabs.value == "rl" and changed:
            ui.timer(0, refresh_rl, once=True)
        for area, panel in workflow_panels.items():
            panel.set_visibility(area == region)
        if tabs.value == "workflow" and labels is not None:
            ui.timer(0, workflow_refreshers[region], once=True)
        for area, panel in validation_panels.items():
            panel.set_visibility(area == region)
        if tabs.value == "validation" and labels is not None:
            ui.timer(0, validation_refreshers[region], once=True)

    def set_selection(value: Selection | None) -> None:
        nonlocal selection
        selection = replace(value, max_minutes=minutes.value) if value else None
        if not busy:
            update_summary()

    with ui.element("header").classes("dashboard-header"):
        with ui.element("div").classes("dashboard-brand"):
            with ui.element("div").classes("brand-mark"):
                ui.icon("pedal_bike", size="25px")
            ui.html(f"<h1>{TITLE}</h1>")
        with ui.element("div").classes("dashboard-actions"):
            ui.label("모델 C").classes("subtle")
            # 재접속하면 진행 중인 지역으로 열고, Drive 조회 시 실제 지역 목록을 확인한다.
            initial_region = running_region or SEOUL
            minutes = (
                ui.select(
                    horizon_options(),
                    value=initial_horizon.max_minutes,
                    label="최대 예측 시간",
                )
                .props("outlined dense")
                .classes("w-44")
                .mark("training-horizon")
            )
            region_field = (
                ui.select(
                    platform_region_options(),
                    value=initial_region,
                    label="지역",
                )
                .props("outlined dense options-dense")
                .classes("w-40")
            )
    with (
        ui.tabs()
        .props("align=left no-caps")
        .classes("w-full dashboard-tabs px-4") as tabs
    ):
        catalog_tab = ui.tab("catalog", label="데이터 목록·생성", icon="folder_open")
        training_tab = ui.tab("training", label="학습", icon="model_training")
        validation_tab = ui.tab("validation", label="성능 검증", icon="analytics")
        workflow_tab = ui.tab("workflow", label="워크플로우", icon="account_tree")
        collection_tab = ui.tab("collection", label="자동 수집 현황", icon="sensors")
        rl_tab = ui.tab("rl", label="강화학습", icon="psychology")
        simulation_tab = ui.tab("simulation", label="시뮬레이션", icon="map")

    def training_locations(region, horizon):
        local = regional_output(horizon.dataset_root(output_dir.resolve()), region)
        shared = (
            horizon.dataset_root(shared_training_dir(source_root,region).resolve())
            if source_root
            else None
        )
        locations = {}
        missing: dict[Path, frozenset[str]] = {}
        if local != shared and (local_profiles := output_profiles(
            local, region=region, missing_groups=missing
        )):
            locations[str(local)] = ("설정 학습셋 폴더", local_profiles)
        if shared and (shared_profiles := output_profiles(
            shared, shared=True, region=region, missing_groups=missing
        )):
            locations[str(shared)] = ("공유 Drive 학습셋", shared_profiles)
        return local, shared, locations, missing

    @ui.refreshable
    def training_datasets(
        profile: str | None = None,
        location: str | None = None,
        restored_months: MonthDraft | None = None,
    ) -> None:
        nonlocal \
            selected_dataset_root, \
            selected_profile, \
            display_profile, \
            month_draft, \
            group_count
        nonlocal profile_picker, label_request, pending_shared, restore_region
        label_request += 1
        region = active_region
        horizon = PredictionHorizon(minutes.value)
        local, shared, locations, missing = training_locations(region, horizon)
        dataset_sources.clear()
        dataset_sources.update(
            (path, groups) for path, (_, groups) in locations.items()
        )
        restored_features = None
        missing_profile = False
        if state and restore_region == region and profile is None:
            restore_region = None
            path, key = state.string("location"), state.string("profile")
            if key in dataset_sources.get(path, {}):
                location, profile = path, key
                restored_months = saved_months(state)
                restored_features = state.values.get("training_features")
            elif key and state.string("target_choice") and not pending_shared:
                missing_profile = True
                location = path
        if shared is not None and pending_shared:
            if saved := shared_selection():
                path, key, draft, features = saved
                if path == shared and key in dataset_sources.get(str(shared), {}):
                    location, profile, restored_months = str(shared), key, draft
                    restored_features = features
                elif path == shared and draft.policy:
                    missing_profile = True
            pending_shared = None
        if location is None and local_data.local_profile(profile):
            # 직전에 공유본을 보던 중이어도 새 고도 학습셋은 로컬 목록에서 선택한다.
            location = str(local)
        location = location or str(selected_dataset_root)
        if location not in locations:
            location = next(iter(locations), None)
        _, profiles = locations[location] if location else ("", {})
        profile = profile or selected_profile
        if missing_profile or (
            profile not in profiles and restored_months is not None and restored_months.policy
        ):
            # 다른 판본을 자동 선택하지 않고 위치와 조합부터 다시 고르게 한다.
            profile = None
            restored_months = MonthDraft()
            restored_features = None
            ui.notify("저장된 공통 학습셋이 사라졌습니다. 학습셋과 기간을 다시 선택하세요.", type="warning")
        elif profile not in profiles:
            profile = next(iter(profiles), None)
        root = Path(location) if location else local
        if restored_months is not None:
            month_draft = restored_months
        elif (root, profile) != (selected_dataset_root, selected_profile):
            month_draft = MonthDraft()
        selected_dataset_root, selected_profile = root, profile
        labels = read_training_labels(source_root, region) if profiles else {}
        profile_names = {
            key: profile_label(key, labels, region=region, months=months)
            for key, months in profiles.items()
        }
        sources = profiles.get(profile, {})
        groups = profile_groups(profile or "legacy", sources)
        display_profile = profile_names.get(profile, "미선택")
        previous_groups = None

        def choose_months(value: Selection | None) -> None:
            nonlocal group_count, restored_features, previous_groups, display_profile
            if active_region != region:
                return
            # 슬라이더를 움직일 때마다 Drive의 월별 피처를 다시 검사하지 않는다.
            if value and selection and replace(
                value, max_minutes=minutes.value, seoul_weight=selection.seoul_weight
            ) == selection and value.seoul_weight != selection.seoul_weight:
                set_selection(value)
                return
            # CLI 기본 조합은 폴더 이름에 있어도 특정 월에는 강수형태 등이 빠질 수 있다.
            chosen = set(month_draft.checked)
            if month_draft.start and month_draft.end:
                chosen.update(m for m in sources if month_draft.start <= m <= month_draft.end)
            excluded = {
                key for month in chosen if month in sources
                for key in missing.get(sources[month][0], ())
            }
            available = tuple(key for key in groups if key not in excluded)
            coverage, error = None, ""
            from ai_backend.features.unified import PREFIX
            from ai_backend.training.feature_coverage import period_report
            if profile and profile.startswith(PREFIX):
                available = ()
                if value:
                    try:
                        coverage = period_report(root / profile, value.training,
                            month_range(value.validation_start, value.validation_end, "검증"), value.policy)
                        available = coverage.selectable
                    except ValueError as exc:
                        error = str(exc)
                else:
                    error = "학습·검증 기간을 선택하면 피처 보유율을 확인할 수 있습니다."
            if previous_groups != available or coverage or error or feature_picker.error or feature_picker.coverage:
                previous_groups = available
                group_count = 1 + len(available)
                feature_picker.configure(
                    region, root, profile, available, labels, restored_features, coverage, error,
                    copied_draft=settings.copied_draft,
                )
                if not error:
                    restored_features = None
                display_profile = profile_names.get(profile, "미선택")
                if available != groups and not (coverage or error):
                    display_profile = " + ".join(
                        feature_picker.groups.options.get(key, key) for key in available
                    ) or "기본 피처"
            set_selection(value)

        profile_picker = dataset_panel(
            profiles.get(profile, {}),
            draft=month_draft,
            region=region,
            profiles=profile_names,
            active_profile=profile,
            on_profile_change=lambda chosen: training_datasets.refresh(
                chosen, location
            ),
            locations={path: label for path, (label, _) in locations.items()},
            active_location=location,
            on_location_change=lambda path: training_datasets.refresh(profile, path),
            on_selection=choose_months,
        )

    def restore_policy_inputs(info: dict) -> bool:
        """단일 정답 T02도 가중치가 생략된 기존 모델과 Trial은 1.0으로 복원한다."""
        choice = policy_for(info)
        if choice is None and info.get("target_basis") != ESTIMATED_TARGET_BASIS:
            return True
        horizon = PredictionHorizon(info.get("max_minutes", 60))
        profile = info["profile"]
        # 예측 시간 변경 후 화면 갱신은 비동기이므로 바꾸기 전에 해당 시간의 목록을 읽는다.
        _, _, locations, _ = training_locations(active_region, horizon)
        preferred = str(selected_dataset_root)
        for location in sorted(locations, key=lambda path: path != preferred):
            if profile in locations[location][1]:
                draft = replace(
                    month_draft, checked=month_draft.checked.copy(), policy=choice,
                    seoul_weight=saved_weight(info),
                )
                minutes.set_value(horizon.max_minutes)
                training_datasets.refresh(profile, location, draft)
                return True
        ui.notify("저장된 정답 정책의 공통 학습셋을 찾을 수 없습니다. 학습셋을 새로고침하세요.", type="warning")
        return False

    def apply_model_settings(item) -> None:
        if busy or training_job.occupied:
            ui.notify("진행 중인 작업이 끝난 뒤 설정을 불러오세요.", type="warning")
            return
        # 지역을 전환하는 동안 이전 검증 패널에서 늦게 도착한 클릭도 차단한다.
        if item.region != active_region or region_field.value != active_region:
            ui.notify("현재 선택한 지역의 모델만 불러올 수 있습니다.", type="warning")
            return
        try:
            if not restore_policy_inputs(item.manifest):
                return
            settings.load_model(item)
        except (KeyError, TypeError, ValueError):
            ui.notify(
                "저장 설정이 현재 지원하는 항목과 일치하지 않습니다.", type="warning"
            )
            return
        tabs.set_value("training")
        redraw_settings()
        ui.notify("사용자 정의에 설정을 복사했습니다. 데이터와 예측 시간을 확인하세요.")

    def apply_trial(report: dict, trial: dict) -> None:
        if busy or region_field.value != active_region or report.get("region") != active_region:
            return
        try:
            tuning_view.context.check(report)
            if not restore_policy_inputs(report):
                return
            settings.load_trial(
                report["algorithm"], trial["training_settings"], source=(report, trial)
            )
        except (KeyError, ValueError) as exc:
            ui.notify(f"추천 설정을 불러올 수 없습니다. {exc}", type="warning")
            return
        minutes.set_value(report.get("max_minutes", 60))
        selection_metric.set_value(report["selection_metric"])
        redraw_settings()
        ui.run_javascript(
            f"getHtmlElement({controls.id})?.querySelector('.model-settings')?.scrollIntoView()"
        )
        ui.notify(f"Trial {trial['number']} 설정을 사용자 정의 학습에 불러왔습니다.")

    async def open_model_study(origin: dict) -> None:
        if busy:
            ui.notify("학습이 끝나면 원본 Study를 열 수 있습니다.", type="warning")
            return
        if (source_root is None or region_field.value != active_region
                or origin.get("region",SEOUL) != active_region):
            ui.notify("모델과 같은 지역의 팀 Drive를 연결하세요.", type="warning")
            return
        if origin.get("algorithm") in ALGORITHM_LABELS:
            settings.set_algorithm(origin["algorithm"])
        settings.set_mode("optuna")
        tabs.set_value("training")
        redraw_settings()
        view = tuning_view
        await view.open_origin(origin)
        if view is not tuning_view:
            return
        ui.run_javascript(
            f"getHtmlElement({tuning_view.container.id})?.scrollIntoView()"
        )

    def matches_study_selection(study: dict) -> bool:
        return (
            selection is not None
            and selection.max_minutes == study.get("max_minutes", 60)
            and region_field.value == study["region"]
            # A location-only summary may omit the algorithm. trial_origin validates
            # the full candidate before the worker can reuse its settings.
            and settings.algorithm == study.get("algorithm", settings.algorithm)
            and feature_picker.selected(settings) == (
                tuple(study["training_features"]) if "training_features" in study else None
            )
            and selection.profile == study["profile"]
            and selection.policy == policy_for(study)
            and selection.seoul_weight == saved_weight(study)
            and list(selection.training) == study["training_months"]
            and selection.validation_start == study["validation_months"][0]
            and selection.validation_end == study["validation_months"][-1]
            and selection_metric.value == study["selection_metric"]
        )

    async def locate_study_inputs(study: dict, preferred: Path) -> str:
        tuning_view.context.check(study)
        candidates = {
            path: dataset_sources[path].get(study["profile"], {})
            for path in sorted(dataset_sources, key=lambda p: p != str(preferred))
        }
        return await _checked_study_location(
            study, candidates, lambda: (minutes.value, label_request)
        )

    async def select_study_inputs(study: dict, path: str) -> None:
        training, validation = study["training_months"], study["validation_months"]
        draft = MonthDraft(
            set(training), training[0][:4], validation[0], validation[-1], policy_for(study),
            saved_weight(study),
        )
        selection_metric.set_value(study["selection_metric"])
        # 자동 전환이 목록 번호를 갱신한 뒤부터 사용자 변경을 감지한다.
        await training_datasets.refresh(study["profile"], path, draft)

    async def restore_study_inputs() -> None:
        nonlocal busy
        recommendation = settings.recommendation
        if busy or not recommendation:
            return
        study, _ = recommendation
        drive_at_start = source_root
        preferred = (
            PredictionHorizon(minutes.value).dataset_root(shared_training_dir(source_root, active_region).resolve())
            if source_root and study.get("share_digest")
            else selected_dataset_root
        )
        busy = True
        restore_button.props("loading")
        run_button.disable()
        controls.props("inert")
        try:
            path = await locate_study_inputs(study, preferred)
            if (
                settings.recommendation is recommendation
                and source_root == drive_at_start
                and region_field.value == active_region == study["region"]
            ):
                await select_study_inputs(study, path)
                ui.notify("Study와 같은 버전의 학습셋을 선택했습니다.")
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
        finally:
            busy = False
            controls.props(remove="inert")
            restore_button.props(remove="loading")
            update_summary()

    def update_summary() -> None:
        nonlocal displayed_job_busy
        scratch_display.set_text(scratch_status())
        name = ALGORITHM_LABELS[settings.algorithm]
        algorithm_display.set_text(f"{name} · {MODE_LABELS[settings.mode]}")
        metric_display.set_text(selection_metric.value.upper())
        for label in target_algorithms:
            label.set_text(name)
        region_display.set_text(
            REGION_LABELS.get(region_field.value, str(region_field.value))
        )
        if summary := feature_picker.summarize(settings):
            profile_display.set_text(summary)
        elif selected_profile and selected_profile.startswith("features-"):
            count = group_count
            groups = display_profile if count == 1 else f"기본 + {display_profile}"
            profile_display.set_text(f"{count}개 · {groups}")
        else:
            profile_display.set_text(display_profile)
        training_display.set_text(f"{len(month_draft.checked)}개월")
        if month_draft.start and month_draft.end:
            period = f"{month_draft.start} ~ {month_draft.end}"
            if selection:
                first, last = (
                    int(m[:4]) * 12 + int(m[5:])
                    for m in (month_draft.start, month_draft.end)
                )
                period += f" ({last - first + 1}개월)"
            validation_display.set_text(period)
        else:
            validation_display.set_text("미선택")
        tuning = settings.mode == "optuna"
        copied = settings.copied_model
        drive_display.set_text(
            "로컬 Study"
            if tuning
            else (
                "로컬 모델 · Drive 게시"
                if source_root
                and not local_data.local_profile(selected_profile)
                and not (copied and copied.local_only)
                else "로컬 모델"
            )
        )
        run_button.set_text("튜닝 시작" if tuning else "학습 시작")
        run_title.set_visibility(not tuning)
        run_description.set_visibility(not tuning)
        tuning_view.show(tuning)
        training_status = training_job.status
        manual_results.set_visibility(
            not tuning or (training_status is not None and training_status.region == active_region)
        )
        displayed_job_busy = training_job.occupied
        tuning_view.update_resume_button()
        try:
            if tuning:
                trials = settings.trial_count
                settings.monitor_metric = selection_metric.value
                effective = {
                    "trials": trials,
                    "tuning_options": settings.tuning_options(selection_metric.value),
                    "search_space": settings.tuning_space().to_dict(),
                }
                planned_fits.set_text(
                    f"{trials} Trial · 최대 {trials * settings.model_count}회"
                )
            else:
                effective = settings.resolved()
        except ValueError:
            effective = None
            planned_fits.set_text("입력 확인")
        planned_row.set_visibility(tuning)
        recommendation = settings.recommendation
        preset_label.set_visibility(recommendation is not None or copied is not None)
        if copied:
            preset_label.set_text(
                f"설정 원본 · {copied.version} · 기존 검증 월 {', '.join(copied.validation_months)} 이후에 독립 테스트"
                + (
                    " · 타깃별 최적 반복 수 사용"
                    if selection and copied.compatible_rounds(
                        effective, selection, feature_picker.selected(settings), active_region
                    )
                    else " · 사용자 정의 학습" if copied.best_rounds_by_target else ""
                )
            )
        restore_button.set_visibility(recommendation is not None)
        if recommendation is not None:
            study, trial = recommendation
            same_inputs = matches_study_selection(study)
            exact_trial = same_inputs and effective == trial["training_settings"]
            preset_label.set_text(
                f"불러온 설정 · {study['study_id']} · Trial {trial['number']}"
                + (
                    " · 재학습 시 데이터 버전 확인"
                    if exact_trial
                    else f" · 사용자 정의 학습 · 튜닝 검증 월 {', '.join(study['validation_months'])}"
                )
            )
        selected_groups = feature_picker.selected(settings)
        prior_months = (
            recommendation[0]["validation_months"] if recommendation
            else copied.validation_months if copied else ()
        )
        feature_picker.show_compatibility(settings, selection, active_region, prior_months)
        estimate = None
        if selection and region_field.value == active_region:
            folder = selected_dataset_root
            if selection.profile != "legacy":
                folder = folder / selection.profile
            estimate = EstimateInput(
                folder,
                regional_output(models_dir, active_region),
                selection.training,
                month_range(selection.validation_start, selection.validation_end, "검증"),
                PredictionHorizon(selection.max_minutes),
                settings.algorithm,
                (selected_groups,), selection.policy,
                selection.seoul_weight,
            )
        resources.select(estimate)
        if selected_groups is not None and (recommendation or copied):
            preset_label.set_text(
                preset_label.text
                + " · 학습 피처 "
                + (", ".join(selected_groups) or "필수 입력만")
            )
        config_json.set_text(
            json.dumps(effective, ensure_ascii=False, indent=2)
            if effective
            else "입력한 설정을 확인하세요."
        )
        run_button.set_enabled(
            bool(
                selection
                and effective
                and feature_picker.allowed(settings)
                and not busy
                and not displayed_job_busy
                and region_field.value == active_region
            )
        )

        resume_models.set_visibility(not tuning)
        resume_models.set_enabled(run_button.enabled)

    async def resume_current(region: str) -> None:
        if region == active_region:
            await execute_training(resume=True)

    async def execute_training(
        *, resume: bool = False, restore_models: bool = False
    ) -> None:
        nonlocal busy
        if busy or region_field.value != active_region:
            return
        if training_job.occupied:
            ui.notify(JOB_BUSY_MESSAGE, type="warning")
            return
        tuning = settings.mode == "optuna"
        view = tuning_view
        saved = view.resumable_study if resume and tuning else None
        if (resume and saved is None) or (not resume and selection is None):
            return
        busy = True
        run_button.disable()
        run_title.disable()
        run_description.disable()
        action = (
            tuning_view.resume_button
            if resume
            else resume_models
            if restore_models
            else run_button
        )
        action.props("loading")
        controls.props("inert")
        try:
            if saved is not None:
                drive = source_root
                path = await locate_study_inputs(saved, selected_dataset_root)
                current = view.resumable_study
                if (
                    drive != source_root
                    or view is not tuning_view or region_field.value != view.context.region
                    or not current
                    or current["study_uuid"] != saved["study_uuid"]
                ):
                    return
                work = partial(
                    view.resume, current, Path(path), operator, tracking_dir
                )
            elif tuning:
                work = partial(
                    view.start,
                    selected_dataset_root,
                    selection,
                    settings.tuning_space(),
                    settings.trial_count,
                    selection_metric.value,
                    operator,
                    tracking_dir,
                    tuning_options=settings.tuning_options(selection_metric.value),
                    training_features=feature_picker.selected(settings),
                    expected_datasets=feature_picker.coverage.datasets if feature_picker.coverage else None,
                )
            else:
                await execute_manual(selection, settings.resolved(), restore_models)
                return
            task = training_job.start_task(
                "model-c-tuning", work, context=ui.context.client
            )
            if task is None:
                ui.notify(JOB_BUSY_MESSAGE, type="warning")
            else:
                await shield(task)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
        finally:
            busy = False
            if submitted_training is None:
                run_title.enable()
                run_description.enable()
            controls.props(remove="inert")
            action.props(remove="loading")
            update_summary()

    async def execute_manual(
        selection: Selection, effective: dict, restore_models: bool
    ) -> None:
        nonlocal submitted_training
        region = active_region
        title = run_title.value
        description = run_description.value
        dataset_root = selected_dataset_root
        drive_at_start = source_root
        algorithm = settings.algorithm
        selected_groups = feature_picker.selected(settings)
        metric = selection_metric.value
        origin = None
        copied = settings.copied_model
        study_months = copied.optuna_months if copied else ()
        evidence = copied.optuna_evidence if copied else None
        if recommendation := settings.recommendation:
            study, trial = recommendation
            study_months = tuple(study["validation_months"])
            evidence = optuna_period_evidence(study)
            if effective == trial["training_settings"] and matches_study_selection(
                study
            ):
                study_preflight.set_visibility(True)
                lookup_error = None
                try:
                    path = await locate_study_inputs(study, selected_dataset_root)
                except ValueError as exc:
                    lookup_error = str(exc)
                finally:
                    study_preflight.set_visibility(False)
                # 지역을 바꾸면 목록 버전도 변경된다. 이전 위치의 조회 결과는 오류까지 폐기한다.
                if source_root != drive_at_start or region_field.value != region or settings.recommendation is not recommendation:
                    ui.notify(
                        "데이터 위치가 변경되었습니다. 학습을 다시 시작하세요.",
                        type="warning",
                    )
                    return
                if lookup_error is not None:
                    ui.notify(lookup_error, type="warning")
                    return
                if path != str(selected_dataset_root):
                    await select_study_inputs(study, path)
                    if (
                        str(selected_dataset_root) != path
                        or not matches_study_selection(study)
                        or not feature_picker.allowed(settings)
                    ):
                        raise ValueError("Study 학습셋 전환 후 기간과 피처를 다시 확인하세요.")
                dataset_root = Path(path)
                revision = label_request
                origin = await run.io_bound(trial_origin, study, trial["number"])
                if source_root != drive_at_start or region_field.value != region or settings.recommendation is not recommendation or revision != label_request or selection.max_minutes != minutes.value:
                    ui.notify(
                        "추천 설정을 조회하는 동안 학습 조건이 변경되었습니다. 다시 시도하세요.",
                        type="warning",
                    )
                    return
        # Study가 다른 위치의 사본을 선택하면 해당 위치에서 다시 집계한 판본을 고정한다.
        pinned = feature_picker.coverage.datasets if feature_picker.coverage else None
        train = partial(
            train_model_c,
            dataset_root,
            models_dir,
            selection,
            region=region,
            algorithm=algorithm,
            settings=effective,
            selection_metric=metric,
            operator=operator,
            tracking_dir=tracking_dir,
            share_drive=drive_at_start,
            run_title=title,
            run_description=description,
            resume=restore_models,
            training_features=selected_groups,
            expected_datasets=pinned,
            tuning_origin=origin,
            tuning_validation_months=study_months,
            copied_validation_months=copied.validation_months if copied else (),
            copied_optuna_evidence=evidence if origin is None else None,
            best_rounds_by_target=(
                copied.compatible_rounds(effective, selection, selected_groups, region)
                if copied else None
            ),
            tuning_local_only=bool(
                (copied and copied.local_only)
                or (recommendation and recommendation[0].get("local_only"))
            ),
            source_study=recommendation[0] if origin is not None else None,
        )
        label = (
            f"{ALGORITHM_LABELS[algorithm]} · 최대 {selection.max_minutes}분 · 검증 {selection.validation_start}"
            f" ~ {selection.validation_end}"
        )
        submitted_training = training_job.start(
            label,
            lambda progress: train(progress=progress),
            max_minutes=selection.max_minutes,
                    region=region,
        )
        if submitted_training is None:
            ui.notify(JOB_BUSY_MESSAGE, type="warning")

    open_collection = ui.context.client.request.query_params.get("tab") == "collection"
    initial_tab = "training" if training_job.running else "catalog"
    if open_collection:
        initial_tab = "collection"
    with (
        ui.tab_panels(tabs, value=initial_tab)
        .props("keep-alive")
        .classes("w-full dashboard-panels")
    ):
        with ui.tab_panel(catalog_tab):
            catalog_snapshot = dataset_workspace(
                drive,
                output_dir,
                region_field,
                training_datasets.refresh,
                set_source,
                horizon_field=minutes,
                state=state,
                running_region=running_region,
                on_region_selected=select_region,
            )
        with (
            ui.tab_panel(training_tab).mark("training-panel"),
            ui.element("main").classes("catalog-layout training-layout"),
        ):
            controls = ui.element("div").classes("training-column")
            with ui.element("aside").classes("dashboard-card training-aside"):
                with ui.element("div").classes("panel-heading"):
                    ui.html("<h2>실행 요약</h2>")
                    ui.icon("fact_check", size="23px").classes("text-primary")

                def summary_row(label: str, value: str = "") -> ui.label:
                    with ui.element("div").classes("training-summary-line"):
                        ui.label(label).classes("subtle")
                        return ui.label(value).classes("font-medium")

                run_title = (
                    ui.input(
                        "실행 제목 (선택)", placeholder="비워두면 실행 날짜로 저장"
                    )
                    .props(f"outlined dense clearable maxlength={RUN_TITLE_LIMIT}")
                    .classes("w-full")
                    .mark("run-title")
                )
                run_description = (
                    ui.textarea(
                        "실행 설명 (선택)",
                        placeholder="실험 목적이나 지난 학습에서 바꾼 점을 적어보세요.",
                    )
                    .props(
                        f"outlined dense rows=3 counter maxlength={RUN_DESCRIPTION_LIMIT}"
                    )
                    .classes("w-full")
                    .mark("run-description")
                )
                algorithm_display = summary_row("알고리즘 · 모드")
                metric_display = summary_row("검증 지표")
                region_display = summary_row("지역")
                profile_display = summary_row("피처 그룹")
                training_display = summary_row("학습 월")
                validation_display = summary_row("검증 기간")
                summary_row("학습 모델").bind_text_from(
                    minutes,
                    "value",
                    lambda n: f"모델 C · {PredictionHorizon(n).model_count}개",
                )
                with ui.element("div").classes("training-summary-line") as planned_row:
                    ui.label("탐색 학습 횟수").classes("subtle")
                    planned_fits = ui.label().classes("font-medium")
                preset_label = (
                    ui.label().classes("subtle break-all").mark("loaded-trial")
                )
                preset_label.set_visibility(False)
                restore_button = (
                    ui.button(
                        "Study의 데이터·기간·지표 선택", on_click=restore_study_inputs
                    )
                    .props("outline dense no-caps")
                    .mark("restore-study-data")
                )
                restore_button.set_visibility(False)
                ui.separator()
                summary_row("실행자", operator.label)
                summary_row("MLflow", "로컬 추적")
                drive_display = summary_row("저장 위치")
                memory_display = summary_row("프로세스 메모리", "대기 중")
                scratch_display = summary_row("임시 디스크", scratch_status())
                resources = ResourcePreview("training-memory-estimate")
                ui.timer(
                    5,
                    lambda: (
                        scratch_display.set_text(scratch_status())
                        if busy or training_job.occupied
                        else None
                    ),
                )
                with ui.expansion("실제 적용 설정", icon="code").classes("w-full"):
                    config_json = (
                        ui.label()
                        .classes("training-config-json")
                        .mark("effective-settings")
                    )
                run_button = ui.button(
                    "학습 시작", icon="play_arrow", on_click=lambda: execute_training()
                )
                run_button.props("unelevated no-caps").disable()
                resume_models = (
                    ui.button(
                        "이어서 학습",
                        icon="restore",
                        on_click=lambda: execute_training(restore_models=True),
                    )
                    .props("outline no-caps")
                    .mark("resume-models")
                )
                resume_models.tooltip(
                    "같은 데이터와 설정에서 저장한 완료 모델을 검사하고 재사용합니다. 일치하는 모델이 없으면 처음부터 학습합니다."
                )
                study_preflight = (
                    ui.label("Study 학습셋 버전 확인 중")
                    .classes("subtle")
                    .props('role="status"')
                )
                study_preflight.set_visibility(False)

            with controls:
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("모델 학습").classes("text-2xl font-bold")
                    ui.button(
                        "학습셋 새로고침",
                        icon="refresh",
                        on_click=lambda: training_datasets.refresh(),
                    ).props("outline no-caps")
                # Build display elements before the monthly picker reports its initial selection.
                picker = ui.element("div").classes("w-full")
                feature_picker = TrainingFeaturePicker(update_summary)
                redraw_settings = None
                @ui.refreshable
                def settings_panel():
                    nonlocal redraw_settings
                    redraw_settings = training_settings_form(settings, update_summary)

                settings_panel()
                with ui.element("section").classes("dashboard-card"):
                    with ui.element("div").classes("panel-heading"):
                        ui.html("<h2>검증 기준</h2>")
                    selection_metric = (
                        ui.select(
                            {key: key.upper() for key in SELECTION_METRICS},
                            value=state.string("metric")
                            if state and state.string("metric") in SELECTION_METRICS
                            else "mae",
                            label="모델 선택 지표",
                            on_change=update_summary,
                        )
                        .props("outlined dense options-dense")
                        .classes("w-full")
                    )
                    ui.label(
                        "선택한 예측 구간별 대여·반납 점수를 각각 계산한 뒤 같은 비중으로 평균냅니다. 낮을수록 좋습니다."
                    ).classes("subtle")
                target_algorithms = []
                with ui.element("section").classes("dashboard-card"):
                    with ui.element("div").classes("panel-heading"):
                        ui.html("<h2>학습 대상</h2>")
                        ui.label().classes("subtle").bind_text_from(
                            minutes,
                            "value",
                            lambda n: (
                                f"한 번의 실행 · 모델 {PredictionHorizon(n).model_count}개"
                            ),
                        )
                    with ui.element("div").classes("training-target-grid"):
                        for i, target in enumerate(
                            PredictionHorizon(120).model_labels.values()
                        ):
                            with (
                                ui.element("div")
                                .classes("training-target")
                                .bind_visibility_from(
                                    minutes,
                                    "value",
                                    lambda n, i=i: i < PredictionHorizon(n).model_count,
                                )
                            ):
                                ui.label(target).classes("font-semibold")
                                target_algorithms.append(ui.label().classes("subtle"))
            with ui.element("div").classes("training-column training-results"):
                with ui.column().classes(
                    "w-full items-stretch gap-4"
                ) as manual_results:
                    result_panels, progress_panels, failure_refreshers = {}, {}, {}
                    for area in (SEOUL, DAEJEON):
                        with ui.column().classes("w-full items-stretch gap-4") as panel:
                            result_panels[area] = panel
                            panel.set_visibility(area == SEOUL)
                            progress_panels[area] = progress_panel()
                            failure_refreshers[area] = training_failure_history(tracking_dir, region=area)
                # 각 지역의 비동기 응답은 탐색을 시작한 화면에만 반영한다.
                tuning_views = {
                    area: TuningWorkspace(
                        tuning_dir,
                        apply_trial,
                        job=training_job,
                        get_drive=lambda: source_root,
                        on_resume=lambda key=area: resume_current(key),
                        region=area,
                        can_resume=lambda: not busy and not training_job.occupied,
                    )
                    for area in (SEOUL, DAEJEON)
                }
                tuning_view = tuning_views[active_region]
            with picker:

                def horizon_changed():
                    nonlocal pending_shared
                    pending_shared = None
                    settings.model_count = PredictionHorizon(minutes.value).model_count
                    training_datasets.refresh(None, None)
                    redraw_settings()
                    update_summary()

                minutes.on_value_change(horizon_changed)
                training_datasets()
        with ui.tab_panel(validation_tab):
            # 지역 전환 중 완료된 비동기 검증도 시작한 지역의 패널에만 표시한다.
            validation_panels = {}
            validation_refreshers = {}
            for area in (SEOUL, DAEJEON):
                with ui.column().classes("w-full") as panel:
                    validation_panels[area] = panel
                    panel.set_visibility(area == SEOUL)
                    validation_refreshers[area] = validation_workspace(
                        models_dir,
                        output_dir,
                        lambda: source_root,
                        operator,
                        region=area,
                        evaluation=training_job.evaluations[area],
                        load_settings=apply_model_settings,
                        open_tuning_origin=open_model_study,
                    )
        with ui.tab_panel(workflow_tab):
            workflow_panels, workflow_refreshers = {}, {}
            for area in (SEOUL, DAEJEON):
                with ui.column().classes("w-full items-stretch") as panel:
                    workflow_panels[area] = panel
                    panel.set_visibility(area == SEOUL)
                    workflow_refreshers[area] = workflow_workspace(
                        workflow_dir,
                        output_dir,
                        models_dir,
                        lambda: source_root,
                        operator,
                        training_datasets.refresh,
                        region=area,
                        training_job=training_job,
                        is_current=lambda key=area: region_field.value == active_region == key,
                        is_visible=lambda: tabs.value == "workflow",
                    )
        with ui.tab_panel(collection_tab):
            refresh_collection = collection_workspace()
        with ui.tab_panel(rl_tab):
            refresh_rl = rl_workspace(
                training_job,
                lambda: source_root if region_field.value == active_region and rl_tab.enabled else None,
                lambda: tabs.value == "rl" and rl_tab.enabled and region_field.value == active_region,
                get_region_id=lambda: active_region,
                models_dir=models_dir,
            )
        with ui.tab_panel(simulation_tab):
            enter_simulation, pause_simulation, reset_simulation = simulation_workspace(
                lambda: source_root if region_field.value == active_region else None,
                models_dir,
            )

    async def tab_changed(event) -> None:
        nonlocal label_request
        if not tab_supported(event.value):
            tabs.set_value("catalog")
            return
        if event.value == "simulation":
            # Drive 최초 조회가 끝나기 전에는 저장된 지역으로 지도를 복원한다.
            enter_simulation(settings_region)
        else:
            pause_simulation()
        if event.value == "training":
            if profile_picker is not None and source_root is not None:
                label_request += 1
                request = label_request
                labels = await run.io_bound(read_training_labels, source_root, active_region)
                if request == label_request and tabs.value == "training":
                    apply_training_labels(labels)
                    if not busy:
                        update_summary()
            await failure_refreshers[active_region]()
        elif event.value == "validation":
            await validation_refreshers[region_field.value]()
        elif event.value == "collection":
            await refresh_collection()
        elif event.value == "rl":
            await refresh_rl()
        elif event.value == "workflow":
            await workflow_refreshers[active_region]()

    update_policy_tabs(running_region or settings_region)
    if open_collection:
        tabs.set_value("collection")
        ui.timer(0, refresh_collection, once=True)
    tabs.on_value_change(tab_changed)

    if state:
        run_title.set_value(state.string("title")[:RUN_TITLE_LIMIT])
        run_description.set_value(state.string("description")[:RUN_DESCRIPTION_LIMIT])
        tab = state.string("tab")
        if not open_collection and tab_supported(tab) and tab in (
            "catalog",
            "training",
            "validation",
            "collection",
            "workflow",
            "rl",
            "simulation",
        ):
            tabs.set_value(tab)

        catalog = {
            key: state.values[key]
            for key in ("drive", "region", "month")
            if key in state.values
        }

        def snapshot():
            current = catalog_snapshot()
            if current is None:
                return None
            catalog.update(current)
            path, profile, months, features = shared_selection() or (
                selected_dataset_root,
                selected_profile,
                month_draft,
                feature_picker.draft,
            )
            # 페이지 재접속용 기록에는 원본 설정 객체를 저장하지 않는다.
            if isinstance(features, SharedFeatureDraft):
                features = features.groups
            try:
                inputs = settings.tab_snapshot()
            except ValueError:
                inputs = {"algorithm": settings.algorithm, "mode": "default"}
            values = dict(
                **catalog,
                configured=configured,
                max_minutes=minutes.value,
                tab=tabs.value,
                location=str(path),
                profile=profile,
                training_features=features,
                checked=sorted(months.checked), target_choice=months.policy,
                seoul_weight=months.seoul_weight,
                start=months.start,
                end=months.end,
                year=months.year,
                **inputs,
                metric=selection_metric.value,
                title=run_title.value,
                description=run_description.value,
            )
            if saved_draft is not None:
                return {**saved_draft, "running_view": values}
            return values

        state.track(snapshot)

    observed_training: TrainingStatus | None = None

    async def sync_training() -> None:
        nonlocal observed_training, submitted_training
        status = training_job.status
        if submitted_training is not None and (
            submitted_training.done() or (status is not None and not status.running)
        ):
            submitted_training = None
            if not busy:
                run_title.enable()
                run_description.enable()
        if status is None or status is observed_training:
            if displayed_job_busy != training_job.occupied:
                update_summary()
            return
        previous = observed_training
        observed_training = status
        if (
            displayed_job_busy != training_job.occupied
            or previous is None
            or not status.running
            or not previous.running
        ):
            update_summary()
        progress_panels[status.region](status.progress, status.active_stage, status.label)
        if not status.running and status.region == active_region:
            if tabs.value == "training":
                await failure_refreshers[status.region]()
            elif tabs.value == "validation" and status.progress.stage == "done":
                await validation_refreshers[status.region]()

    def memory_usage():
        # 부모 프로세스와 현재 실행 중인 학습 워커의 RSS 합계. 공유 메모리가 중복될 수 있다.
        total = 0
        parent = psutil.Process()
        for proc in [parent, *parent.children(recursive=True)]:
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                continue
        return f"RSS 합계 약 {total / 2**20:,.0f} MiB"

    async def monitor_resources():
        if training_job.occupied:
            memory_display.set_text(await run.io_bound(memory_usage))
            scratch_display.set_text(scratch_status())
        else:
            memory_display.set_text("대기 중")

    ui.timer(2, monitor_resources)
    ui.timer(0.25, sync_training)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="로컬 웹 서버 포트")
    parser.add_argument("--drive-root", type=Path, help="공유 Drive의 bike-ai 폴더")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage_settings.TRAINING_SETS,
        help="생성한 월별 데이터셋 폴더",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="모델 C 학습 결과 폴더",
    )
    parser.add_argument("--workflow-dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=storage_settings.OPTUNA,
        help="로컬 Optuna Study 폴더",
    )
    args = parser.parse_args()
    drive = storage_settings.drive_root(args.drive_root)
    training_job = TrainingJob()

    @ui.page("/", reconnect_timeout=RECONNECT_SECONDS)
    async def page():
        state = await TabState.read("local")
        if ui.context.client.is_deleted:
            return
        dashboard(
            drive,
            args.output_dir.resolve(),
            args.models_dir.resolve(),
            args.workflow_dir.resolve(),
            args.tuning_dir.resolve(),
            training_job=training_job,
            state=state,
        )

    ui.run(
        host="127.0.0.1",
        port=args.port,
        title=TITLE,
        show=False,
        reload=False,
    )


if __name__ == "__main__":
    main()
