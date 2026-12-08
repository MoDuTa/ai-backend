"""Manage the monthly dataset catalog and preview the model training dashboard."""

import argparse
import asyncio
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue

import duckdb
from lightgbm.basic import LightGBMError
from nicegui import run, ui

from ai_backend.features.custom_features import custom_labels
from ai_backend.features.dataset_catalog import (
    output_profiles,
    profile_label,
    shared_training_dir,
)
from ai_backend.features.regions import REGION_LABELS, SEOUL
from ai_backend.flows.workflow_state import DEFAULT_WORKFLOWS_DIR
from ai_backend.training.model_c_data import validate_target_basis, validation_months
from ai_backend.training.run_history import HISTORY_ERRORS, Operator, local_tracking_dir
from ai_backend.training.train_model_c import (
    DEFAULT_MODELS_DIR,
    Progress,
    Selection,
    train_model_c,
)
from ai_backend.ui.data_workspace import dataset_workspace
from ai_backend.ui.model_c_results import progress_panel, training_failure_history
from ai_backend.ui.model_validation import validation_workspace
from ai_backend.ui.simulation_workspace import simulation_workspace
from ai_backend.ui.workflow_workspace import workflow_workspace

TITLE = "모두타 학습 관리"
PRIMARY = "#087765"
EXAMPLE_MONTHS = (
    ("2024-01", True, True),
    ("2024-02", True, True),
    ("2024-03", True, True),
    ("2024-04", True, True),
    ("2024-05", True, True),
    ("2024-06", True, True),
    ("2024-07", True, False),
)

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
    .dashboard-brand, .dashboard-actions, .panel-heading, .source-line {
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
    .dashboard-grid {
        width: 100%; max-width: 1580px; margin: 0 auto;
        padding: clamp(12px, 2.6vw, 34px); display: grid; gap: clamp(12px, 1.5vw, 24px);
        grid-template-columns: minmax(230px, .95fr) minmax(245px, .9fr) minmax(330px, 1.4fr);
        align-items: stretch;
    }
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
    .source-line { color: #405465; font-weight: 600; }
    .dataset-table { border: 1px solid var(--line); border-radius: 11px; overflow: hidden; }
    .dataset-row {
        display: grid; grid-template-columns: minmax(0, 1.6fr) .65fr .65fr;
        min-height: 40px; align-items: center; padding: 0 9px;
    }
    .dataset-row + .dataset-row { border-top: 1px solid var(--line); }
    .dataset-header { background: #f4f7f8; font-weight: 650; }
    .dataset-header > :not(:first-child) { justify-self: center; }
    .file-status { justify-self: center; }
    .file-ready { color: #087765; }
    .file-pending { color: #8293a0; }
    .period-form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .period-field { width: 100%; min-width: 0; }
    .period-summary { min-height: 36px; }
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
    .training-layout { max-width: 1200px; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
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
        .dashboard-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .comparison-card { grid-column: 1 / -1; }
    }
    @media (max-width: 850px) {
        .catalog-layout { grid-template-columns: minmax(0, 1fr); }
    }
    @media (max-width: 610px) {
        .dashboard-grid { grid-template-columns: minmax(0, 1fr); }
        .dashboard-header { flex-wrap: wrap; }
    }
</style>
"""


def dataset_panel(
    sources: dict[str, tuple[Path, Path]] | None = None,
    *,
    profiles: dict[str, str] | None = None,
    active_profile: str | None = None,
    on_profile_change: Callable[[str], None] | None = None,
    locations: dict[str, str] | None = None,
    active_location: str | None = None,
    on_location_change: Callable[[str], None] | None = None,
    on_selection: Callable[[Selection | None], None] | None = None,
) -> None:
    example = sources is None
    month_rows = (
        EXAMPLE_MONTHS
        if sources is None
        else tuple((month, True, True) for month in sources)
    )
    ready_months = [
        month for month, features, targets in month_rows if features and targets
    ]
    month_checks: dict[str, ui.checkbox] = {}
    with ui.element("section").classes("dashboard-card"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>월별 데이터</h2>")
        if locations and on_location_change:
            ui.select(
                locations,
                value=active_location,
                label="학습셋 위치",
                on_change=lambda event: on_location_change(event.value),
            ).props("outlined dense options-dense").classes("w-full")
        elif example:
            with ui.element("div").classes("source-line"):
                ui.icon("folder_open", size="22px")
                ui.label("예시 데이터")
        if profiles and on_profile_change:
            ui.select(
                profiles,
                value=active_profile,
                label="피처 조합",
                on_change=lambda event: on_profile_change(event.value),
            ).props("outlined dense options-dense").classes("w-full")
        with ui.element("div").classes("dataset-table"):
            with ui.element("div").classes("dataset-row dataset-header"):
                for heading in ("학습 월", "피처", "정답"):
                    ui.label(heading)
            for month, features, targets in month_rows:
                with ui.element("div").classes("dataset-row"):
                    check = ui.checkbox(
                        month, value=example and month in ready_months[:4]
                    ).props("dense")
                    month_checks[month] = check
                    if not (features and targets):
                        check.disable()
                    for ready in (features, targets):
                        icon = "check_circle" if ready else "schedule"
                        status = "file-ready" if ready else "file-pending"
                        ui.icon(icon, size="19px").classes(
                            f"file-status {status}"
                        ).props(f'aria-label="{"파일 준비" if ready else "파일 대기"}"')
        ui.separator()
        with ui.element("div").classes("period-form"):
            start = (
                ui.select(
                    ready_months,
                    value="2024-05" if example else None,
                    label="검증 시작 월",
                )
                .classes("period-field")
                .props("outlined dense options-dense")
            )
            end = (
                ui.select(
                    ready_months,
                    value="2024-06" if example else None,
                    label="검증 종료 월",
                )
                .classes("period-field")
                .props("outlined dense options-dense")
            )
        summary = (
            ui.label().classes("subtle period-summary").props('aria-live="polite"')
        )

        def summarize_selection() -> None:
            chosen = tuple(
                month for month, check in month_checks.items() if check.value
            )
            selection = None
            if not chosen:
                summary.set_text("학습할 월을 선택하세요.")
            elif start.value is None or end.value is None:
                summary.set_text("검증 기간을 선택하세요.")
            elif sources is None:
                summary.set_text(
                    "데이터 목록·생성 탭에서 실제 학습셋을 먼저 생성하세요."
                )
            else:
                try:
                    months = validation_months(
                        chosen, start.value, end.value, set(ready_months)
                    )
                    validate_target_basis(sources, (*chosen, *months))
                except ValueError as exc:
                    summary.set_text(str(exc))
                else:
                    summary.set_text(f"학습 {len(chosen)}개월 · 검증 {len(months)}개월")
                    if active_profile is not None:
                        selection = Selection(
                            active_profile, chosen, start.value, end.value
                        )
            if on_selection:
                on_selection(selection)

        for check in month_checks.values():
            check.on_value_change(summarize_selection)
        start.on_value_change(summarize_selection)
        end.on_value_change(summarize_selection)
        summarize_selection()


def dashboard(
    drive: Path | None,
    output_dir: Path,
    models_dir: Path,
    workflow_dir: Path = DEFAULT_WORKFLOWS_DIR,
) -> None:
    ui.colors(primary=PRIMARY)
    ui.add_head_html(STYLE)
    source_root = drive
    selected_dataset_root = output_dir.resolve()
    selection: Selection | None = None
    busy = False
    operator = Operator.configured()
    tracking_dir = local_tracking_dir()

    def set_source(root: Path | None, region: str) -> None:
        nonlocal source_root
        changed = root != source_root
        source_root = root
        if changed:
            reset_simulation()
            training_datasets.refresh()
        if region != SEOUL and tabs.value != "catalog":
            tabs.set_value("catalog")
        for tab in (training_tab, validation_tab, workflow_tab, simulation_tab):
            if region == SEOUL:
                tab.props(remove="disable")
            else:
                tab.props("disable")

    def set_selection(value: Selection | None) -> None:
        nonlocal selection
        selection = value
        run_button.set_enabled(selection is not None and not busy)

    with ui.element("header").classes("dashboard-header"):
        with ui.element("div").classes("dashboard-brand"):
            with ui.element("div").classes("brand-mark"):
                ui.icon("pedal_bike", size="25px")
            ui.html(f"<h1>{TITLE}</h1>")
        with ui.element("div").classes("dashboard-actions"):
            ui.label("모델 C").classes("subtle")
            region_field = (
                ui.select(
                    {SEOUL: REGION_LABELS[SEOUL]},
                    value=SEOUL,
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
        simulation_tab = ui.tab("simulation", label="시뮬레이션", icon="map")

    @ui.refreshable
    def training_datasets(
        profile: str | None = None, location: str | None = None
    ) -> None:
        nonlocal selected_dataset_root
        local = output_dir.resolve()
        shared = shared_training_dir(source_root).resolve() if source_root else None
        locations = {}
        if local != shared and (local_profiles := output_profiles(local)):
            locations[str(local)] = ("설정 학습셋 폴더", local_profiles)
        if shared is not None and (
            shared_profiles := output_profiles(shared, shared=True)
        ):
            locations[str(shared)] = ("공유 Drive 학습셋", shared_profiles)
        if not locations:
            dataset_panel(on_selection=set_selection)
            return
        location = location or str(selected_dataset_root)
        if location not in locations:
            location = next(iter(locations))
        selected_dataset_root = Path(location)
        _, profiles = locations[location]
        if profile not in profiles:
            profile = next(iter(profiles))
        labels = custom_labels(source_root)
        dataset_panel(
            profiles[profile],
            profiles={key: profile_label(key, labels) for key in profiles},
            active_profile=profile,
            on_profile_change=lambda chosen: training_datasets.refresh(
                chosen, location
            ),
            locations={path: label for path, (label, _) in locations.items()},
            active_location=location,
            on_location_change=lambda path: training_datasets.refresh(profile, path),
            on_selection=set_selection,
        )

    async def execute_training() -> None:
        nonlocal busy
        if busy or selection is None:
            return
        busy = True
        run_button.disable()
        event = Progress("data", "학습 실행 준비 중")
        show_progress(event)
        queue: SimpleQueue[Progress] = SimpleQueue()
        worker = asyncio.create_task(
            run.io_bound(
                train_model_c,
                selected_dataset_root,
                models_dir,
                selection,
                progress=queue.put,
                operator=operator,
                tracking_dir=tracking_dir,
                share_drive=source_root,
            )
        )
        try:
            while True:
                try:
                    while True:
                        event = queue.get_nowait()
                except Empty:
                    pass
                show_progress(event)
                if worker.done():
                    break
                await asyncio.wait([worker], timeout=0.25)
            await worker
            try:
                while True:
                    event = queue.get_nowait()
            except Empty:
                pass
            show_progress(event)
            if tabs.value == "validation":
                await refresh_validation()
        except (*HISTORY_ERRORS, ValueError, duckdb.Error, LightGBMError) as exc:
            show_progress(Progress("error", str(exc), event.fitted, event.fraction))
        finally:
            busy = False
            run_button.set_enabled(selection is not None)
            if tabs.value == "training":
                await refresh_training_failures()

    with (
        ui.tab_panels(tabs, value=catalog_tab)
        .props("keep-alive")
        .classes("w-full dashboard-panels")
    ):
        with ui.tab_panel(catalog_tab):
            dataset_workspace(
                drive, output_dir, region_field, training_datasets.refresh, set_source
            )
        with ui.tab_panel(training_tab):
            with ui.row().classes(
                "w-full max-w-[1580px] mx-auto px-8 pt-4 justify-end items-center gap-3"
            ):
                ui.label(f"실행자 · {operator.label}").classes("subtle break-all")
                ui.button(
                    "학습셋 새로고침",
                    icon="refresh",
                    on_click=lambda: training_datasets.refresh(),
                ).props("outline no-caps")
                run_button = ui.button(
                    "전체 실행", icon="play_arrow", on_click=execute_training
                )
                run_button.props("unelevated no-caps").disable()
            with ui.element("main").classes("dashboard-grid training-layout"):
                training_datasets()
                show_progress = progress_panel()
                refresh_training_failures = training_failure_history(tracking_dir)
        with ui.tab_panel(validation_tab):
            refresh_validation = validation_workspace(
                models_dir, output_dir, lambda: source_root, operator
            )
        with ui.tab_panel(workflow_tab):
            refresh_workflow_features = workflow_workspace(
                workflow_dir,
                output_dir,
                models_dir,
                lambda: source_root,
                operator,
                training_datasets.refresh,
            )
        with ui.tab_panel(simulation_tab):
            enter_simulation, pause_simulation, reset_simulation = simulation_workspace(
                lambda: source_root
            )

    async def tab_changed(event) -> None:
        if event.value == "simulation":
            enter_simulation()
        else:
            pause_simulation()
        if event.value == "training":
            await refresh_training_failures()
        elif event.value == "validation":
            await refresh_validation()
        elif event.value == "workflow":
            await refresh_workflow_features()

    tabs.on_value_change(tab_changed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="로컬 웹 서버 포트")
    parser.add_argument("--drive-root", type=Path, help="공유 Drive의 bike-ai 폴더")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/training_sets"),
        help="생성한 월별 데이터셋 폴더",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="모델 C 학습 결과 폴더",
    )
    parser.add_argument("--workflow-dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    args = parser.parse_args()
    drive = args.drive_root
    if drive is None and (configured_drive := os.environ.get("MODUTA_DRIVE_ROOT")):
        drive = Path(configured_drive)
    ui.run(
        partial(
            dashboard,
            drive,
            args.output_dir.resolve(),
            args.models_dir.resolve(),
            args.workflow_dir.resolve(),
        ),
        host="127.0.0.1",
        port=args.port,
        title=TITLE,
        show=False,
        reload=False,
    )


if __name__ == "__main__":
    main()
