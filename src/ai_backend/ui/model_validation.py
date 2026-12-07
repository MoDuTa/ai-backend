"""Browse saved models and evaluate them against selected validation months."""

from collections.abc import Awaitable, Callable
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
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.model_catalog import (
    ALGORITHMS,
    ModelRun,
    evaluation_reports,
    list_model_runs,
    saved_report,
)
from ai_backend.training.run_history import HISTORY_ERRORS, Operator
from ai_backend.training.train_model_c import MODEL_LABELS
from ai_backend.ui.data_workspace import COLUMN_MEANINGS
from ai_backend.ui.model_c_results import comparison_panel


def scan_validation_sources(
    models_dir: Path, output_dir: Path, drive: Path | None
) -> tuple:
    runs, unavailable = list_model_runs(models_dir, drive)
    roots = {str(output_dir): ("설정 학습셋 폴더", output_profiles(output_dir))}
    if drive is not None:
        shared = shared_training_dir(drive)
        if shared.is_dir():
            if output_dir.resolve() == shared.resolve():
                roots.clear()
            roots[str(shared)] = (
                "공유 Drive 학습셋",
                output_profiles(shared, shared=True),
            )
    reports = {
        saved_key(item): (f"{item.label} · {item.source}", report)
        for item in runs
        if (report := saved_report(item)) is not None
    }
    for item in runs:
        reports.update(evaluation_reports(item, models_dir, drive, catalog=runs))
    return runs, unavailable, roots, reports


def saved_key(item: ModelRun) -> str:
    return f"saved:{item.identity}"


def validation_workspace(
    models_dir: Path,
    output_dir: Path,
    get_drive: Callable[[], Path | None],
    operator: Operator,
) -> Callable[[], Awaitable[None]]:
    models: list[ModelRun] = []
    dataset_roots = {}
    labels: dict[str, str] = {}
    stored: dict[str, tuple[str, dict]] = {}
    new_reports: dict[str, tuple[str, dict]] = {}
    selected: ModelRun | None = None
    scanning = False
    busy = False
    update_submit: Callable[[], None] | None = None

    with ui.element("main").classes("catalog-layout validation-layout"):
        with ui.element("section").classes("dashboard-card"):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.html("<h2>모델 목록</h2>").classes("catalog-title")
                refresh = ui.button("모델 새로고침", icon="refresh").props(
                    "outline no-caps"
                )
            summary = (
                ui.label().classes("subtle break-words").props('aria-live="polite"')
            )
            operator_filter = (
                ui.select({"all": "전체 실행자"}, value="all", label="실행자")
                .props("outlined dense")
                .classes("w-full")
            )
            model_list = ui.column().classes("w-full gap-0 catalog-list")
        with ui.column().classes("w-full min-w-0 gap-4"):
            with ui.element("section").classes("w-full dashboard-card"):
                detail = ui.column().classes("w-full gap-2")
            results = ui.column().classes("w-full")

    def draw_results(preferred: str | None = None) -> None:
        all_reports = new_reports | stored
        results.clear()
        with results:
            comparison_panel(
                {key: report for key, (_, report) in all_reports.items()},
                {key: label for key, (label, _) in all_reports.items()},
                preferred,
            )

    def select_model(item: ModelRun) -> None:
        nonlocal selected
        if busy or scanning:
            return
        selected = item
        draw_detail()
        draw_results(saved_key(item))

    def draw_list() -> None:
        visible = [
            item
            for item in models
            if operator_filter.value == "all"
            or operator_key(item) == operator_filter.value
        ]
        model_list.clear()
        with model_list:
            if not visible:
                ui.label("조건에 맞는 모델이 없습니다.").classes("subtle p-3")
            for item in visible:
                with ui.column().classes(
                    "w-full gap-0 border-b border-slate-200 px-2 py-1"
                ):
                    ui.button(item.label, on_click=partial(select_model, item)).props(
                        "flat no-caps align=left"
                    ).classes("w-full text-left break-all")
                    ui.label(
                        f"{item.operator.label} · {item.source} · {profile_label(item.profile, labels)}"
                    ).classes("subtle px-3 pb-1")

    def change_operator() -> None:
        nonlocal selected
        draw_list()
        if (
            not (busy or scanning)
            and selected
            and operator_filter.value not in {"all", operator_key(selected)}
        ):
            selected = None
            draw_detail()

    def draw_detail() -> None:
        nonlocal update_submit
        update_submit = None
        detail.clear()
        item = selected
        with detail:
            ui.html("<h2>모델 상세정보</h2>").classes("catalog-title")
            if item is None:
                ui.label("목록에서 검증할 모델을 선택하세요.").classes("subtle")
                return
            ui.label(f"모델 버전 · {item.version}").classes("font-bold break-all")
            ui.label(f"실행자 · {item.operator.label}").classes("text-sm break-all")
            ui.label(
                f"{ALGORITHMS[item.algorithm]} · {item.source} · {profile_label(item.profile, labels)}"
            )
            ui.label(str(item.folder)).classes("subtle break-all")
            if created := item.manifest.get("created_at_kst"):
                ui.label(f"생성 시각 · {created}").classes("subtle")
            if mlflow_run := item.manifest.get("mlflow_run_id"):
                ui.label(f"MLflow 실행 ID · {mlflow_run}").classes("subtle break-all")
            for label, months in (
                ("학습 월", item.training_months),
                ("기존 검증 월", item.validation_months),
            ):
                ui.label(f"{label} · {', '.join(months) or '기록 없음'}").classes(
                    "text-sm"
                )
            if rounds := item.manifest.get("rounds"):
                ui.label(f"학습 반복 · {rounds}회").classes("subtle")
            datasets = item.manifest.get("datasets")
            if isinstance(datasets, list) and datasets:
                with ui.expansion("학습·검증 데이터 버전", icon="storage").classes(
                    "w-full"
                ):
                    for dataset in datasets:
                        if (
                            isinstance(dataset, dict)
                            and {"context", "name", "sha256"} <= dataset.keys()
                        ):
                            ui.label(
                                f"{dataset['context']} · {dataset['name']} · {dataset['sha256']}"
                            ).classes("text-xs break-all")
            with ui.expansion(
                f"피처 {len(item.columns)}개와 모델 파일 {len(item.files)}개",
                icon="description",
            ).classes("w-full"):
                for column in item.columns:
                    meaning = COLUMN_MEANINGS.get(column)
                    ui.label(f"{column} · {meaning}" if meaning else column).classes(
                        "text-sm break-all"
                    )
                ui.separator()
                for target, file in item.files.items():
                    ui.label(f"{MODEL_LABELS[target]} · {file.name}").classes(
                        "text-sm break-all"
                    )

            roots = {
                path: (
                    label,
                    tuple(
                        sorted(
                            month
                            for month in profiles.get(item.profile, {})
                            if item.training_months and month > item.training_months[-1]
                        )
                    ),
                )
                for path, (label, profiles) in dataset_roots.items()
            }
            choices = {path: label for path, (label, months) in roots.items() if months}
            if not choices:
                ui.label(
                    "이 모델의 학습 기간 이후에 같은 피처 조합으로 생성된 검증 월이 필요합니다."
                ).classes("subtle")
                return
            ui.separator()
            location = (
                ui.select(choices, value=next(iter(choices)), label="검증 학습셋 위치")
                .props("outlined dense")
                .classes("w-full")
            )
            with ui.row().classes("w-full gap-2"):
                start = (
                    ui.select([], label="검증 시작 월")
                    .props("outlined dense")
                    .classes("flex-1 min-w-[130px]")
                )
                end = (
                    ui.select([], label="검증 종료 월")
                    .props("outlined dense")
                    .classes("flex-1 min-w-[130px]")
                )
            submit = ui.button("검증 실행", icon="play_arrow").props(
                "unelevated no-caps"
            )
            status = (
                ui.label()
                .classes("subtle break-words")
                .props('role="status" aria-live="polite"')
            )
            bar = (
                ui.linear_progress(show_value=False)
                .props("indeterminate")
                .classes("w-full")
            )
            bar.set_visibility(False)

        def update_button() -> None:
            submit.set_enabled(
                not (busy or scanning)
                and bool(start.value and end.value and start.value <= end.value)
            )

        def choose_months() -> None:
            options = roots.get(location.value, ("", ()))[1]
            previous = tuple(
                month for month in item.validation_months if month in options
            )
            start.set_options(list(options), value=previous[0] if previous else None)
            end.set_options(list(options), value=previous[-1] if previous else None)
            update_button()

        async def validate() -> None:
            nonlocal busy
            path, first, last = location.value, start.value, end.value
            if (
                busy
                or scanning
                or selected is not item
                or path not in choices
                or not first
                or not last
                or first > last
            ):
                return
            busy = True
            update_button()
            for element in (refresh, operator_filter, location, start, end):
                element.disable()
            bar.set_visibility(True)
            status.set_text("검증을 준비하는 중")
            messages: SimpleQueue[str] = SimpleQueue()

            def sync_progress() -> None:
                message = None
                try:
                    while True:
                        message = messages.get_nowait()
                except Empty:
                    pass
                if message is not None:
                    status.set_text(message)

            timer = ui.timer(0.2, sync_progress)
            root = get_drive()
            try:
                report = await run.io_bound(
                    evaluate_saved_model,
                    item,
                    Path(path),
                    first,
                    last,
                    progress=messages.put,
                    record_to=models_dir,
                    operator=operator,
                    share_drive=root,
                )
                evaluation_id = report["evaluation_id"]
                key = f"evaluated:{item.identity}:{evaluation_id}"
                label = f"{item.label} · 재검증 {first}~{last} · {operator.label} · {evaluation_id}"
                new_reports[key] = (label, report)
                message = f"검증 완료 · {first} ~ {last}"
                if warning := report.get("record_warning"):
                    message += f" · 로컬 결과 저장됨 · {warning}"
                status.set_text(message)
                draw_results(key)
            except (
                *HISTORY_ERRORS,
                ImportError,
                TypeError,
                ValueError,
                duckdb.Error,
                LightGBMError,
            ) as exc:
                status.set_text(f"검증 실패 · {exc}")
            finally:
                timer.cancel()
                busy = False
                bar.set_visibility(False)
                for element in (refresh, operator_filter, location, start, end):
                    element.enable()
                update_button()

        location.on_value_change(choose_months)
        start.on_value_change(update_button)
        end.on_value_change(update_button)
        submit.on_click(validate)
        update_submit = update_button
        choose_months()

    async def reload() -> None:
        nonlocal models, dataset_roots, stored, selected, scanning, labels
        if scanning or busy:
            return
        scanning = True
        if update_submit is not None:
            update_submit()
        refresh.disable()
        operator_filter.disable()
        drive = get_drive()
        summary.set_text("모델 목록 확인 중…")
        try:
            scanned = await run.io_bound(
                scan_validation_sources,
                models_dir,
                output_dir,
                drive,
            )
            scanned_labels = await run.io_bound(custom_labels, drive)
            models, unavailable, dataset_roots, stored = scanned
            labels = scanned_labels
        except (OSError, ValueError) as exc:
            summary.set_text(f"모델 목록을 읽지 못했습니다. {exc}")
            return
        finally:
            scanning = False
            refresh.enable()
            operator_filter.enable()
            if update_submit is not None:
                update_submit()
        if selected:
            selected = next(
                (item for item in models if item.folder == selected.folder), None
            )
        detail_text = (
            f"공유 폴더 · {drive / 'models'}"
            if drive
            else "공유 Drive 경로는 데이터 목록·생성 탭에서 설정하세요."
        )
        skipped = f" · 확인이 필요한 실행 {unavailable}개" if unavailable else ""
        summary.set_text(f"조회된 모델 {len(models)}개{skipped} · {detail_text}")
        options = {"all": "전체 실행자"}
        for item in models:
            options.setdefault(operator_key(item), item.operator.label)
        current_filter = operator_filter.value
        operator_filter.set_options(
            options, value=current_filter if current_filter in options else "all"
        )
        draw_list()
        draw_detail()
        draw_results(saved_key(selected) if selected else None)

    refresh.on_click(reload)
    operator_filter.on_value_change(change_operator)
    summary.set_text("공유 Drive와 설정 모델 폴더에서 학습 실행을 조회합니다.")
    draw_detail()
    draw_results()
    return reload


def operator_key(item: ModelRun) -> str:
    return f"id:{item.operator.id}" if item.operator.id else "unrecorded"
