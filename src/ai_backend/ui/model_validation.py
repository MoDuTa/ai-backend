"""Browse saved models and evaluate them against selected validation months."""

import re
from asyncio import shield
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

import duckdb
from lightgbm.basic import LightGBMError
from nicegui import run, ui

from ai_backend.features.custom_features import custom_labels
from ai_backend.features.dataset_catalog import (
    output_profiles,
    profile_label,
    shared_training_dir,
)
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.regions import (
    DAEJEON,
    REGION_LABELS,
    SEOUL,
    regional_output,
    shared_artifact_dir,
)
from ai_backend.training import daejeon_policy
from ai_backend.training.evaluate_model_c import (
    allowed_evaluation_month,
    evaluate_saved_model,
    evaluation_months,
    model_selection_months,
)
from ai_backend.training.feature_selection import SEOUL_TRAINING_LABELS
from ai_backend.training.model_catalog import (
    ALGORITHMS,
    ModelRun,
    evaluation_label,
    evaluation_reports,
    list_model_runs,
    model_labels,
    saved_report,
)
from ai_backend.training.run_history import HISTORY_ERRORS, Operator
from ai_backend.training.tuning_comparison import has_trial_reference
from ai_backend.ui.data_workspace import COLUMN_MEANINGS
from ai_backend.ui.model_c_results import (
    EVALUATION_METRICS,
    comparison_panel,
    evaluation_summary,
)
from ai_backend.ui.model_diagnostics import settings_panel, training_panel
from ai_backend.ui.model_trends import ModelTrends
from ai_backend.ui.q04 import q04_panel
from ai_backend.ui.realtime_validation import realtime_validation_panel
from ai_backend.ui.rl_compatibility import model_period, saved_model
from ai_backend.ui.training_job import EvaluationJob
from ai_backend.ui.workspace_elements import empty_state, workspace_heading


def scan_validation_sources(
    models_dir: Path, output_dir: Path, drive: Path | None, *, region: str = SEOUL
) -> tuple:
    runs, unavailable = list_model_runs(models_dir, drive, region=region)
    names = model_labels(runs)
    local = regional_output(output_dir, region)
    roots = {str(local): ("설정 학습셋 폴더", output_profiles(local, region=region))}
    if drive is not None:
        shared = shared_training_dir(drive, region)
        if shared.is_dir():
            if local.resolve() == shared.resolve():
                roots.clear()
            roots[str(shared)] = (
                "공유 Drive 학습셋",
                output_profiles(shared, shared=True, region=region),
            )
    for horizon in {item.horizon for item in runs if item.horizon.max_minutes != 60}:
        for base, label, is_shared in [(output_dir, "설정 학습셋 폴더", False)] + (
            [(shared_training_dir(drive, region), "공유 Drive 학습셋", True)] if drive else []
        ):
            folder = horizon.dataset_root(base) if is_shared else regional_output(horizon.dataset_root(base), region)
            roots[str(folder)] = (
                f"{label} · {horizon.max_minutes}분",
                output_profiles(folder, shared=is_shared, region=region),
            )
    reports = {
        saved_key(item): (f"{names[item.identity]} · {item.source}", report)
        for item in runs
        if (report := saved_report(item)) is not None
    }
    for item in runs:
        reports.update(
            evaluation_reports(
                item, models_dir, drive, catalog=runs, model_label=names[item.identity]
            )
        )
    return runs, unavailable, roots, reports


def saved_key(item: ModelRun) -> str:
    return f"saved:{item.identity}"


def validation_workspace(
    models_dir: Path,
    output_dir: Path,
    get_drive: Callable[[], Path | None],
    operator: Operator,
    *,
    region: str = SEOUL,

    evaluation: EvaluationJob | None = None,
    load_settings: Callable[[ModelRun], None] | None = None,
    open_tuning_origin: Callable[[dict], Awaitable[None]] | None = None,
) -> Callable[[], Awaitable[None]]:
    evaluation = evaluation or EvaluationJob()
    models: list[ModelRun] = []
    dataset_roots = {}
    labels: dict[str, str] = {}
    stored: dict[str, tuple[str, dict]] = {}
    new_reports: dict[str, tuple[str, dict]] = {}
    selected: ModelRun | None = None
    model_buttons: dict[str, ui.button] = {}
    scanning = False
    busy = False
    update_submit: Callable[[], None] | None = None

    def open_from_trend(item: ModelRun) -> None:
        if busy or scanning or item.identity not in model_buttons:
            return
        select_model(item)
        ui.run_javascript(f"getHtmlElement({detail.id})?.scrollIntoView()")

    with ui.column().classes("validation-overview"):
        with ui.row().classes("w-full items-center gap-3"):
            operator_filter = (
                ui.select({"all": "전체 실행자"}, value="all", label="실행자")
                .props("outlined dense")
                .style("flex: 1 1 160px; min-width: 0")
            )
            group_filter = (
                ui.select({"*": "전체 실험 그룹"}, value="*", label="실험 그룹")
                .mark("validation-experiment-group")
                .props("outlined dense use-input")
                .style("flex: 2 1 220px; min-width: 0")
            )
            compatible_only = (
                ui.checkbox("강화학습 후보만", value=False)
                .mark("validation-rl-only")
            )
            refresh = ui.button("모델 새로고침", icon="refresh").props("outline no-caps")
        shared_status = ui.label().classes("subtle break-words")
        summary = ui.label().classes("subtle break-words").props('aria-live="polite"')
        trends = ModelTrends(region, open_from_trend)
    with ui.element("main").classes("catalog-layout validation-layout"):
        with ui.element("section").classes("dashboard-card"):
            workspace_heading("모델 목록", "view_list")
            model_list = ui.column().classes("w-full gap-0 catalog-list")
        with ui.column().classes("w-full min-w-0 gap-4"):
            with ui.element("section").classes("w-full dashboard-card"):
                detail = ui.column().classes("w-full gap-2")
            fixed = ui.column().classes("w-full")
            results = ui.column().classes("w-full")

    comparison_metric = "mae"

    def remember_metric(value: str) -> None:
        nonlocal comparison_metric
        comparison_metric = value

    def in_group(item: ModelRun) -> bool:
        link = item.manifest.get("workflow_experiment")
        return group_filter.value == "*" or bool(
            link and link["group_id"] == group_filter.value
        )

    def draw_results(preferred: str | None = None) -> None:
        all_reports = new_reports | stored
        results.clear()
        by_identity = {model.identity: model for model in models if in_group(model)}
        if group_filter.value != "*":
            all_reports = {
                key: report
                for key, report in all_reports.items()
                if ":" in key and key.split(":")[1] in by_identity
            }
        with results:
            comparison_panel(
                {key: report for key, (_, report) in all_reports.items()},
                {key: label for key, (label, _) in all_reports.items()},
                preferred,
                initial_metric=comparison_metric,
                on_metric_change=remember_metric,
                models={
                    k: by_identity.get(k.split(":")[1]) for k in all_reports if ":" in k
                },
            )

    def select_model(item: ModelRun) -> None:
        nonlocal selected
        if busy or scanning or item.identity not in model_buttons:
            return
        if selected and selected.identity in model_buttons:
            model_buttons[selected.identity].props("aria-pressed=false")
        selected = item
        model_buttons[item.identity].props("aria-pressed=true")
        draw_detail()
        draw_results(saved_key(item))

    def matches_filters(item):
        return (
            in_group(item)
            and operator_filter.value in ("all", operator_key(item))
            and (not compatible_only.value or saved_model(item).compatible)
        )

    def draw_list() -> None:
        names = model_labels(models)
        visible = [
            item
            for item in models
            if matches_filters(item)
        ]
        trends.update([
            (item, stored[saved_key(item)][1]) for item in visible if saved_key(item) in stored
        ])
        model_list.clear()
        model_buttons.clear()
        with model_list:
            if not visible:
                with ui.element("div").classes("w-full p-2"):
                    empty_state("조건에 맞는 모델이 없습니다.", "filter_alt_off")
            for item in visible:
                with ui.column().classes("model-list-row w-full gap-1"):
                    pressed = str(selected is not None and selected.identity == item.identity).lower()
                    model_buttons[item.identity] = (
                        ui.button(
                            names[item.identity], icon="analytics",
                            on_click=partial(select_model, item),
                        )
                        .props(f"flat no-caps align=left aria-pressed={pressed}")
                        .classes("catalog-choice w-full min-w-0")
                        .mark(f"select-{item.identity}")
                    )
                    check = saved_model(item)
                    ui.badge(check.label, color="teal" if check.compatible else "grey-7").classes("mx-3")
                    ui.label(
                        f"{item.operator.label} · {item.source} · {profile_label(item.profile, labels, region=item.region)}"
                    ).classes("subtle px-3 pb-1")

    def change_operator() -> None:
        nonlocal selected
        draw_list()
        if (
            not (busy or scanning)
            and selected
            and not matches_filters(selected)
        ):
            selected = None
            draw_detail()

    def change_group() -> None:
        change_operator()
        if not scanning:
            draw_results(saved_key(selected) if selected else None)

    def draw_detail() -> None:
        nonlocal update_submit
        update_submit = None
        detail.clear()
        item = selected
        with detail:
            workspace_heading("모델 상세정보", "query_stats")
            if item is None:
                empty_state("목록에서 검증할 모델을 선택하세요.", "ads_click")
                return
            ui.label(f"실행 제목 · {item.title}").classes("font-bold break-all")
            check = saved_model(item)
            ui.label(check.describe()).classes("text-sm break-all")
            if check.compatible:
                first = model_period(item)
                ui.label(
                    (f"기간상 첫 후보 {first}" if first else "사용 월 기록 확인 필요")
                    + " · 월별 입력과 기간 근거는 실행 시 확인 · 운영 API 별도 검증"
                ).classes("subtle")
            if item.region == DAEJEON:
                ui.label(f"정답 정책 · {daejeon_policy.label(item.manifest.get('target_basis'))}")
            else:
                from ai_backend.training.seoul_weight import weight_label
                if label := weight_label(item.manifest):
                    ui.label(label.removeprefix(" · "))
            if item.description:
                ui.label("실행 설명").classes("subtle")
                ui.label(item.description).classes(
                    "w-full whitespace-pre-wrap text-sm"
                ).style("overflow-wrap: anywhere").mark("model-description")
            ui.label(f"실행자 · {item.operator.label}").classes("text-sm break-all")
            ui.label(
                f"{ALGORITHMS[item.algorithm]} · {item.source} · "
                f"{profile_label(item.profile, labels, region=item.region)}"
            )
            if link := item.manifest.get("workflow_experiment"):
                ui.label(
                    f"실험 그룹 · {link['group_id']} · {link['experiment_id']}"
                ).classes("subtle break-all")
            if item.training_features is not None:
                selected_labels = ", ".join(
                    labels.get(key, SEOUL_TRAINING_LABELS.get(key, key))
                    for key in item.training_features
                )
                ui.label(f"학습 피처 · {selected_labels or '필수 입력만'}").classes(
                    "subtle break-all"
                )
            if created := item.manifest.get("created_at_kst"):
                ui.label(f"생성 시각 · {created}").classes("subtle")
            with ui.expansion("실행 ID와 저장 위치", icon="folder").classes("w-full"):
                ui.label(f"모두타 실행 ID · {item.version}").classes("subtle break-all")
                if mlflow_run := item.manifest.get("mlflow_run_id"):
                    ui.label(f"MLflow 실행 ID · {mlflow_run}").classes(
                        "subtle break-all"
                    )
                ui.label(str(item.folder)).classes("subtle break-all")
            origin = item.manifest.get("tuning_origin")
            if has_trial_reference(origin):
                ui.label(
                    f"원본 Study · {origin['study_id']} · Trial #{origin['trial_number']}"
                ).classes("font-semibold break-all").mark("model-study-origin")
                ui.label(f"Study UUID · {origin['study_uuid']}").classes(
                    "subtle break-all"
                )
                digest = origin.get("share_digest")
                if isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
                    ui.label(f"공유 Study SHA-256 · {digest}").classes(
                        "subtle break-all"
                    )
                    if open_tuning_origin is not None and get_drive() is not None:
                        ui.button(
                            "Drive 원본 Study 열기",
                            icon="open_in_new",
                            on_click=partial(open_tuning_origin, origin),
                        ).props("outline no-caps").mark("open-origin-study")
            for label, months in (
                ("학습 월", item.training_months),
                ("기존 검증 월", item.validation_months),
            ):
                ui.label(f"{label} · {', '.join(months) or '기록 없음'}").classes(
                    "text-sm"
                )
            try:
                selection_months = model_selection_months(item)
                if study_months := item.tuning_validation_months:
                    ui.label(f"튜닝 검증 월 · {', '.join(study_months)}").classes(
                        "text-sm"
                    )
            except ValueError:
                selection_months = ()
                ui.label("튜닝 검증 월 기록을 확인할 수 없습니다.").classes("subtle")
            settings_panel(item, load_settings)
            training_panel(item, stored.get(saved_key(item), ("", {}))[1])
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
                    ui.label(
                        f"{item.horizon.model_labels[target]} · {file.name}"
                    ).classes("text-sm break-all")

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
                if Path(path)
                in {
                    regional_output(item.horizon.dataset_root(output_dir), region),
                    *([item.horizon.dataset_root(shared_training_dir(get_drive(),region))] if get_drive() else []),
                }
            }
            choices = {path: label for path, (label, months) in roots.items() if months}

            def realtime_features(month):
                locations = {}
                for path, (label, _) in roots.items():
                    folder = Path(path)
                    if item.profile != "legacy":
                        folder /= item.profile
                    features = folder / month / "features.parquet"
                    if features.is_file() and features.with_name("manifest.json").is_file():
                        locations[str(features)] = label
                return locations

            realtime_validation_panel(
                item,
                get_drive,
                realtime_features,
                evaluation,
                lambda: selected is item and not (busy or scanning or evaluation.running),
            )
            if not choices:
                ui.label(
                    "이 모델의 학습 기간 이후에 같은 피처 조합으로 생성된 검증 월이 필요합니다."
                ).classes("subtle")
                return
            ui.separator()
            kind = (
                ui.select(
                    {"revalidation": "일반 재검증", "independent_test": "독립 테스트"},
                    value="revalidation",
                    label="평가 종류",
                )
                .props("outlined dense")
                .classes("w-full")
                .mark("evaluation-kind")
            )
            recorded_metric = item.manifest.get("selection_metric")
            default_metric = (
                recorded_metric
                if recorded_metric in tuple(EVALUATION_METRICS)
                else "mae"
            )
            metric = (
                ui.select(
                    EVALUATION_METRICS,
                    value=default_metric,
                    label="기록할 평가 지표",
                )
                .props("outlined dense")
                .classes("w-full")
                .mark("evaluation-metric")
            )
            location = (
                ui.select(choices, value=next(iter(choices)), label="검증 학습셋 위치")
                .props("outlined dense")
                .classes("w-full")
            )
            with ui.row().classes("w-full gap-2"):
                start = (
                    ui.select([], label="검증 시작 월")
                    .mark("evaluation-start-month")
                    .props("outlined dense")
                    .classes("flex-1 min-w-[130px]")
                )
                end = (
                    ui.select([], label="검증 종료 월")
                    .props("outlined dense")
                    .classes("flex-1 min-w-[130px]")
                )
            range_note = (
                ui.label()
                .classes("subtle")
                .props('aria-live="polite"')
                .mark("evaluation-period-note")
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

        def available_months() -> tuple[str, ...]:
            return tuple(
                month
                for month in roots.get(location.value, ("", ()))[1]
                if allowed_evaluation_month(region, month, kind.value)
            )

        def can_evaluate() -> bool:
            available = available_months()
            if region == DAEJEON and not available:
                range_note.set_text(
                    "대전 재검증은 2025-07~12, 독립 테스트는 2026-01~06 학습셋이 필요합니다."
                )
                return False
            if kind.value == "independent_test":
                if not selection_months:
                    range_note.set_text(
                        "모델 선택에 사용한 검증 월 기록이 있어야 독립 테스트를 실행할 수 있습니다."
                    )
                    return False
                boundary = max((*item.training_months, *selection_months))
                guidance = (
                    f"독립 테스트에는 모델 선택이 끝난 {boundary} 이후 월을 사용합니다."
                )
                if not any(month > boundary for month in available):
                    range_note.set_text(
                        f"{guidance} 이 위치에 해당 월의 학습셋이 없습니다."
                    )
                    return False
            else:
                guidance = "일반 재검증에서는 학습 종료 이후의 기존 검증 월을 다시 평가할 수 있습니다."
            if region == DAEJEON:
                guidance = "대전 재검증은 2025-07~12, 독립 테스트는 2026-01~06입니다. 대여·반납 오차를 평가합니다."
            if not (start.value and end.value):
                range_note.set_text(guidance)
                return False
            try:
                evaluation_months(
                    item,
                    start.value,
                    end.value,
                    set(available),
                    evaluation_kind=kind.value,
                )
            except ValueError as exc:
                range_note.set_text(str(exc))
                return False
            range_note.set_text(guidance)
            return True

        def update_button() -> None:
            submit.set_enabled(
                can_evaluate() and not (busy or scanning or evaluation.running)
            )

        def choose_months() -> None:
            options = available_months()
            if kind.value == "independent_test":
                prior = selection_months
                options = tuple(
                    month
                    for month in options
                    if prior and month > max((*prior, *item.training_months))
                )
                previous = options[:1]
            else:
                previous = tuple(
                    month for month in item.validation_months if month in options
                )
                if region == DAEJEON and not previous:
                    previous = options[:1]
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
                or not can_evaluate()
            ):
                return
            client = ui.context.client
            task = evaluation.start(
                f"{item.label} · {first} ~ {last}",
                partial(
                    evaluate_saved_model,
                    item,
                    Path(path),
                    first,
                    last,
                    evaluation_kind=kind.value,
                    selection_metric=metric.value,
                    record_to=models_dir,
                    operator=operator,
                    share_drive=get_drive(),
                ),
            )
            if task is None:
                update_button()
                return
            busy = True
            update_button()
            for element in (
                refresh,
                operator_filter,
                group_filter,
                compatible_only,
                kind,
                metric,
                location,
                start,
                end,
            ):
                element.disable()
            bar.set_visibility(True)
            status.set_text("")
            try:
                report = await shield(task)
                if client.is_deleted:
                    return
                evaluation_id = report["evaluation_id"]
                key = f"evaluated:{item.identity}:{evaluation_id}"
                phase = "독립 테스트" if kind.value == "independent_test" else "재검증"
                label = evaluation_label(
                    model_labels(models)[item.identity],
                    phase,
                    first,
                    last,
                    operator,
                    evaluation_id,
                )
                new_reports[key] = (label, report)
                message = f"{phase} {evaluation_summary(report)} · 요청 {first} ~ {last}"
                if warning := report.get("record_warning"):
                    message += f" · 로컬 결과 저장됨 · {warning}"
                status.set_text(message)
                remember_metric(metric.value)
                draw_results(key)
            except MemoryError as exc:
                if not client.is_deleted:
                    reason = str(exc) or "메모리 부족"
                    status.set_text(f"검증 실패 · 요청 {first} ~ {last} · {reason}")
            except (
                *HISTORY_ERRORS,
                ImportError,
                TypeError,
                ValueError,
                duckdb.Error,
                LightGBMError,
            ) as exc:
                if not client.is_deleted:
                    status.set_text(f"검증 실패 · {exc}")
            finally:
                busy = False
                if not client.is_deleted:
                    bar.set_visibility(False)
                    for element in (
                        refresh,
                        operator_filter,
                        group_filter,
                        compatible_only,
                        kind,
                        metric,
                        location,
                        start,
                        end,
                    ):
                        element.enable()
                    update_button()

        kind.on_value_change(choose_months)
        location.on_value_change(choose_months)
        start.on_value_change(update_button)
        end.on_value_change(update_button)
        submit.on_click(validate)
        update_submit = update_button
        choose_months()

    def set_q04_busy(active: bool) -> None:
        nonlocal busy
        busy = active
        refresh.set_enabled(not active)
        operator_filter.set_enabled(not active)
        group_filter.set_enabled(not active)
        compatible_only.set_enabled(not active)
        if update_submit is not None:
            update_submit()

    async def reload() -> None:
        nonlocal models, dataset_roots, stored, selected, scanning, labels
        if scanning or busy:
            return
        scanning = True
        if update_submit is not None:
            update_submit()
        refresh.disable()
        operator_filter.disable()
        group_filter.disable()
        compatible_only.disable()
        drive = get_drive()
        summary.set_text("모델 목록 확인 중…")
        try:
            scanned = await run.io_bound(
                scan_validation_sources, models_dir, output_dir, drive, region=region
            )
            catalog = await run.io_bound(read_catalog, drive, region)
            scanned_labels = catalog.labels() | await run.io_bound(
                custom_labels, drive, region=region
            )
            shared = shared_artifact_dir(drive, "models", region) if drive else None
            models, unavailable, dataset_roots, stored = scanned
            labels = scanned_labels
        except (OSError, ValueError) as exc:
            summary.set_text(f"모델 목록을 읽지 못했습니다. {exc}")
            return
        finally:
            scanning = False
            refresh.enable()
            operator_filter.enable()
            group_filter.enable()
            compatible_only.enable()
            if update_submit is not None:
                update_submit()
        if selected:
            selected = next(
                (item for item in models if item.folder == selected.folder), None
            )
        detail_text = (
            f"공유 폴더 · {shared}"
            if drive
            else "공유 Drive 경로는 데이터 목록·생성 탭에서 설정하세요."
        )
        skipped = f" · 확인이 필요한 실행 {unavailable}개" if unavailable else ""
        summary.set_text(
            f"{REGION_LABELS[region]} · 조회된 모델 {len(models)}개{skipped} · {detail_text}"
        )
        options = {"all": "전체 실행자"}
        for item in models:
            options.setdefault(operator_key(item), item.operator.label)
        groups = {"*": "전체 실험 그룹"}
        for item in models:
            if link := item.manifest.get("workflow_experiment"):
                groups.setdefault(link["group_id"], link["group_id"])
        group_filter.set_options(
            groups, value=group_filter.value if group_filter.value in groups else "*"
        )
        if selected and not matches_filters(selected):
            selected = None
        current_filter = operator_filter.value
        operator_filter.set_options(
            options, value=current_filter if current_filter in options else "all"
        )
        draw_list()
        draw_detail()
        fixed.clear()
        if region == SEOUL:
            with fixed:
                q04_panel(
                    models,
                    dataset_roots,
                    get_drive,
                    evaluation,
                    operator,
                    can_start=lambda: not (scanning or busy),
                    on_busy_change=set_q04_busy,
                )
        draw_results(saved_key(selected) if selected else None)

    last_running = None

    def sync_evaluation():
        nonlocal last_running
        if evaluation.label:
            shared_status.set_text(f"{evaluation.label} · {evaluation.message}")
        if evaluation.running != last_running:
            last_running = evaluation.running
            if update_submit:
                update_submit()

    ui.timer(0.2, sync_evaluation)
    refresh.on_click(reload)
    compatible_only.on_value_change(change_operator)
    operator_filter.on_value_change(change_operator)
    group_filter.on_value_change(change_group)
    summary.set_text("공유 Drive와 설정 모델 폴더에서 학습 실행을 조회합니다.")
    draw_detail()
    draw_results()
    return reload


def operator_key(item: ModelRun) -> str:
    return f"id:{item.operator.id}" if item.operator.id else "unrecorded"
