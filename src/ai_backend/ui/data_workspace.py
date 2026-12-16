"""Show the dataset catalog and run the monthly dataset builder from NiceGUI."""

import csv
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from zipfile import BadZipFile

import duckdb
from nicegui import run, ui

from ai_backend.features.build_monthly_dataset import (
    BuildStage,
    build_monthly_dataset,
)
from ai_backend.features.custom_features import CustomFeature, load_custom_features
from ai_backend.features.dataset_catalog import (
    MONTH_PATTERN,
    CatalogEntry,
    feature_profile,
    list_datasets,
    preview_row,
    shared_training_dir,
)
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.monthly_inputs import MonthInputs, find_month_inputs
from ai_backend.features.monthly_quality import read_quality, read_report
from ai_backend.features.regions import SEOUL, region_options
from ai_backend.features.registry import (
    DEFAULT_FEATURES,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
    RENTAL_COUNTS,
    REQUIRED_LABELS,
)
from ai_backend.ui.custom_feature_form import custom_feature_button

DRIVE_STORAGE_KEY = "moduta-drive-root"
STAGE_LABELS = {
    BuildStage.INPUTS: "입력 확인",
    BuildStage.FEATURES: "피처 생성",
    BuildStage.TARGETS: "정답 생성",
    BuildStage.QUALITY: "품질 검사",
    BuildStage.SAVE: "파일 저장",
}
COLUMN_MEANINGS = {
    "station_no": "따릉이 대여소 번호",
    "prediction_at_kst": "예측 기준 시각 (한국시간)",
    "snapshot_month": "대여소 기준판의 기준월",
    "nx": "기상청 격자 X 좌표",
    "ny": "기상청 격자 Y 좌표",
    "weekday": "요일 (월요일 1, 일요일 7)",
    "slot_10min": "하루 중 10분 구간 번호 (00:00은 0, 23:50은 143)",
    "target_rental_0_30": "기준 시각 후 0~30분 실제 대여 건수",
    "target_return_0_30": "기준 시각 후 0~30분 실제 반납 건수",
    "target_rental_30_60": "기준 시각 후 30~60분 실제 대여 건수",
    "target_return_30_60": "기준 시각 후 30~60분 실제 반납 건수",
    "is_holiday": "공휴일 여부",
    "holiday_name": "공휴일 이름",
    "is_substitute_holiday": "대체공휴일 여부",
    "temperature_c": "기온 (°C)",
    "precipitation_1h_mm": "1시간 강수량 (mm)",
    "relative_humidity_pct": "상대습도 (%)",
    "wind_speed_ms": "풍속 (m/s)",
    "precipitation_type": "강수형태 코드 (비·눈 등)",
    "bus_avg_boardings": "같은 요일·시간대의 주변 버스 평균 승차 인원",
    "bus_avg_alightings": "같은 요일·시간대의 주변 버스 평균 하차 인원",
    "subway_avg_boardings": "같은 요일·시간대의 주변 지하철 평균 승차 인원",
    "subway_avg_alightings": "같은 요일·시간대의 주변 지하철 평균 하차 인원",
    "nearby_scheduled_event_count": "대여소 주변의 당일 예정 행사 수",
    "sdot_avg_visitors": "가장 가까운 S-DoT 센서의 과거 같은 요일·10분대 평균 방문자 수",
    "sdot_observation_count": "S-DoT 평균에 사용한 실제 관측 수",
    "sensor_id": "센서 위치표의 방문자 센서코드",
    "available_on": "대여소 위치를 적용할 수 있는 최초 날짜",
}


def quality_view(report: dict, manifest: dict) -> None:
    ui.label(
        f"대여소 {report['stations']:,}곳 · 연결된 정답 {report['matched_target_rows']:,}행"
    ).classes("text-sm")
    ui.label(
        f"피처 없는 날 {len(report['missing_feature_days'])}일 · 유효 정답 없는 날 {len(report['missing_target_days'])}일"
    ).classes("text-sm")
    ui.label(f"데이터셋 ID · {report['dataset_id']}").classes("subtle break-all")
    with ui.expansion("학습셋 품질", icon="rule").classes("w-full"):
        for label, field in (
            ("피처 없는 날짜", "missing_feature_days"),
            ("유효 정답 없는 날짜", "missing_target_days"),
        ):
            if days := report[field]:
                ui.label(f"{label} · {', '.join(map(str, days))}").classes(
                    "text-sm break-words"
                )
        for label, field in (
            ("정답 확보율", "target_coverage"),
            ("피처 결측률", "feature_missing"),
        ):
            ui.label(label).classes("font-semibold text-sm")
            for column, metric in report[field].items():
                ui.label(
                    f"{column} · {metric['pct']:.2f}% ({metric['count']:,}행)"
                ).classes("text-sm break-all")
    code = manifest.get("code")
    sources = manifest.get("source_versions")
    if isinstance(code, dict) and isinstance(sources, list):
        with ui.expansion("생성 코드와 입력 버전", icon="history").classes("w-full"):
            status = " · 작업 트리 변경 포함" if code.get("dirty") else ""
            ui.label(f"Git 커밋 · {code.get('commit') or '미기록'}{status}").classes(
                "text-sm break-all"
            )
            for source in sources:
                if isinstance(source, dict) and "path" in source and "sha256" in source:
                    ui.label(str(source["path"])).classes("text-sm break-all")
                    ui.label(f"SHA-256 · {source['sha256']}").classes(
                        "subtle break-all"
                    )


def dataset_workspace(
    drive: Path | None,
    output_dir: Path,
    region_field: ui.select,
    on_generated: Callable[[str], None],
    on_source_changed: Callable[[Path | None, str, dict[str, str] | None], None],
) -> None:
    entries: list[CatalogEntry] = []
    connected_root: Path | None = None
    selected_region = SEOUL
    selected_key: str | None = None
    preview_picker: ui.select | None = None
    month_inputs: MonthInputs | None = None
    recipes = {}
    catalog = read_catalog(None, SEOUL)
    choice_request = 0
    reload_request = 0
    busy = False
    preferred = set(DEFAULT_FEATURES)
    completed: set[tuple[str, str]] = set()
    feature_boxes: list[ui.checkbox] = []
    with ui.element("main").classes("catalog-layout"):
        with ui.element("section").classes("dashboard-card"):
            ui.html("<h2>데이터 목록 및 생성</h2>").classes("catalog-title")
            with ui.row().classes("w-full items-center gap-2"):
                drive_field = (
                    ui.input("공유 Drive의 bike-ai 폴더", value=str(drive or ""))
                    .props("outlined dense")
                    .classes("flex-1 min-w-[200px]")
                )
                refresh = ui.button("목록 새로고침", icon="refresh").props(
                    "outline no-caps"
                )
            connection_text = ui.label().classes("subtle").props('aria-live="polite"')
            with ui.row().classes("w-full items-center gap-2") as generation_controls:
                month_field = (
                    ui.select([], label="생성할 월")
                    .props("outlined dense")
                    .classes("w-36")
                )
                generate = (
                    ui.button("월별 데이터셋 생성", icon="play_arrow")
                    .props("unelevated no-caps")
                    .disable()
                )
            with ui.column().classes("w-full gap-2") as build_status:
                build_text = (
                    ui.label()
                    .classes("font-semibold")
                    .props('role="status" aria-live="polite"')
                )
                with ui.row().classes("w-full gap-1 no-wrap"):
                    build_bars = {
                        step: ui.linear_progress(value=0, show_value=False)
                        .props(f'rounded size="7px" aria-label="{label}"')
                        .classes("flex-1")
                        for step, label in STAGE_LABELS.items()
                    }
                build_detail = ui.label().classes("subtle break-all")
            build_status.set_visibility(False)
            input_box = ui.column().classes("w-full gap-1")
            duplicate_status = ui.label().classes("subtle").props('aria-live="polite"')
            regional_notice = ui.label(
                "학습셋 생성·학습·성능 검증은 서울에서 사용할 수 있어요."
            ).classes("subtle")
            regional_notice.set_visibility(False)
            recipe_box = ui.column().classes("w-full gap-1")
            ui.separator()
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.label("보유 데이터").classes("font-bold")
                filter_kind = ui.toggle(
                    ["전체", "학습", "정제", "원본"], value="전체"
                ).props("dense no-caps")
            table = ui.column().classes("w-full gap-0 catalog-list")
        with ui.element("section").classes("dashboard-card"):
            detail = ui.column().classes("w-full gap-3")

    def clear_detail() -> None:
        nonlocal selected_key, preview_picker
        selected_key = preview_picker = None
        detail.clear()
        with detail:
            ui.html("<h2>데이터 상세</h2>").classes("catalog-title")
            ui.label("목록에서 데이터를 선택하세요.").classes("subtle")

    def recipe_names(recipe: CustomFeature) -> tuple[str, ...]:
        if connected_root is not None:
            try:
                return tuple(
                    path.relative_to(connected_root).as_posix()
                    for path in recipe.source_paths(connected_root)
                )
            except (OSError, ValueError):
                pass
        return recipe.files

    def show_recipes() -> None:
        recipe_box.clear()
        if catalog.groups:
            with (
                recipe_box,
                ui.expansion("지역별 피처 묶음", icon="list").classes("w-full"),
            ):
                for group in catalog.groups.values():
                    ui.label(group["label"]).classes("font-semibold")
                    ui.label("열 · " + ", ".join(group["columns"])).classes("subtle")
                    if group["sources"]:
                        ui.label(
                            "입력 · "
                            + ", ".join(
                                catalog.sources[key].name for key in group["sources"]
                            )
                        ).classes("subtle")
        if not recipes:
            return
        with (
            recipe_box,
            ui.expansion("등록한 사용자 피처", icon="list").classes("w-full"),
        ):
            for recipe in recipes.values():
                ui.label(recipe.label).classes("font-semibold")
                ui.label("수치 열 · " + ", ".join(recipe.values)).classes(
                    "subtle break-words"
                )
                for filename in recipe_names(recipe):
                    ui.label(filename).classes("subtle break-all")

    clear_detail()

    async def show_detail(
        entry: CatalogEntry, *, preferred_file: str | None = None
    ) -> None:
        nonlocal selected_key, preview_picker
        if entry not in entries or region_field.value != selected_region:
            return
        selected_key = entry.selection_key
        preview_picker = None
        detail.clear()
        with detail:
            ui.html("<h2>데이터 상세</h2>").classes("catalog-title")
            ui.label(entry.name).classes("text-lg font-bold break-words")
            ui.label(entry.description).classes("text-sm leading-relaxed")
            if entry.metadata_only:
                return
            if entry.source_url:
                ui.link("데이터 제공처", entry.source_url, new_tab=True).classes(
                    "text-sm"
                )
            ui.label(f"수록 기간 · {entry.period}").classes("subtle")
            if not entry.files:
                ui.label("현재 연결된 폴더에 표시할 파일이 없습니다.").classes("subtle")
                return
            names = {
                str(path): path.relative_to(connected_root).as_posix()
                if connected_root and path.is_relative_to(connected_root)
                else f"{path.parent.name}/{path.name}"
                for path in entry.files
            }
            selected_file = (
                ui.select(
                    names,
                    value=preferred_file
                    if preferred_file in names
                    else str(entry.files[-1]),
                    label="예시 행을 읽을 파일",
                )
                .props("outlined dense options-dense")
                .classes("w-full min-w-0")
            )
            preview_picker = selected_file
            if entry.kind in ("원본", "정제") and connected_root is not None:
                original = {
                    path.relative_to(connected_root).as_posix() for path in entry.files
                }
                for recipe in recipes.values():
                    if original.intersection(recipe_names(recipe)):
                        ui.label(f"등록한 피처 · {recipe.label}").classes("text-sm")
                custom_feature_button(
                    connected_root,
                    selected_region,
                    entry.files,
                    lambda: selected_file.value,
                    feature_registered,
                )
            if entry.kind == "학습" and selected_region == SEOUL and connected_root:
                folder = entry.files[0].parent.resolve()
                if folder.is_relative_to(
                    output_dir.resolve()
                ) and not folder.is_relative_to(
                    shared_training_dir(connected_root).resolve()
                ):
                    root = connected_root

                    async def share_existing() -> None:
                        share.disable()
                        share_status.set_text("공유 Drive에 복사 중…")
                        try:
                            published = await run.io_bound(
                                publish_monthly_dataset, folder, output_dir, root
                            )
                        except (OSError, ValueError) as exc:
                            if not share_status.is_deleted:
                                share_status.set_text(f"Drive 공유 실패 · {exc}")
                        else:
                            if not share_status.is_deleted:
                                share_status.set_text(f"Drive 공유 완료 · {published}")
                            if root == connected_root and selected_region == SEOUL:
                                await reload_entries()
                                on_generated(folder.parent.name)
                        finally:
                            if not share.is_deleted:
                                share.enable()

                    share = ui.button(
                        "Drive에 공유", icon="cloud_upload", on_click=share_existing
                    )
                    share.props("outline no-caps")
                    share_status = (
                        ui.label()
                        .classes("subtle break-all")
                        .props('aria-live="polite"')
                    )
            row_box = ui.column().classes("w-full gap-0")
            quality_box = ui.column().classes("w-full gap-1")
        request_id = 0

        async def load_row() -> None:
            nonlocal request_id
            request_id += 1
            current_request = request_id
            selected = selected_file.value
            if selected not in names:
                return
            row_box.clear()
            with row_box:
                ui.label("실제 한 행 읽는 중…").classes("subtle")
            try:
                source, row = await run.io_bound(preview_row, Path(selected))
            except (OSError, ValueError, KeyError, csv.Error, BadZipFile) as exc:
                if not row_box.is_deleted and current_request == request_id:
                    row_box.clear()
                    with row_box:
                        ui.label(f"미리보기를 읽을 수 없습니다. {exc}").classes(
                            "text-sm text-negative break-all"
                        )
                return
            if row_box.is_deleted or current_request != request_id:
                return
            row_box.clear()
            with row_box:
                ui.label("실제 한 행").classes("font-bold")
                ui.label(source).classes("subtle break-all py-1")
                if not row:
                    ui.label("파일에 표시할 데이터 행이 없습니다.").classes("subtle")
                for column, value in row.items():
                    with ui.element("div").classes("preview-row"):
                        with ui.column().classes("min-w-0 gap-0"):
                            ui.label(str(column)).classes("font-semibold break-all")
                            if meaning := COLUMN_MEANINGS.get(column):
                                ui.label(meaning).classes("subtle")
                        ui.label("NULL" if value is None else str(value)).classes(
                            "break-all"
                        )

        selected_file.on_value_change(load_row)
        await load_row()
        if entry.kind == "학습" and not quality_box.is_deleted:
            report = await run.io_bound(
                read_quality, entry.files[0].with_name("quality.json")
            )
            if report:
                manifest = await run.io_bound(
                    read_report, entry.files[0].with_name("manifest.json")
                )
                if not quality_box.is_deleted:
                    with quality_box:
                        quality_view(report, manifest)

    def show_entries() -> None:
        table.clear()
        linked = (
            {
                connected_root / name
                for recipe in recipes.values()
                for name in recipe_names(recipe)
            }
            if connected_root
            else set()
        )
        visible = [
            entry
            for entry in entries
            if (entry.files or entry.metadata_only)
            and filter_kind.value in ("전체", entry.kind)
        ]
        with table:
            with ui.element("div").classes("catalog-list-row catalog-list-head"):
                for label in ("데이터", "구분", "수록 기간", "파일"):
                    ui.label(label)
            if not visible:
                ui.label("표시할 데이터가 없습니다.").classes("subtle p-3")
            for entry in visible:
                with ui.element("div").classes("catalog-list-row"):
                    ui.button(entry.name, on_click=partial(show_detail, entry)).props(
                        "flat no-caps align=left"
                    ).classes("justify-start text-left min-w-0")
                    suffix = ""
                    if not entry.registered:
                        suffix = (
                            " · 피처 연결됨"
                            if linked.intersection(entry.files)
                            else " · 미등록"
                        )
                    ui.label(entry.kind + suffix).classes("subtle break-words")
                    ui.label(entry.period).classes("text-sm break-words")
                    ui.label(
                        "—" if entry.metadata_only else str(len(entry.files))
                    ).classes("subtle")

    def selected_groups() -> tuple[str, ...]:
        if month_inputs is None:
            return ()
        return tuple(
            key
            for key in (*FEATURE_LABELS, *month_inputs.custom)
            if key in month_inputs.files and key in preferred
        )

    def update_generate() -> None:
        ready = (
            region_field.value == selected_region == SEOUL
            and month_inputs is not None
            and not month_inputs.missing_required
        )
        exists = (feature_profile(selected_groups()), month_field.value) in completed
        generate.set_enabled(ready and not busy and not exists)
        duplicate_status.set_text(
            "이 월의 같은 피처 조합이 이미 생성됐습니다." if ready and exists else ""
        )

    def select_feature(key: str, value: bool) -> None:
        if value:
            preferred.add(key)
        else:
            preferred.discard(key)
        update_generate()

    def show_month_inputs(message: str = "") -> None:
        input_box.clear()
        feature_boxes.clear()
        with input_box:
            ui.label("사용 가능 입력").classes("font-bold")
            if message:
                ui.label(message).classes("subtle")
                return
            if month_inputs is None:
                return
            if month_inputs.missing_required:
                labels = ", ".join(
                    REQUIRED_LABELS[key] for key in month_inputs.missing_required
                )
                ui.label(f"필수 입력을 사용할 수 없습니다. {labels}").classes(
                    "text-negative text-sm"
                )
            extra = {key: recipe.label for key, recipe in month_inputs.custom.items()}
            for key, title in (REQUIRED_LABELS | FEATURE_LABELS | extra).items():
                if key not in month_inputs.files:
                    if reason := month_inputs.custom_errors.get(key):
                        ui.label(f"{title} · {reason}").classes(
                            "subtle text-sm break-words"
                        )
                    continue
                required = key in REQUIRED_LABELS
                title = catalog.labels().get(key, title)
                checkbox = ui.checkbox(title, value=required or key in preferred).props(
                    "dense"
                )
                if required:
                    checkbox.disable()
                else:
                    feature_boxes.append(checkbox)
                    checkbox.set_enabled(not busy)
                    checkbox.on_value_change(
                        lambda event, feature=key: select_feature(feature, event.value)
                    )
                with ui.column().classes("w-full gap-1 pl-7 pb-2"):
                    recipe = month_inputs.custom.get(key)
                    paths = (
                        month_inputs.files[key][:-1]
                        if recipe
                        else month_inputs.files[key]
                    )
                    for path in paths:
                        ui.label(f"파일 · {path.parent.name}/{path.name}").classes(
                            "subtle break-all"
                        )
                    if key == "rentals":
                        evidence = month_inputs.files.get("target_evidence", ())
                        ui.label(
                            "정답 근거 · " + ", ".join(path.name for path in evidence)
                            if evidence
                            else "운영·수집 근거 없이 집계에 기록된 구간만 사용합니다."
                        ).classes("subtle break-all")
                    with ui.row().classes("w-full items-center gap-1"):
                        title = {
                            "stations": "기본 피처·키",
                            "rentals": "생성하는 정답 컬럼",
                        }
                        ui.label(title.get(key, "추가 피처 컬럼")).classes(
                            "subtle mr-1"
                        )
                        columns = (
                            dict(zip(recipe.output_columns, recipe.values, strict=True))
                            if recipe
                            else dict.fromkeys(GROUP_OUTPUT_COLUMNS[key])
                        )
                        for column, raw in columns.items():
                            with ui.row().classes(
                                "max-w-full items-baseline gap-x-2 gap-y-0 rounded bg-slate-100 px-2 py-0.5"
                            ):
                                ui.label(column).classes("font-mono text-xs break-all")
                                if meaning := raw or COLUMN_MEANINGS.get(column):
                                    ui.label(meaning).classes("text-xs")
                if key == "events":
                    ui.label(
                        "보관된 일정 기준. 당시 공개 시점은 확인되지 않았습니다."
                    ).classes("subtle pl-7")

    async def load_month_options() -> None:
        nonlocal choice_request, month_inputs
        choice_request += 1
        request = choice_request
        root, month = connected_root, month_field.value
        month_inputs = None
        update_generate()
        if selected_region != SEOUL:
            input_box.clear()
            return
        if root is None or month is None:
            show_month_inputs(
                "연결된 폴더에 월별 10분 대여·반납 집계가 없습니다."
                if root is not None and not month_field.options
                else "생성할 월을 선택하세요."
            )
            return
        show_month_inputs("선택한 월의 입력을 확인하는 중…")
        try:
            discovered = await run.io_bound(find_month_inputs, root, month)
        except (OSError, ValueError, duckdb.Error) as exc:
            if request == choice_request:
                show_month_inputs(str(exc))
            return
        if request == choice_request:
            month_inputs = discovered
            show_month_inputs()
            update_generate()

    async def reload_entries() -> None:
        nonlocal entries, connected_root, completed, month_inputs
        nonlocal choice_request, reload_request, recipes, selected_region, catalog
        reload_request += 1
        request = reload_request
        choice_request += 1
        month_inputs = None
        previous_root = connected_root
        wanted = region_field.value or SEOUL
        if wanted != selected_region:
            entries = []
            table.clear()
            input_box.clear()
            recipe_box.clear()
            clear_detail()
            build_status.set_visibility(False)
            on_source_changed(connected_root, wanted, None)
        value = (drive_field.value or "").strip().strip('"')
        refresh.disable()
        region_field.disable()
        month_field.disable()
        generate.disable()
        connection_text.set_text("데이터 목록 확인 중…")
        try:
            try:
                candidate = Path(value).expanduser().resolve() if value else None
                options = await run.io_bound(region_options, candidate)
                target = wanted if wanted in options else SEOUL
                new_catalog = await run.io_bound(read_catalog, candidate, target)
                scanned = await run.io_bound(
                    list_datasets,
                    candidate,
                    output_dir,
                    region=target,
                    catalog=new_catalog,
                )
                loaded = await run.io_bound(
                    load_custom_features, candidate, region=target
                )
            except (OSError, ValueError, KeyError) as exc:
                if request != reload_request:
                    return
                scanned = await run.io_bound(list_datasets, None, output_dir)
                if request != reload_request:
                    return
                connected_root = None
                recipes = {}
                catalog = read_catalog(None, SEOUL)
                options = region_options(None)
                target = SEOUL
                connection_text.set_text(str(exc))
            else:
                if request != reload_request:
                    return
                connected_root = candidate
                recipes = loaded
                catalog = new_catalog
                if candidate:
                    ui.run_javascript(
                        f"localStorage.setItem({json.dumps(DRIVE_STORAGE_KEY)}, {json.dumps(str(candidate))})"
                    )
                else:
                    ui.run_javascript(
                        f"localStorage.removeItem({json.dumps(DRIVE_STORAGE_KEY)})"
                    )
                connection_text.set_text(
                    "Drive 연결됨 · 수록 기간은 파일 구분 또는 날짜 열 기준"
                    if candidate
                    else "Drive 폴더를 입력하면 원본·정제 목록을 볼 수 있습니다."
                )
            entries = scanned
            changed = previous_root != connected_root or selected_region != target
            selected_region = target
            if region_field.options != options or region_field.value != target:
                region_field.set_options(options, value=target)
            if changed:
                clear_detail()
                build_status.set_visibility(False)
        finally:
            if request == reload_request and not busy:
                refresh.enable()
                region_field.enable()
                month_field.enable()
        labels = catalog.labels() | {
            key: recipe.label for key, recipe in recipes.items()
        }
        on_source_changed(connected_root, selected_region, labels)
        generation_controls.set_visibility(selected_region == SEOUL)
        regional_notice.set_visibility(selected_region != SEOUL)
        completed = {
            (file.parent.parent.name, file.parent.name)
            for entry in entries
            if entry.kind == "학습"
            for file in entry.files
            if file.parent.parent.parent == output_dir
        }
        available = {
            path.stem
            for entry in entries
            if entry.kind == "정제" and selected_region == SEOUL
            for path in entry.files
            if connected_root is not None
            and path.parent == connected_root / RENTAL_COUNTS
            and MONTH_PATTERN.fullmatch(path.stem)
        }
        chosen = month_field.value if month_field.value in available else None
        if changed:
            chosen = None
        unchanged = month_field.value == chosen
        month_field.set_options(sorted(available), value=chosen)
        show_entries()
        show_recipes()
        if selected_key is not None:
            # 스캔 도중 사용자가 바꾼 선택도 완료 시점의 최신 목록에 연결한다.
            selected = next(
                (
                    entry
                    for entry in entries
                    if entry.selection_key == selected_key
                    and (entry.files or entry.metadata_only)
                ),
                None,
            )
            if selected is None:
                clear_detail()
            else:
                await show_detail(
                    selected,
                    preferred_file=preview_picker.value
                    if preview_picker is not None
                    else None,
                )
                if request != reload_request:
                    return
        if unchanged:
            await load_month_options()

    async def feature_registered(key: str) -> None:
        preferred.add(key)
        await reload_entries()

    async def change_region() -> None:
        if region_field.value != selected_region and not busy:
            await reload_entries()

    async def generate_month() -> None:
        nonlocal busy
        root, month = connected_root, month_field.value
        if (
            busy
            or region_field.value != SEOUL
            or selected_region != SEOUL
            or root is None
            or month is None
            or month_inputs is None
            or month_inputs.missing_required
        ):
            return
        selected = selected_groups()
        profile = feature_profile(selected)
        if (profile, month) in completed:
            return
        busy = True
        update_generate()
        refresh.disable()
        region_field.disable()
        month_field.disable()
        drive_field.disable()
        for checkbox in feature_boxes:
            checkbox.disable()
        updates: SimpleQueue[BuildStage] = SimpleQueue()
        active_stage = BuildStage.INPUTS
        build_detail.set_text("")
        build_status.set_visibility(True)

        def paint_bars(*, done: bool = False, failed: bool = False) -> None:
            for step, bar in build_bars.items():
                running = step == active_stage and not (done or failed)
                if running:
                    bar.props("indeterminate")
                else:
                    bar.props(remove="indeterminate")
                error = failed and step == active_stage
                bar.props("color=negative" if error else "color=primary")
                bar.set_value(float(done or error or step < active_stage))

        def show_running_stage() -> None:
            build_text.set_text(
                f"{active_stage} / {len(BuildStage)} · {month} {STAGE_LABELS[active_stage]} 중"
            )
            paint_bars()

        def poll_stage() -> None:
            nonlocal active_stage
            previous = active_stage
            try:
                while True:
                    active_stage = updates.get_nowait()
            except Empty:
                pass
            if active_stage != previous:
                show_running_stage()

        show_running_stage()
        timer = ui.timer(0.15, poll_stage)
        try:
            result = await run.io_bound(
                build_monthly_dataset,
                root,
                output_dir,
                month,
                selected,
                progress=updates.put,
                **({"expected_catalog": catalog.digest} if catalog.digest else {}),
            )
        except (OSError, ValueError, duckdb.Error) as exc:
            poll_stage()
            build_text.set_text(
                f"{active_stage} / {len(BuildStage)} · {month} {STAGE_LABELS[active_stage]} 실패"
            )
            build_detail.set_text(str(exc))
            paint_bars(failed=True)
        else:
            if result is not None:
                features, targets = result
                poll_stage()
                paint_bars(done=True)
                build_text.set_text(
                    f"{len(BuildStage)} / {len(BuildStage)} · {month} 생성 완료 · "
                    f"피처 {features:,}행 · 정답 {targets:,}행"
                )
                saved = output_dir / profile / month
                quality = await run.io_bound(read_quality, saved / "quality.json")
                details = f"저장 위치 · {saved}"
                if quality:
                    details += f" · 중복 키 검사 통과 · 유효 정답 없는 날 {len(quality['missing_target_days'])}일"
                build_detail.set_text(f"{details} · 공유 Drive에 복사 중…")
                try:
                    published = await run.io_bound(
                        publish_monthly_dataset, saved, output_dir, root
                    )
                except (OSError, ValueError) as exc:
                    details += f" · Drive 공유 실패 · {exc}"
                else:
                    details += f" · Drive 공유 완료 · {published}"
                build_detail.set_text(details)
                await reload_entries()
                on_generated(profile)
        finally:
            timer.cancel()
            busy = False
            refresh.enable()
            region_field.enable()
            month_field.enable()
            drive_field.enable()
            for checkbox in feature_boxes:
                checkbox.enable()
            update_generate()

    async def initial_load() -> None:
        if reload_request:
            return
        if drive is None:
            initial_value = drive_field.value
            saved = await ui.run_javascript(
                f"return localStorage.getItem({json.dumps(DRIVE_STORAGE_KEY)})"
            )
            if reload_request or drive_field.value != initial_value:
                return
            if isinstance(saved, str):
                drive_field.set_value(saved)
        await reload_entries()

    refresh.on_click(reload_entries)
    region_field.on_value_change(change_region)
    generate.on_click(generate_month)
    filter_kind.on_value_change(show_entries)
    month_field.on_value_change(load_month_options)
    ui.timer(0, initial_load, once=True)
