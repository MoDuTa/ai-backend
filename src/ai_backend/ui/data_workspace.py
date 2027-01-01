"""Show the dataset catalog and run the monthly dataset builder from NiceGUI."""

import csv
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from time import monotonic
from zipfile import BadZipFile

import duckdb
from nicegui import run, ui

from ai_backend.features.build_monthly_dataset import BuildStage
from ai_backend.features.custom_features import CustomFeature
from ai_backend.features.dataset_catalog import (
    MONTH_PATTERN,
    CatalogEntry,
    CatalogLookup,
    feature_profile,
    list_datasets,
    preview_row,
    shared_training_dir,
)
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.features.drive_catalog import read_catalog, read_definitions
from ai_backend.features.local_data import LOCAL_NOTICE, local_profile
from ai_backend.features.monthly_inputs import MonthInputs, find_month_inputs
from ai_backend.features.monthly_quality import (
    read_quality,
    read_report,
    read_report_strict,
    validated_quality,
)
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    platform_region_options,
    region_options,
    regional_output,
)
from ai_backend.features.registry import (
    DAEJEON_PROFILE_BASIS,
    DAEJEON_PROFILE_WINDOWS,
    DEFAULT_FEATURES,
    GROUP_OUTPUT_COLUMNS,
    ND_GROUPS,
    NEIGHBOR_GROUPS,
    RECENT_GROUPS,
    RENTAL_COUNTS,
)
from ai_backend.features.sharing_policy import dataset_local_only
from ai_backend.features.station_batches import BatchProgress
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.preprocessing.asos_pressure import STATIONS as PRESSURE_STATIONS
from ai_backend.storage.filesystem import FileStore
from ai_backend.storage.inputs import input_path
from ai_backend.training import daejeon_policy
from ai_backend.training.model_c_data import TARGET_BASIS_LABELS
from ai_backend.training.prediction_horizons import (
    PredictionHorizon,
)
from ai_backend.ui.connection import logger
from ai_backend.ui.custom_feature_form import custom_feature_button
from ai_backend.ui.daejeon_policy import policy_picker
from ai_backend.ui.generation_progress import GenerationProgress, duration, size_mb
from ai_backend.ui.monthly_selection import MonthlySelection
from ai_backend.ui.tab_state import TabState
from ai_backend.ui.workspace_elements import empty_state, workspace_heading

DRIVE_STORAGE_KEY = "moduta-drive-root"
STAGE_LABELS = {
    BuildStage.INPUTS: "입력 확인",
    BuildStage.FEATURES: "피처 생성",
    BuildStage.TARGETS: "정답 생성",
    BuildStage.QUALITY: "품질 검사",
    BuildStage.SAVE: "파일 저장",
}
COLUMN_MEANINGS = {
    **{
        f"{group}_{direction}_sum_{minutes}m": (
            f"N-D {method.upper()} 이웃의 직전 {minutes}분 기록된 {label} 합계 (거래 기록 없으면 결측)"
        )
        for group, method in ND_GROUPS.items()
        for direction, label in (("rental", "대여"), ("return", "반납"))
        for minutes in (10, 30, 60)
    },
    **{
        f"{prefix}_active_neighbors_{minutes}m": (
            f"직전 {minutes}분 대여 또는 반납이 기록된 {label} 이웃 수 (0~10곳)"
        )
        for prefix, label in (
            ("nd_sd", "SD"), ("nd_od", "OD"), ("nd_dc_rental", "DC 대여"), ("nd_dc_return", "DC 반납")
        )
        for minutes in (10, 30, 60)
    },
    "nd_sd_mapped_neighbors": "예측일에 매핑된 SD 거리 이웃 수",
    "nd_od_mapped_neighbors": "적용 월에 매핑된 OD 이동 이력 이웃 수",
    "nd_dc_rental_mapped_neighbors": "적용 월에 매핑된 DC 대여 이웃 수",
    "nd_dc_return_mapped_neighbors": "적용 월에 매핑된 DC 반납 이웃 수",
    **{
        f"{method}_{direction}_sum_{minutes}m": (
            f"{method.upper()} 이웃 중 직전 {minutes}분이 관측된 곳의 {label} 건수 합계"
        )
        for method in NEIGHBOR_GROUPS
        for direction, label in (("rental", "대여"), ("return", "반납"))
        for minutes in (10, 30, 60)
    },
    "station_no": "대여소 번호",
    "model_station_id": "학습용 대여소 ID (전월 기준판)",
    "neighbor_station_no": "이웃 대여소 번호",
    "apply_month": "매핑을 적용하는 월",
    "direction": "이용 구분 (rental 대여, return 반납)",
    "basis": "집계 기준 (대전 V4는 양쪽 모두 전부 추정된 시간을 제외)",
    "case": "DC 실험 기준 번호",
    "exclude_joint": "양쪽 모두 6칸 전체가 추정인 시간 제외 여부",
    "min_hours": "필요한 최소 공통 시간 수",
    "is_default": "기본 선정 기준 충족 여부",
    "rank": "기준 대여소에서 본 이웃 순위",
    "common_hours": "두 대여소의 이용량을 모두 집계할 수 있는 시간 수",
    "correlation": "공통 시간의 피어슨 상관계수",
    "station_active_hours": "기준 대여소에서 해당 방향의 거래가 발생한 시간 수",
    "neighbor_active_hours": "이웃 대여소에서 해당 방향의 거래가 발생한 시간 수",
    "both_active_hours": "양쪽 모두 이용이 발생한 시간 수",
    "either_active_hours": "한쪽 이상 이용이 발생한 시간 수",
    "both_zero_hours": "양쪽 모두 0건인 시간 수",
    "both_zero_ratio": "공통 시간 중 양쪽 모두 0건인 비율 (0~1)",
    "hour_start_kst": "1시간 집계 구간 시작 시각 (한국시간)",
    "rental_count": "대여 건수",
    "return_count": "반납 건수",
    "recorded_slots": "거래가 기록된 10분 구간 수",
    "confirmed_zero_slots": "0건으로 확인된 10분 구간 수",
    "estimated_zero_slots": "0건으로 추정한 10분 구간 수",
    "unknown_slots": "이용량을 확인할 수 없는 10분 구간 수",
    "stations": "적용 월 기준판의 대여소 수",
    "mapped": "이웃이 한 곳 이상인 대여소 수",
    "full_top10": "이웃 10곳을 확보한 대여소 수",
    "links": "선정된 이웃 연결 수",
    "bucket_start_kst": "10분 구간 시작 시각 (한국시간)",
    "usage_status": "observed 기록, confirmed_zero 확인된 0건, estimated_zero 추정 0건, unknown 미확인",
    "experiment_rental_count": "추정 0건을 포함한 실험용 대여 건수 (미확인은 결측)",
    "experiment_return_count": "추정 0건을 포함한 실험용 반납 건수 (미확인은 결측)",
    "inventory_pair": "해당 시간의 시작·종료 정각에 모두 재고 관측",
    "city_hour_ok": "해당 시간의 10분 여섯 칸 모두 서울 거래량 기준 통과",
    "station_bracketed": "해당 대여소에서 앞뒤 각각 6시간 이내 거래 기록 존재",
    "net_matches": "양쪽 정각 재고 차이와 해당 시간의 기록된 순반납량 일치",
    "prediction_at_kst": "예측 기준 시각 (한국시간)",
    "snapshot_month": "대여소 기준판의 기준월",
    "nx": "기상청 격자 X 좌표",
    "ny": "기상청 격자 Y 좌표",
    "weekday": "요일 (월요일 1, 일요일 7)",
    "month_of_year": "예측 시각의 월 (1~12월)",
    "season": "봄 1 (3~5월), 여름 2 (6~8월), 가을 3 (9~11월), 겨울 4 (12~2월)",
    "is_weekend": "토·일요일이면 참, 월~금요일이면 거짓",
    "elevation_m": "대여소 위치의 고도 (m)",
    "srtm_elevation_m": "예측일에 적용되는 대여소 좌표의 NASA SRTM 고도 (m)",
    "available_from": "기준판 적용 시작일 (한국시간)",
    "source_tile": "고도를 추출한 원본 타일 번호",
    "elevation_status": "고도 추출 상태 (ok는 정상, nodata는 원본 결측)",
    "rack_count": "예측 당시 공개된 기준판의 거치대 수 (대)",
    "avg_rental_10min": "월 시작 전 최대 56일간 같은 요일·10분 구간의 평균 대여 건수",
    "pf_avg_rental_10min": "P-F로 보완한 대여소별 평소 10분 대여 건수",
    "pf_avg_return_10min": "P-F로 보완한 대여소별 평소 10분 반납 건수",
    "avg_return_10min": "월 시작 전 최대 56일간 같은 요일·10분 구간의 평균 반납 건수",
    **{
        f"avg_{kind}_{start}_{end}": f"같은 요일·시각에서 {start}~{end}분 뒤의 과거 평균 {label} (건)"
        for start, end in DAEJEON_PROFILE_WINDOWS
        for kind, label in (("rental", "대여"), ("return", "반납"), ("net_inflow", "순유입"))
    },
    "commute_net_inflow": "같은 요일 출근(07~09시)·퇴근(17~19시) 각각의 10분 평균 반납−대여 (월~금, 그 외 0)",
    "sample_count": "같은 요일·시각의 유효한 10분 표본 수",
    "estimated_zero_ratio_10min": "10분 평균 표본 중 추정 0건 비율 (0~1)",
    **{
        f"sample_count_{i}_{j}": f"{i}~{j}분 구간의 유효한 {j-i}분 표본 수"
        for i, j in DAEJEON_PROFILE_WINDOWS
    },
    **{
        f"estimated_zero_ratio_{i}_{j}": f"{i}~{j}분 평균에 쓴 10분 칸 중 추정 0건 비율 (0~1)"
        for i, j in DAEJEON_PROFILE_WINDOWS
    },
    "rental_last_10m": "예측 시각 직전 10분간 대여 건수 (1칸 모두 관측 시)",
    "return_last_10m": "예측 시각 직전 10분간 반납 건수 (1칸 모두 관측 시)",
    "rental_last_30m": "예측 시각 직전 30분간 대여 건수 (3칸 모두 관측 시)",
    "return_last_30m": "예측 시각 직전 30분간 반납 건수 (3칸 모두 관측 시)",
    "rental_last_60m": "예측 시각 직전 60분간 대여 건수 (6칸 모두 관측 시)",
    "return_last_60m": "예측 시각 직전 60분간 반납 건수 (6칸 모두 관측 시)",
    **{
        f"recorded_{direction}_last_{minutes}m": (
            f"직전 {minutes}분 거래 기록이 있는 칸의 {label} 합계 (기록이 없으면 결측)"
        )
        for minutes in (10, 30, 60)
        for direction, label in (("rental", "대여"), ("return", "반납"))
    },
    **{
        f"recorded_slots_{minutes}m": (
            f"직전 {minutes}분 중 대여 또는 반납이 발생한 10분 구간 수 (0~{minutes // 10}칸)"
        )
        for minutes in (10, 30, 60)
    },
    "slot_10min": "하루 중 10분 구간 번호 (00:00은 0, 23:50은 143)",
    "target_rental_0_30": "기준 시각 후 0~30분 실제 대여 건수",
    "target_return_0_30": "기준 시각 후 0~30분 실제 반납 건수",
    **{
        f"target_{key}": f"기준 시각 후 {label} 건수"
        for key, label in PredictionHorizon(120).model_labels.items()
        if key not in PredictionHorizon().targets
    },
    "target_rental_30_60": "기준 시각 후 30~60분 실제 대여 건수",
    "target_return_30_60": "기준 시각 후 30~60분 실제 반납 건수",
    "target_rental_60_120": "기준 시각 후 60~120분 대여 건수 (6칸)",
    "target_return_60_120": "기준 시각 후 60~120분 반납 건수 (6칸)",
    "estimated_slots_60_120": "60~120분 정답에 사용한 추정 0건 칸 수 (0~6)",
    "weight_60_120": "60~120분 대여·반납 정답의 학습 가중치",
    "is_holiday": "공휴일 여부",
    "holiday_name": "공휴일 이름",
    "is_substitute_holiday": "대체공휴일 여부",
    "temperature_c": "기온 (°C)",
    "sea_level_pressure_hpa": "해면기압 (hPa) · 직전 정각 값 사용 (1시간 지연 가정)",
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


def column_meaning(column: str, region: str) -> str | None:
    meaning = COLUMN_MEANINGS.get(column)
    if region == DAEJEON and column.startswith("target_") and meaning:
        return meaning.replace("실제 ", "")
    if column == "sea_level_pressure_hpa" and region in PRESSURE_STATIONS:
        number, city = PRESSURE_STATIONS[region]
        return f"{city} {number}번 관측소 {meaning}"
    return meaning


def long_target_summary(report: dict) -> str:
    """새 구간의 표본과 세 구간 모두 유효한 행을 구분한다. 예전 결과는 비워 둔다."""
    common = report.get("complete_120m_rows")
    if not isinstance(common, int):
        return ""
    return f"120분 누적 평가 가능 · 세 구간 공통 {common:,}행"


def quality_view(report: dict, manifest: dict) -> None:
    if manifest.get("region") == DAEJEON:
        ui.label(f"정답 정책 · {daejeon_policy.label(manifest.get('target_basis'))}").classes("text-sm")
        profile = manifest.get("rental_profile")
        if isinstance(profile, dict) and profile.get("basis") == DAEJEON_PROFILE_BASIS:
            ui.label("평소 이용량 B v2 · 월 시작 전 최대 56일").classes("subtle")
        if summary := long_target_summary(report):
            with ui.row().classes("w-full gap-2"):
                for key, label in zip(daejeon_policy.LONG_TARGETS, ("대여", "반납"), strict=True):
                    metric = report["target_coverage"].get(key)
                    if metric:
                        with ui.column().classes("grow gap-1 rounded-lg bg-slate-50 p-3"):
                            ui.label(f"60~120분 {label} 정답 확보율").classes("text-sm")
                            ui.label(f"{metric['pct']:.2f}%").classes("text-lg font-semibold")
                            ui.label(f"{metric['count']:,}행").classes("subtle")
            ui.label(summary).classes("text-sm font-medium")
            ui.label("선택한 평가 기간의 끝을 적용하기 전 표본 수입니다.").classes("subtle")
        if estimates := report.get("estimated_target_windows"):
            ui.label(
                "추정 0건 포함 정답 · " + " · ".join(
                    f"{window.replace('_', '~')}분 {estimates[window]:,}개"
                    for window in daejeon_policy.TARGET_WINDOWS if window in estimates
                )
            ).classes("subtle")
    elif label := TARGET_BASIS_LABELS.get(manifest.get("target_basis")):
        ui.label(f"정답 기준 · {label}").classes("text-sm")
    ui.label(
        f"대여소 {report['stations']:,}곳 · 연결된 정답 {report['matched_target_rows']:,}행"
    ).classes("text-sm")
    ui.label(
        f"피처 없는 날 {len(report['missing_feature_days'])}일 · 유효 정답 없는 날 {len(report['missing_target_days'])}일"
    ).classes("text-sm")
    ui.label(f"데이터셋 ID · {report['dataset_id']}").classes("subtle break-all")
    with ui.expansion("학습셋 품질", icon="rule").classes("w-full"):
        if "column_coverage" in report:
            ui.label(f"공통 판본 {manifest.get('revision')} · 스키마 {report['schema_id'][:12]}")
            for group, stats in report["group_coverage"].items():
                with ui.expansion(f"{group} · 유효 {stats['valid']:,}행").classes("w-full"):
                    for name in manifest["unified_schema"]["groups"][group]:
                        counts = report["column_coverage"][name]
                        ui.label(f"{name} · 유효 {counts['valid']:,}행 · 전체 결측일 {', '.join(counts['missing_days']) or '없음'} · 일부 결측일 {', '.join(counts['partial_days']) or '없음'}")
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
                    locations = manifest.get("source_locations", {})
                    path = source["path"]
                    if isinstance(locations, dict) and isinstance(path, str):
                        path = locations.get(path, path)
                    ui.label(str(path)).classes("text-sm break-all")
                    ui.label(f"SHA-256 · {source['sha256']}").classes(
                        "subtle break-all"
                    )


def _resolve_recipes(root, recipes):
    paths = {}
    for key, recipe in recipes.items():
        try:
            paths[key] = tuple(
                path.relative_to(root).as_posix() for path in recipe.source_paths(root)
            )
        except (OSError, ValueError):
            paths[key] = recipe.files
    return paths


def _preview_source(root, path):
    return preview_row(FileStore(root).checked(path))


def dataset_workspace(
    drive: Path | None,
    output_dir: Path,
    region_field: ui.select,
    on_generated: Callable[[str], None],
    on_source_changed: Callable[[Path | None, str, dict[str, str] | None], None],
    horizon_field: ui.select | None = None,
    *,
    state: TabState | None = None,
    running_region: str | None = None,
    on_region_selected: Callable[[], None] | None = None,
) -> Callable[[], dict | None]:
    ready = False
    path_unknown = False

    def horizon():
        return PredictionHorizon(horizon_field.value if horizon_field else 60)

    def horizon_args():
        return {"horizon": horizon()} if horizon().max_minutes != 60 else {}

    entries: list[CatalogEntry] = []
    connected_root: Path | None = None
    selected_region = SEOUL
    selected_key: str | None = None
    preview_picker: ui.select | None = None
    month_inputs: MonthInputs | None = None
    recipes = {}
    recipe_paths = {}
    catalog = read_catalog(None, SEOUL)
    choice_request = 0
    reload_request = 0
    busy = False
    preferred = set(DEFAULT_FEATURES)
    regional_preferences = {SEOUL: preferred, DAEJEON: set()}
    completed: set[tuple[str, str]] = set()
    feature_boxes: list[ui.checkbox] = []
    entry_buttons: dict[str, ui.button] = {}
    with ui.element("main").classes("catalog-layout"):
        with ui.element("section").classes("dashboard-card"):
            workspace_heading("데이터 목록 및 생성", "dataset")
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
                range_mode = ui.toggle(
                    {"single": "한 달", "range": "기간 선택"}, value="single"
                ).props("dense no-caps").mark("dataset-mode")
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
                estimated = ui.checkbox("정답에 추정 0건 포함", value=False).props("dense")
                with ui.column().classes("w-full gap-2") as policy_box:
                    policy = policy_picker("dataset-target-policy")
                policy_box.set_visibility(False)
                target_note = ui.label().classes("subtle w-full break-words")
                with ui.column().classes("w-full gap-2") as range_box:
                    picker = MonthlySelection(
                        "dataset", lambda: connected_root, lambda: selected_region,
                        horizon, estimated, policy,
                    )
                    generate_range = ui.button(
                        "선택 기간 데이터셋 생성", icon="playlist_add"
                    ).props("unelevated no-caps").disable()
            with ui.column().classes("w-full gap-2") as build_status:
                with ui.column().classes("w-full gap-1") as period_status:
                    period_text = ui.label().mark("dataset-progress")
                    period_bar = ui.linear_progress(value=0, show_value=False).props("rounded")
                    ui.label("최근 신규 생성 최대 5개월의 중앙값 기준 · 재사용 월은 더 빨리 끝날 수 있습니다.").classes("subtle")
                    with ui.row():
                        pause = ui.button("현재 월 완료 후 중단", icon="pause").props("outline no-caps").mark("dataset-pause")
                        resume = ui.button("이어 생성", icon="play_arrow").mark("dataset-resume")
                    with ui.expansion("월별 소요 시간과 저장 결과").classes("w-full"):
                        history = ui.column().classes("gap-1")
                period_status.set_visibility(False)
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

    def set_selected_key(key: str | None) -> None:
        nonlocal selected_key
        if selected_key is not None and selected_key in entry_buttons:
            entry_buttons[selected_key].props("aria-pressed=false")
        selected_key = key
        if key is not None and key in entry_buttons:
            entry_buttons[key].props("aria-pressed=true")

    def clear_detail() -> None:
        nonlocal preview_picker
        set_selected_key(None)
        preview_picker = None
        detail.clear()
        with detail:
            workspace_heading("데이터 상세", "description")
            empty_state("목록에서 데이터를 선택하세요.", "ads_click")

    def recipe_names(recipe: CustomFeature) -> tuple[str, ...]:
        return recipe_paths.get(recipe.key, recipe.files)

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
        nonlocal preview_picker
        if entry not in entries or region_field.value != selected_region:
            return
        set_selected_key(entry.selection_key)
        preview_picker = None
        detail.clear()
        with detail:
            workspace_heading("데이터 상세", "description")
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
                if local_profile(folder.parent.name):
                    ui.label(LOCAL_NOTICE).classes("subtle")
                elif folder.is_relative_to(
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
                if entry.kind in ("원본", "정제") and connected_root:
                    source, row = await run.io_bound(_preview_source, connected_root, Path(selected))
                else:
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
                            if meaning := column_meaning(column, selected_region):
                                ui.label(meaning).classes("subtle")
                        ui.label("NULL" if value is None else str(value)).classes(
                            "break-all"
                        )

        selected_file.on_value_change(load_row)
        await load_row()
        if entry.kind == "학습" and not quality_box.is_deleted:
            folder = entry.files[0].parent
            manifest = await run.io_bound(read_report, folder / "manifest.json")
            if folder.parent.name.startswith("features-unified"):
                from ai_backend.features.unified import read_coverage_snapshot

                try:
                    manifest, quality = await run.io_bound(read_coverage_snapshot, folder, manifest)
                    report = validated_quality(quality)
                    if not report:
                        raise ValueError("월별 품질표 판본을 다시 확인하세요.")
                except (OSError, ValueError) as exc:
                    if not quality_box.is_deleted:
                        with quality_box:
                            ui.label(f"품질 미확인 · {exc}").classes("text-negative")
                    return
            else:
                report = await run.io_bound(read_quality, folder / "quality.json")
            if report and not quality_box.is_deleted:
                with quality_box:
                    if "target_files" in report:
                        ui.label("사용 가능 정답 · " + " / ".join(manifest["available_policies"]))
                        for name, stats in report["target_files"].items():
                            if stats["ready"]:
                                counts = ", ".join(f"{k} {v['count']:,}" for k, v in stats["target_coverage"].items())
                                ui.label(f"{name} · {counts}").classes("text-sm")
                            else:
                                ui.label(f"{folder.name} · {stats['reason']}").classes("text-warning")
                    quality_view(report, manifest)

    def show_entries() -> None:
        table.clear()
        entry_buttons.clear()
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
                with ui.element("div").classes("w-full p-2"):
                    empty_state("표시할 데이터가 없습니다.", "folder_open")
            for entry in visible:
                with ui.element("div").classes("catalog-list-row"):
                    pressed = str(entry.selection_key == selected_key).lower()
                    entry_buttons[entry.selection_key] = (
                        ui.button(entry.name, icon="description", on_click=partial(show_detail, entry))
                        .props(f"flat no-caps align=left aria-pressed={pressed}")
                        .classes("catalog-choice min-w-0")
                    )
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
            for key in month_inputs.feature_labels
            if key in month_inputs.files and key in preferred
        )

    def update_generate() -> None:
        if not busy:
            resume.set_visibility(False)
        if range_mode.value == "range":
            estimated.set_enabled(not busy and selected_region == SEOUL)
            policy.set_enabled(not busy and selected_region == DAEJEON)
            generate.disable()
            generate_range.set_enabled(
                not busy and refresh.enabled and region_field.value == selected_region and picker.ready()
            )
            return
        ready = (
            region_field.value == selected_region
            and selected_region in (SEOUL, DAEJEON)
            and month_inputs is not None
            and not month_inputs.missing_required
            and month_inputs.start.strftime("%Y-%m") == month_field.value
        )
        estimated.set_enabled(not busy and ready and selected_region == SEOUL)
        policy.set_enabled(not busy and selected_region == DAEJEON)
        note = ""
        if ready:
            if selected_region == DAEJEON:
                note = f"선택한 정책 · {daejeon_policy.TITLES[policy.value]} · 같은 월도 정책별로 따로 저장해요."
                if not month_inputs.can_estimate_targets:
                    if policy.value != "A":
                        ready = False
                        reason = month_inputs.custom_errors.get(
                            "daejeon_estimates", "B·C에는 내부 ID v1과 10분 실적이 필요합니다."
                        )
                        note = f"{reason} 현재 A만 생성할 수 있어요."
                    else:
                        note = "기록 기반 A 자료를 사용해요. B·C에는 내부 ID v1과 10분 실적이 필요해요."
            elif estimated.value:
                note = month_inputs.custom_errors.get("rental_status", "")
                if note:
                    ready = False
                else:
                    note = (
                        "판정표 v1의 확인·추정 0건을 정답에만 포함합니다. "
                        "미확인 구간은 결측으로 두고 별도 학습셋에 저장합니다."
                    )
            else:
                note = (
                    "운영·수집이 확인된 구간만 정답에 사용합니다."
                    if "target_evidence" in month_inputs.files
                    else "집계에 기록된 구간만 정답에 사용합니다."
                )
        target_note.set_text(note)
        profile = feature_profile(
            selected_groups(), include_estimated_zeros=estimated.value,
            region=selected_region,
            station_identity=month_inputs is not None and "station_identity" in month_inputs.files,
            target_policy=policy.value if selected_region == DAEJEON else "A",
        )
        exists = (profile, month_field.value) in completed
        generate.set_enabled(ready and not busy and not exists)
        duplicate_status.set_text(
            "이 월의 같은 피처 조합과 정답 기준이 이미 생성됐습니다."
            if ready and exists
            else ""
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
            required_labels = month_inputs.required_labels
            if month_inputs.missing_required:
                labels = ", ".join(
                    required_labels[key] for key in month_inputs.missing_required
                )
                ui.label(f"필수 입력을 사용할 수 없습니다. {labels}").classes(
                    "text-negative text-sm"
                )
            first_neighbor = next((k for k in NEIGHBOR_GROUPS if k in month_inputs.files), None)
            first_nd = next((k for k in ND_GROUPS if k in month_inputs.files), None)
            for key, title in (required_labels | month_inputs.feature_labels).items():
                if key not in month_inputs.files:
                    if reason := month_inputs.custom_errors.get(key):
                        ui.label(f"{title} · {reason}").classes(
                            "subtle text-sm break-words"
                        )
                    continue
                if key == "profile_avg" and selected_region == DAEJEON:
                    ui.label(
                        "평소 이용량 B v2는 정답 정책과 별개로 월 시작 전 최대 56일의 기록과 V4 추정 0건을 사용해요. "
                        "구간별 평균은 12열, 표본 수·추정 비율은 10열이에요. "
                        "60~120분은 연속 6칸을 한 표본으로 세며, 표본이 없으면 수는 0이고 평균과 비율은 결측이에요."
                    ).classes("text-sm subtle")
                if key == RECENT_GROUPS[0] or key == "recent_usage":
                    ui.label(
                        "아래 개별 직전 이용량 6개는 10분 기록이 한 칸이라도 빠지면 해당 구간 전체가 결측입니다. "
                        "생성 후 품질 검사에서 결측률을 확인하세요. 운영 시 실시간 대여·반납 연동이 필요합니다."
                    ).classes("text-sm text-amber-900 bg-amber-50 rounded p-2")
                if key == "usual_pf":
                    ui.label(
                        "P-F는 월 시작 전 8주의 같은 요일·시각에 평일/주말별 ±10분 기록을 "
                        "최대 3칸만큼 반영합니다. 기록이 부족하면 최대 16주까지 찾아보고 "
                        "거래 기록이 전혀 없으면 결측으로 둡니다."
                    ).classes("text-sm subtle")
                if key == "recent_t4":
                    ui.label(
                        "T4는 거래가 기록된 칸만 합산합니다. 한 칸도 없으면 합계는 결측, "
                        "구간 수는 0입니다. 구간 수는 거래가 발생한 칸을 세며 수집 성공 여부는 알 수 없습니다."
                    ).classes("text-sm subtle")
                    if len(month_inputs.files[key]) == 1:
                        ui.label("전월 실적이 없어 월초 첫 1시간은 당월 기록만 사용합니다.").classes(
                            "text-sm text-amber-900"
                        )
                if key == first_nd:
                    ui.label(
                        "N-D는 직전 10·30·60분에 거래가 기록된 칸을 합산합니다. 참여 이웃 수와 "
                        "전체 매핑 수를 함께 제공하며 이웃 거래가 없으면 합계는 결측입니다. "
                        "SD·OD는 각 10개 열, DC는 대여·반납 이웃을 구분한 14개 열입니다."
                    ).classes("text-sm subtle")
                    if len(month_inputs.files["recent_t4"]) == 1:
                        ui.label("N-D 월초 첫 1시간은 전월 실적이 없어 당월 기록만 사용합니다.").classes(
                            "text-sm text-amber-900"
                        )
                if key == first_neighbor:
                    ui.label(
                        "이웃 이용량은 방식별 6개 열입니다. 각 구간을 관측한 이웃만 더하고, "
                        "한 곳도 없으면 결측으로 둡니다. DC는 대여와 반납 이웃을 따로 씁니다. "
                        "60분은 연속 6칸이 필요해 결측률이 높을 수 있습니다."
                    ).classes("text-sm subtle")
                required = key in required_labels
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
                    if not paths:
                        ui.label("예측 기준 시각(KST)에서 계산합니다.").classes("subtle")
                    if key == "stations" and "station_identity" in month_inputs.files:
                        ui.label("전월 기준판의 model_station_id로 학습하고 원본 번호는 결합 키로 유지합니다.").classes("subtle")
                    if key == "rentals" and selected_region == DAEJEON:
                        ui.label(f"대여·반납 정답 {horizon().model_count}개 · 최대 {horizon().max_minutes}분").classes("subtle")
                    if key == "rentals" and selected_region == SEOUL:
                        evidence = month_inputs.files.get("target_evidence", ())
                        ui.label(
                            "정답 근거 · " + ", ".join(path.name for path in evidence)
                            if evidence
                            else "운영·수집 확인 자료 없음"
                        ).classes("subtle break-all")
                    with ui.row().classes("w-full items-center gap-1"):
                        title = {
                            "stations": "기본 피처·키",
                            "rentals": "정답 컬럼",
                        }
                        ui.label(title.get(key, "추가 피처 컬럼")).classes(
                            "subtle mr-1"
                        )
                        columns = (
                            dict(zip(recipe.output_columns, recipe.values, strict=True))
                            if recipe
                            else dict.fromkeys(GROUP_OUTPUT_COLUMNS[key])
                        )
                        if key == "rentals":
                            columns = dict.fromkeys(horizon().target_columns)
                        for column, raw in columns.items():
                            with ui.row().classes(
                                "max-w-full items-baseline gap-x-2 gap-y-0 rounded bg-slate-100 px-2 py-0.5"
                            ):
                                ui.label(column).classes("font-mono text-xs break-all")
                                if meaning := raw or column_meaning(
                                    column, selected_region
                                ):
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
        if range_mode.value == "range" or selected_region not in (SEOUL, DAEJEON):
            input_box.clear()
            return
        if root is None or month is None:
            show_month_inputs(
                "연결된 폴더에 생성 가능한 월별 입력이 없습니다."
                if root is not None and not month_field.options
                else "생성할 월을 선택하세요."
            )
            return
        show_month_inputs("선택한 월의 입력을 확인하는 중…")
        try:
            discovered = await run.io_bound(
                find_month_inputs, root, month, region=selected_region, **horizon_args()
            )
        except (OSError, ValueError, duckdb.Error) as exc:
            if request == choice_request:
                show_month_inputs(str(exc))
            return
        if request == choice_request:
            month_inputs = discovered
            show_month_inputs()
            update_generate()

    async def reload_entries(*, remember: bool = True, refresh_files: bool = True) -> None:
        nonlocal recipe_paths
        started = monotonic()
        lookup = CatalogLookup(refresh=refresh_files)
        nonlocal entries, connected_root, completed, month_inputs, ready, path_unknown
        nonlocal choice_request, reload_request, recipes, selected_region, preferred, catalog
        reload_request += 1
        request = reload_request
        choice_request += 1
        month_inputs = None
        picker.invalidate()
        picker.set_enabled(False)
        range_mode.disable()
        previous_root = connected_root
        wanted = region_field.value or SEOUL
        if request == 1:
            if running_region is not None:
                wanted = running_region
            elif state:
                wanted = state.string("region", wanted)
        options = platform_region_options()
        target = wanted if wanted in options else SEOUL
        if target != selected_region:
            entries = []
            table.clear()
            input_box.clear()
            recipe_box.clear()
            clear_detail()
            build_status.set_visibility(False)
            # 첫 조회 전의 None은 기존 Drive가 해제됐다는 뜻이 아니다.
            if ready:
                on_source_changed(connected_root, target, None)
        value = (drive_field.value or "").strip().strip('"')
        refresh.disable()
        region_field.disable()
        if horizon_field is not None:
            horizon_field.disable()
        month_field.disable()
        generate.disable()
        connection_text.set_text("데이터 목록 확인 중…")
        try:
            try:
                candidate = await run.io_bound(Path(value).expanduser().resolve) if value else None
                if candidate is not None and target not in await run.io_bound(
                    region_options, candidate
                ):
                    raise ValueError(
                        f"Drive에서 {options[target]} 지역 폴더를 확인할 수 없습니다. 로컬 기록만 표시합니다."
                    )
                definitions = await run.io_bound(read_definitions, candidate, target)
                scanned = await run.io_bound(
                    list_datasets,
                    candidate,
                    output_dir,
                    region=target,
                    catalog=definitions.catalog,
                    recipes=definitions.recipes,
                    lookup=lookup,
                    **horizon_args(),
                )
                resolved_recipes = await run.io_bound(
                    _resolve_recipes, candidate, definitions.recipes
                )
                # 대여 입력은 서울 월 선택에만 필요하다. 독립적인 공유 자료는 계속 표시한다.
                rental_counts = None
                rental_warning = ""
                if candidate is not None and target == SEOUL:
                    try:
                        rental_counts = await run.io_bound(input_path, candidate, RENTAL_COUNTS)
                        if any(rental_counts.is_relative_to(p) for p in lookup.unreadable_dirs):
                            rental_counts = None
                            rental_warning = "서울 월별 생성 불가 · 대여 집계 폴더 읽기 실패"
                    except (OSError, ValueError) as exc:
                        logger.warning("서울 대여 경로 확인 실패 (%s)", type(exc).__name__)
                        rental_warning = f"서울 월별 생성 불가 · {exc}"
            except (OSError, ValueError, KeyError) as exc:
                if request != reload_request:
                    return
                logger.warning("Drive 목록 조회 실패 (%s)", type(exc).__name__)
                scanned = await run.io_bound(
                    list_datasets, None, output_dir, region=target, **horizon_args()
                )
                if request != reload_request:
                    return
                connected_root = None
                rental_counts = None
                recipes = {}
                recipe_paths = {}
                catalog = read_catalog(None, target)
                connection_text.set_text(str(exc))
            else:
                if request != reload_request:
                    return
                connected_root = candidate
                recipes = definitions.recipes
                recipe_paths = resolved_recipes
                catalog = definitions.catalog
                if remember:
                    path_unknown = False
                if candidate and remember:
                    ui.run_javascript(
                        f"localStorage.setItem({json.dumps(DRIVE_STORAGE_KEY)}, {json.dumps(str(candidate))})"
                    )
                elif remember:
                    ui.run_javascript(
                        f"localStorage.removeItem({json.dumps(DRIVE_STORAGE_KEY)})"
                    )
                if candidate:
                    message = rental_warning or "수록 기간은 파일 구분 또는 날짜 열 기준"
                    if lookup.unreadable_dirs:
                        message += f" · 폴더 {len(lookup.unreadable_dirs)}개 조회 실패"
                    status = "최근 1분 이내 목록 재사용" if lookup.reused else "목록 갱신"
                    connection_text.set_text(
                        f"Drive 연결됨 · {message} · {status} · 조회 {monotonic() - started:.1f}초"
                    )
                else:
                    connection_text.set_text("Drive 폴더를 입력하면 원본·정제 목록을 볼 수 있습니다.")
            entries = scanned
            changed = previous_root != connected_root or selected_region != target
            if selected_region != target:
                preferred = regional_preferences.setdefault(target, set())
                estimated.set_value(False)
                policy.set_value("A")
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
                if horizon_field is not None:
                    horizon_field.enable()
                month_field.enable()
                range_mode.enable()
                picker.set_enabled(True)
        labels = catalog.labels() | {
            key: recipe.label for key, recipe in recipes.items()
        }
        picker.labels = labels
        on_source_changed(connected_root, selected_region, labels)
        generation_controls.set_visibility(selected_region in (SEOUL, DAEJEON))
        estimated.set_visibility(selected_region == SEOUL)
        policy_box.set_visibility(selected_region == DAEJEON)
        regional_notice.set_text(
            "대전은 NASA 고도, 달력, 기상, 평소 이용량 B v2, 최근 이용량, SD·OD·DC를 선택해 월별 학습셋을 만듭니다. "
            "최근 이용량과 이웃 피처는 운영 시 대여·반납 실적을 제때 받아야 합니다."
            if selected_region == DAEJEON else "학습셋 생성·학습·성능 검증은 서울에서 사용할 수 있어요."
        )
        regional_notice.set_visibility(selected_region != SEOUL)
        completed = {
            (file.parent.parent.name, file.parent.name)
            for entry in entries
            if entry.kind == "학습"
            for file in entry.files
            if file.parent.parent.parent
            == regional_output(horizon().dataset_root(output_dir), selected_region)
        }
        available = {
            path.stem
            for entry in entries
            if entry.kind == "정제" and selected_region == SEOUL
            for path in entry.files
            if rental_counts is not None
            and path.parent == rental_counts
            and MONTH_PATTERN.fullmatch(path.stem)
        }
        if selected_region == DAEJEON:
            available = {
                path.parent.name
                for entry in entries
                if entry.selection_key in ("source:targets", "source:targets_120m")
                for path in entry.files
                if MONTH_PATTERN.fullmatch(path.parent.name)
                and path.parent.name >= "2022-09"
            }
        chosen = month_field.value if month_field.value in available else None
        if changed:
            chosen = None
        if request == 1 and state and state.string("region") == target:
            month = state.string("month")
            if month in available:
                chosen = month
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
        ready = True
        if range_mode.value == "range":
            update_generate()
        elif unchanged:
            await load_month_options()

    async def feature_registered(key: str) -> None:
        preferred.add(key)
        await reload_entries()

    async def change_region() -> None:
        if region_field.value != selected_region and not busy:
            if on_region_selected is not None:
                on_region_selected()
            await reload_entries()

    async def change_mode() -> None:
        picker.invalidate()
        await load_month_options()

    progress_state = None
    paused_key = None

    def request_stop():
        if busy and progress_state:
            progress_state.stopping = True
            pause.disable()
            pause.set_text("중단 예약됨 · 현재 월 저장 후 중단")

    pause.on_click(request_stop)

    async def generate_month(*, continuing=False) -> None:
        nonlocal busy, progress_state, paused_key
        root = connected_root
        if (
            busy or not refresh.enabled or region_field.value != selected_region
            or selected_region not in (SEOUL, DAEJEON) or root is None
        ):
            return
        multiple = range_mode.value == "range"
        if multiple:
            if not picker.ready():
                return
            period, selected = picker.selection()
            months = period.months
            include_zeros = period.estimated
            chosen_policy = period.policy
            identity = picker.identity
        else:
            month = month_field.value
            if (
                month is None or month_inputs is None or month_inputs.missing_required
                or month_inputs.start.strftime("%Y-%m") != month
            ):
                return
            months = (month,)
            selected = selected_groups()
            include_zeros = estimated.value
            if include_zeros and "rental_status" not in month_inputs.files:
                return
            chosen_policy = policy.value if selected_region == DAEJEON else None
            identity = "station_identity" in month_inputs.files
            if chosen_policy in ("B", "C") and not month_inputs.can_estimate_targets:
                return
        try:
            monthly = MonthlyPipeline(
                root, output_dir, selected, selected_region, include_estimated_zeros=include_zeros,
                target_policy=chosen_policy, station_identity=identity, horizon=horizon(),
                unified_revision=period.unified_revision if multiple else None,
            )
        except (OSError, ValueError) as exc:
            ui.notify(str(exc), type="warning")
            return
        if not multiple and (monthly.profile, months[0]) in completed:
            return
        key = (monthly, monthly.profile, tuple(months), catalog.digest)
        if continuing and (paused_key != key or not progress_state or not multiple):
            ui.notify("조건이 바뀌었습니다. 기간과 피처를 다시 확인하세요.", type="warning")
            return
        paused_key = None
        period_status.set_visibility(multiple)
        resume.set_visibility(False)
        # 중단 중 원본·로컬 파일·공유본이 달라질 수 있다. 기존 월도 일반 재사용
        # 경로로 검증하고 필요한 경우 다시 게시한 뒤 이번 실행에 한 번만 집계한다.
        previous = progress_state.done if continuing else 0
        progress_state = GenerationProgress(tuple(months))
        history.clear()
        pause.set_text("현재 월 완료 후 중단")
        pause.set_visibility(multiple)
        pause.enable()

        def update_period():
            period_text.set_text(progress_state.summary())
            period_bar.set_value(progress_state.done / len(months))

        update_period()
        busy = True
        controls = [refresh, region_field, range_mode, month_field, drive_field]
        if horizon_field is not None:
            controls.append(horizon_field)
        picker.set_enabled(False)
        for control in (*controls, *feature_boxes):
            control.disable()
        update_generate()
        done = 0
        try:
            for number, month in enumerate(months, 1):
                prefix = f"[{number}/{len(months)}] " if multiple else ""
                if number <= previous:
                    prefix += "완료 월 재확인 · "
                started = monotonic()
                outcome = await build_one(monthly, month, prefix, reuse=multiple)
                if not outcome:
                    if multiple:
                        paused_key = key
                    break
                reused, delivery = outcome
                seconds = monotonic() - started
                size = await run.io_bound(size_mb, monthly.folder(month))
                progress_state.finish(seconds, size, reused)
                update_period()
                with history:
                    ui.label(f"{month} · {'재사용' if reused else '생성'} · {duration(seconds)} · {delivery}")
                done += 1
                if multiple and progress_state.stopping and done < len(months):
                    paused_key = key
                    build_text.set_text(f"중단 완료 · 다음 월 {months[done]}")
                    break
            else:
                if multiple:
                    build_text.set_text(f"기간 생성 완료 · 기존 결과 포함 {done}개월")
            if done or multiple:
                if paused_key is None:
                    await reload_entries()
                # 일시 중단·실패 시 선택기는 보존하고 성공한 월은 학습 탭에 즉시 알린다.
                if done:
                    on_generated(monthly.profile)
        finally:
            busy = False
            pause.set_visibility(False)
            picker.set_enabled(True)
            # reload_entries가 새로 그린 현재 체크박스를 활성화한다.
            for control in (*controls, *feature_boxes):
                if not control.is_deleted:
                    control.enable()
            update_generate()
            resume.set_visibility(paused_key is not None)

    async def continue_months():
        await generate_month(continuing=True)

    resume.on_click(continue_months)

    async def build_one(monthly: MonthlyPipeline, month: str, prefix: str, *, reuse: bool):
        """한 달의 입력과 결과를 검증한 뒤 다음 달로 진행한다."""
        updates: SimpleQueue[BuildStage | BatchProgress] = SimpleQueue()
        batch: BatchProgress | None = None
        started = monotonic()
        active_stage = BuildStage.INPUTS
        build_detail.set_text("")
        build_status.set_visibility(True)

        def paint_bars(*, done: bool = False, failed: bool = False) -> None:
            for step, bar in build_bars.items():
                running = step == active_stage and not (done or failed)
                detail = batch if step == active_stage and not done else None
                if running and detail is None:
                    bar.props("indeterminate")
                else:
                    bar.props(remove="indeterminate")
                error = failed and step == active_stage
                bar.props("color=negative" if error else "color=primary")
                value = detail.fraction if detail else float(done or step < active_stage)
                # 첫 배치 실패도 빨간 막대로 표시하고 실제 완료 수는 상태 문구에 유지한다.
                bar.set_value(1.0 if error and value == 0 else value)

        def stage_text(state: str) -> str:
            minutes, seconds = divmod(int(monotonic() - started), 60)
            info = f" · {batch.label}" if batch else ""
            return (
                f"{prefix}{active_stage} / {len(BuildStage)} · {month} {STAGE_LABELS[active_stage]} {state}"
                f"{info} · 경과 {minutes:02d}:{seconds:02d}"
            )

        def show_running_stage() -> None:
            build_text.set_text(stage_text("중"))
            paint_bars()

        def poll_stage() -> None:
            nonlocal active_stage, batch
            if reuse:
                period_text.set_text(progress_state.summary(monotonic() - started))
            previous = (active_stage, batch)
            try:
                while True:
                    event = updates.get_nowait()
                    if isinstance(event, BatchProgress):
                        batch = event
                    else:
                        active_stage, batch = event, None
            except Empty:
                pass
            if (active_stage, batch) != previous:
                show_running_stage()
            else:
                build_text.set_text(stage_text("중"))

        show_running_stage()
        timer = ui.timer(0.15, poll_stage)
        try:
            result = await run.io_bound(
                monthly.generate,
                month,
                reuse=reuse,
                progress=updates.put,
                batch_progress=updates.put,
                expected_catalog=catalog.digest,
            )
            if result is None:
                await run.io_bound(monthly.verify, month)
        except (OSError, ValueError, duckdb.Error) as exc:
            poll_stage()
            build_text.set_text(stage_text("실패"))
            build_detail.set_text(str(exc))
            paint_bars(failed=True)
            return False
        else:
            timer.cancel()
            poll_stage()
            paint_bars(done=True)
            saved = monthly.folder(month)
            if result is None:
                build_text.set_text(f"{prefix}{month} 기존 학습셋 검증 완료")
                details = f"재사용 · {saved}"
            else:
                features, targets = result
                build_text.set_text(
                    f"{prefix}{len(BuildStage)} / {len(BuildStage)} · {month} 생성 완료 · "
                    f"피처 {features:,}행 · 정답 {targets:,}행 · 경과 {int(monotonic() - started)}초"
                )
                quality = await run.io_bound(read_quality, saved / "quality.json")
                details = f"저장 위치 · {saved}"
                if quality:
                    details += f" · 중복 키 검사 통과 · 유효 정답 없는 날 {len(quality['missing_target_days'])}일"
                if monthly.region == DAEJEON and quality and (summary := long_target_summary(quality)):
                    details += f" · {summary}"
            if monthly.unified_revision:
                try:
                    meta = await run.io_bound(read_report_strict, saved / "manifest.json")
                    details += " · 정답 " + " / ".join(meta["available_policies"])
                    private = await run.io_bound(dataset_local_only, saved, meta)
                    for item in meta["target_files"].values():
                        if not item["ready"]:
                            details += f" · {month} {item['reason']}"
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                    build_text.set_text(f"{prefix}{month} 공유 전 검사 실패")
                    build_detail.set_text(f"로컬 저장 위치 · {saved} · {exc}")
                    paint_bars(failed=True)
                    return False
                if private:
                    notice = f"{month} 로컬 전용 · Drive 공유 제외"
                    build_detail.set_text(f"{details} · {notice}")
                    ui.notify(notice)
                    return result is None, "로컬 전용"
            if monthly.region == DAEJEON and monthly.unified_revision is None:
                build_detail.set_text(f"정답 정책 {monthly.target_policy} · {details}")
                return result is None, "로컬 저장"
            else:
                build_detail.set_text(f"{details} · 공유 Drive에 복사 중…")
                try:
                    published = await run.io_bound(
                        publish_monthly_dataset, saved, output_dir, monthly.drive, region=monthly.region
                    )
                except (OSError, ValueError) as exc:
                    build_detail.set_text(f"{details} · Drive 공유 실패 · {exc}")
                    if reuse:
                        build_text.set_text(f"{prefix}{month} 로컬 저장 완료 · 공유 중단")
                        return False
                    return result is None, "로컬 저장 · 공유 실패"
                else:
                    build_detail.set_text(f"{details} · Drive 공유 완료 · {published}")
            return result is None, "Drive 공유 완료"
        finally:
            timer.cancel()

    async def initial_load() -> None:
        nonlocal path_unknown
        if reload_request:
            return
        if drive is None and not (state and "drive" in state.values):
            initial_value = drive_field.value
            try:
                saved = await ui.run_javascript(
                    f"return localStorage.getItem({json.dumps(DRIVE_STORAGE_KEY)})",
                    timeout=5.0,
                )
            except TimeoutError:
                logger.warning("JavaScript 타임아웃 · Drive 경로 복원 실패")
                path_unknown = True
                saved = None
            if reload_request or drive_field.value != initial_value:
                return
            if isinstance(saved, str):
                drive_field.set_value(saved)
        await reload_entries(remember=False, refresh_files=False)

    refresh.on_click(reload_entries)
    region_field.on_value_change(change_region)
    if horizon_field is not None:
        horizon_field.on_value_change(reload_entries)
    for control in (month_field, generate, target_note, input_box):
        control.bind_visibility_from(range_mode, "value", backward=lambda mode: mode == "single")
    range_box.bind_visibility_from(range_mode, "value", backward=lambda mode: mode == "range")
    picker.on_change = update_generate
    range_mode.on_value_change(change_mode)
    generate_range.on_click(generate_month)
    generate.on_click(generate_month)
    estimated.on_value_change(update_generate)
    policy.on_value_change(update_generate)
    filter_kind.on_value_change(show_entries)
    month_field.on_value_change(load_month_options)
    ui.timer(0, initial_load, once=True)

    def snapshot():
        if not ready or not refresh.enabled:
            return None
        # 조회에 실패하면 마지막으로 확인한 Drive 경로만 보존한다.
        values = {"region": selected_region, "month": month_field.value}
        if not path_unknown and (connected_root or not drive_field.value):
            values["drive"] = str(connected_root or "")
        return values

    return snapshot
