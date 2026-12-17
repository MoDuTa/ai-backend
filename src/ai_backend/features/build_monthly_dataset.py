"""Generate a monthly set of selected features and observed targets."""

import argparse
import json
import shutil
from collections import defaultdict
from collections.abc import Callable
from datetime import timedelta
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features import daejeon_monthly, local_data
from ai_backend.features.custom_features import stage_custom_feature
from ai_backend.features.data_versions import (
    checksum,
    code_version,
    dataset_checksum,
    file_versions,
)
from ai_backend.features.dataset_catalog import (
    feature_profile,
    holiday_items,
)
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.monthly_context import load_events, load_transit
from ai_backend.features.monthly_inputs import (
    CAPACITY_JOIN,
    PRESSURE_RELEASE,
    PRESSURE_SQL,
    SRTM_JOIN,
    STATION_SNAPSHOTS_SQL,
    TRANSIT_HISTORY_DAYS,
    WEATHER_LAG_MINUTES,
    MonthInputs,
    find_month_inputs,
    read_sdot_manifest,
    station_query,
    validate_status_sources,
)
from ai_backend.features.monthly_quality import inspect_quality
from ai_backend.features.neighbor_usage import (
    neighbor_coverage,
    neighbor_join,
    stage_neighbors,
)
from ai_backend.features.regions import DAEJEON, SEOUL, regional_output
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    DAEJEON_REQUIRED,
    DEFAULT_FEATURES,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
    ND_GROUPS,
    NEIGHBOR_GROUPS,
    RECENT_GROUPS,
    RECENT_INPUT_GROUPS,
    RENTAL_COUNTS,
    RENTAL_PROFILE_GROUPS,
    REQUIRED_LABELS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.features.seoul_weather import GRID_GROUPS, stage_weather_fills
from ai_backend.features.sharing_policy import srtm_local_only
from ai_backend.local_job import local_job
from ai_backend.preprocessing.neighbor_usage_nd import (
    nd_coverage,
    nd_join,
    nd_metadata,
    stage_nd,
)
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.preprocessing.recent_usage import recent_metadata
from ai_backend.preprocessing.recent_usage_t4 import T4_JOIN, stage_t4, t4_column
from ai_backend.preprocessing.rental_profile import profile_metadata
from ai_backend.preprocessing.rental_profile_pf import pf_metadata, stage_pf
from ai_backend.preprocessing.sdot import SDOT_PENDING
from ai_backend.scratch import scratch_root
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
    write_targets,
)
from ai_backend.training.prediction_horizons import (
    DEFAULT_HORIZON,
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)


class BuildStage(IntEnum):
    INPUTS = 1
    FEATURES = 2
    TARGETS = 3
    QUALITY = 4
    SAVE = 5


def load_holidays(db: duckdb.DuckDBPyConnection, path: Path) -> None:
    holiday_days: dict[int, set[str]] = defaultdict(set)
    for row in holiday_items(path):
        if row.get("isHoliday") == "Y":
            holiday_days[int(row["locdate"])].add(row["dateName"])
    db.execute("CREATE TEMP TABLE holidays(day DATE, name VARCHAR, substitute BOOLEAN)")
    if holiday_days:
        db.executemany(
            "INSERT INTO holidays VALUES (strptime(?, '%Y%m%d')::DATE, ?, ?)",
            [
                (
                    str(key),
                    ", ".join(sorted(names)),
                    any("대체" in name for name in names),
                )
                for key, names in holiday_days.items()
            ],
        )


def write_features(
    db: duckdb.DuckDBPyConnection,
    inputs: MonthInputs,
    selected: tuple[str, ...],
    output: Path,
    *,
    legacy: bool,
) -> dict | None:
    start, end = inputs.start, inputs.end
    files = inputs.files
    columns = [
        "s.station_no",
        "t.prediction_at_kst",
        "s.snapshot_month",
        "s.nx::INTEGER AS nx",
        "s.ny::INTEGER AS ny",
        "isodow(t.prediction_at_kst)::UTINYINT AS weekday",
        "(hour(t.prediction_at_kst)*6 + minute(t.prediction_at_kst)//10)::UTINYINT AS slot_10min",
    ]
    joins = []
    query_params = [str(files["stations"][0]), start, end]
    if "month" in selected:
        columns.append("month(t.day)::UTINYINT AS month_of_year")
    if "season" in selected:
        columns.append("""CASE
            WHEN month(t.day) BETWEEN 3 AND 5 THEN 1
            WHEN month(t.day) BETWEEN 6 AND 8 THEN 2
            WHEN month(t.day) BETWEEN 9 AND 11 THEN 3
            ELSE 4 END::UTINYINT AS season""")
    if "weekend" in selected:
        columns.append("isodow(t.day) >= 6 AS is_weekend")
    if "capacity" in selected:
        joins.append(CAPACITY_JOIN)
        query_params.append(str(files["capacity"][0]))
        columns.append("capacity.rack_count::INTEGER AS rack_count")
    if "srtm_elevation" in selected:
        joins.append(SRTM_JOIN)
        query_params.append(str(files["srtm_elevation"][0]))
        # 기존 국내 DEM의 로컬 전용 열(elevation_m)과 구분한다.
        columns.append("srtm.elevation_m AS srtm_elevation_m")
    # 세 피처는 같은 월별 표를 한 번만 읽고 선택한 열만 투영합니다.
    profile_keys = [key for key in selected if key in RENTAL_PROFILE_GROUPS]
    if profile_keys:
        joins.append(
            "LEFT JOIN read_parquet(?) rp ON rp.station_no=s.station_no "
            "AND rp.weekday=isodow(t.day) "
            "AND rp.slot_10min=hour(t.prediction_at_kst)*6 + minute(t.prediction_at_kst)//10"
        )
        query_params.append(str(files[profile_keys[0]][0]))
        columns.extend(f"rp.{GROUP_OUTPUT_COLUMNS[key][0]}" for key in profile_keys)
    if "usual_pf" in selected:
        stage_pf(db, files["usual_pf"], start)
        joins.append(
            "LEFT JOIN pf_profile pf ON pf.station_no=s.station_no "
            "AND pf.weekday=isodow(t.day) "
            "AND pf.slot_10min=hour(t.prediction_at_kst)*6 + minute(t.prediction_at_kst)//10"
        )
        columns.extend(f"pf.{name}" for name in GROUP_OUTPUT_COLUMNS["usual_pf"])
    recent_keys = [key for key in selected if key in RECENT_GROUPS]
    neighbors = tuple(key for key in selected if key in NEIGHBOR_GROUPS)
    nd_groups = tuple(key for key in selected if key in ND_GROUPS)
    if neighbors or nd_groups:
        stage_neighbors(db, inputs, neighbors, nd_groups)
    if recent_keys:
        # 관측되지 않은 시각도 학습셋에 남기고 최근 이용량만 NULL로 둡니다.
        recent_table = "recent_counts" if neighbors else "read_parquet(?)"
        joins.append(
            f"LEFT JOIN {recent_table} recent ON recent.station_no=s.station_no "
            "AND recent.prediction_at_kst=t.prediction_at_kst"
        )
        if not neighbors:
            query_params.append(str(files[recent_keys[0]][0]))
        columns.extend(f"recent.{GROUP_OUTPUT_COLUMNS[key][0]}" for key in recent_keys)
    if "holidays" in selected:
        load_holidays(db, files["holidays"][0])
        joins.append("LEFT JOIN holidays h ON h.day=t.day")
        columns.extend(
            (
                "h.name IS NOT NULL AS is_holiday",
                "h.name AS holiday_name",
                "coalesce(h.substitute, false) AS is_substitute_holiday",
            )
        )

    if "pressure" in selected:
        db.execute(
            "CREATE TEMP TABLE pressure AS " + PRESSURE_SQL,
            [[str(path) for path in files["pressure"]], start, end],
        )
        # 같은 시각에는 모든 서울 대여소가 직전 정각 값을 공유한다. 누락 시 NULL이다.
        joins.append("LEFT JOIN pressure p ON p.observed_at_kst=t.observation_hour")
        columns.append("p.sea_level_pressure_hpa")

    grid_groups = tuple(key for key in GRID_GROUPS if key in selected)
    for key in grid_groups:
        dtype = "FLOAT" if key == "weather" else "UTINYINT"
        values = GROUP_OUTPUT_COLUMNS[key]
        projections = ", ".join(
            f"try_cast({name} AS {dtype}) AS {name}" for name in values
        )
        db.execute(
            f"""
            CREATE TEMP TABLE {key} AS
            SELECT left(observed_at_kst,19)::TIMESTAMP AS observed_at,
                   nx::INTEGER AS nx, ny::INTEGER AS ny, {projections}
            FROM read_csv(?, header=true, all_varchar=true)
            WHERE left(observed_at_kst,19)::TIMESTAMP >= ?::DATE - INTERVAL '1 hour'
              AND left(observed_at_kst,19)::TIMESTAMP < ?::DATE - INTERVAL '1 hour'
            """,
            [[str(path) for path in files[key]], start, end],
        )
        joins.append(
            f"LEFT JOIN {key} ON {key}.observed_at=t.observation_hour "
            f"AND {key}.nx=s.nx::INTEGER AND {key}.ny=s.ny::INTEGER"
        )
    weather_info = stage_weather_fills(db, inputs, grid_groups) if grid_groups else None
    use_fills = bool(weather_info and weather_info["stations"])
    if use_fills:
        joins.append(
            "LEFT JOIN weather_fills wf ON wf.snapshot_month=s.snapshot_month "
            "AND wf.station_no=s.station_no AND wf.observed_at=t.observation_hour"
        )
    for key in grid_groups:
        for name in GROUP_OUTPUT_COLUMNS[key]:
            columns.append(
                f"coalesce({key}.{name}, wf.{name}) AS {name}" if use_fills else f"{key}.{name}"
            )
    if legacy and "precipitation" not in selected:
        columns.append("NULL::UTINYINT AS precipitation_type")

    transit = {mode: files[mode] for mode in ("bus", "subway") if mode in selected}
    if transit:
        load_transit(db, transit, start)
    for mode in transit:
        joins.append(
            f"LEFT JOIN transit_context {mode} ON {mode}.station_no=s.station_no "
            f"AND {mode}.weekday=isodow(t.day) AND {mode}.service_hour=hour(t.prediction_at_kst) "
            f"AND {mode}.transit_type='{mode}'"
        )
        columns.extend(
            f"{mode}.{value} AS {mode}_avg_{value}"
            for value in ("boardings", "alightings")
        )

    if "events" in selected:
        load_events(db, files["events"], start, end)
        joins.append(
            "LEFT JOIN event_context e ON e.station_no=s.station_no AND e.day=t.day"
        )
        columns.append(
            "CASE WHEN t.day >= (SELECT min(map_day) FROM event_mappings) "
            "THEN coalesce(e.event_count, 0) END AS nearby_scheduled_event_count"
        )

    if "population_sdot" in selected:
        joins.append(
            "LEFT JOIN read_parquet(?) pop "
            "ON pop.station_no=s.station_no AND pop.snapshot_month=s.snapshot_month "
            "AND pop.available_on <= t.day AND pop.weekday=isodow(t.day) "
            "AND pop.slot_10min=hour(t.prediction_at_kst)*6 + minute(t.prediction_at_kst)//10"
        )
        columns.extend(
            f"pop.{name}" for name in GROUP_OUTPUT_COLUMNS["population_sdot"]
        )
        query_params.append(str(files["population_sdot"][0]))

    for key in selected:
        if recipe := inputs.custom.get(key):
            join, values = stage_custom_feature(db, recipe, files[key][:-1], start, end)
            joins.append(join)
            columns.extend(values)

    # T4와 이웃 집계의 대여소 번호 범위는 아래 배치 루프에서 마지막에 바인딩한다.
    use_t4 = "recent_t4" in selected
    if use_t4 or nd_groups:
        stage_t4(db, files["recent_t4"], start, end)
    if nd_groups:
        stage_nd(db, nd_groups)
    if use_t4 and nd_groups:
        joins.append(
            "LEFT JOIN nd_recent t4 ON t4.station_no=s.station_no "
            "AND t4.prediction_at_kst=t.prediction_at_kst"
        )
    elif use_t4:
        joins.append(T4_JOIN)
    if use_t4:
        columns.extend(t4_column(name) for name in GROUP_OUTPUT_COLUMNS["recent_t4"])
    for key in neighbors:
        joins.append(neighbor_join(key))
        columns.extend(f"{key}.{name}" for name in GROUP_OUTPUT_COLUMNS[key])
    for key in nd_groups:
        join, values = nd_join(key)
        joins.append(join)
        columns.extend(values)

    query = (
        station_query(coordinates="srtm_elevation" in selected)
        + f"""
        , slots AS (
            SELECT t AS prediction_at_kst, t::DATE AS day,
                   date_trunc('hour',t) - INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observation_hour
            FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS time_grid(t)
        ), as_of_slots AS (
            SELECT slots.*, snapshots.snapshot_month, snapshots.available_on
            FROM slots ASOF JOIN snapshots ON slots.day >= snapshots.available_on
        )
        SELECT {", ".join(columns)}
        FROM as_of_slots t JOIN stations s USING (snapshot_month)
        {" ".join(joins)}
        WHERE nullif(s.station_no, '') IS NOT NULL
        """
    )
    order = " ORDER BY s.station_no, t.prediction_at_kst"
    if not recent_keys and not neighbors and not use_t4 and not nd_groups:
        db.sql(query + order, params=query_params).write_parquet(str(output), compression="zstd")
        return weather_info

    # 최근 실적은 월 수백만 행입니다. 번호순으로 나눠 조인하고 한 파일에
    # 차례로 써서 전체 대여소를 동시에 정렬할 때의 메모리 사용을 줄입니다.
    numbers = db.execute(
        STATION_SNAPSHOTS_SQL
        + "SELECT DISTINCT station_no FROM stations WHERE nullif(station_no, '') IS NOT NULL ORDER BY 1",
        [query_params[0]],
    ).fetchall()
    batch_size = 100 if neighbors or use_t4 or nd_groups else 400
    bound_pairs = 1 + len(neighbors) + len(nd_groups) + int(use_t4 and not nd_groups)
    writer = None
    try:
        for index in range(0, len(numbers), batch_size):
            group = numbers[index : index + batch_size]
            bounds = [group[0][0], group[-1][0]]
            rows = db.sql(
                query + " AND s.station_no BETWEEN ? AND ?" + order,
                params=query_params + bounds * bound_pairs,
            ).to_arrow_reader(100_000)
            if writer is None:
                writer = pq.ParquetWriter(output, rows.schema, compression="zstd")
            for batch in rows:
                writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()
        if use_t4 or nd_groups:
            db.execute("DROP TABLE t4_counts")
        if nd_groups:
            db.execute("DROP TABLE nd_recent")
    return weather_info


@local_job()
def build_monthly_dataset(
    drive: Path,
    output_dir: Path,
    month: str,
    features: tuple[str, ...] | None = None,
    *,
    progress: Callable[[BuildStage], None] | None = None,
    include_estimated_zeros: bool = False,
    region: str = SEOUL,
    expected_catalog: str | None = None,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> tuple[int, int]:
    """각 피처 조합의 월별 결과를 덮어쓰기 없이 저장합니다."""
    report = progress if progress is not None else lambda stage: None
    report(BuildStage.INPUTS)
    catalog = read_catalog(drive, region)
    if expected_catalog is not None and catalog.digest != expected_catalog:
        raise ValueError(
            "지역 카탈로그가 변경됐습니다. 목록을 새로고침한 뒤 생성하세요."
        )
    daejeon = region == DAEJEON
    if daejeon and include_estimated_zeros:
        raise ValueError("대전은 기록 기반 정답만 지원합니다.")
    legacy = features is None and not daejeon
    requested = DEFAULT_FEATURES if legacy else (features or ())
    inputs = find_month_inputs(
        drive,
        month,
        custom_keys=requested,
        region=region,
        check_status=include_estimated_zeros,
        horizon=horizon,
    )
    labels = (
        DAEJEON_LABELS
        if daejeon
        else FEATURE_LABELS
        | {key: recipe.label for key, recipe in inputs.custom.items()}
    )
    if unknown := set(requested) - labels.keys():
        raise ValueError(f"지원하지 않는 피처입니다. {', '.join(sorted(unknown))}")
    if inputs.missing_required:
        required = DAEJEON_REQUIRED if daejeon else REQUIRED_LABELS
        missing = ", ".join(required[key] for key in inputs.missing_required)
        raise ValueError(f"선택한 월의 필수 입력을 사용할 수 없습니다. {missing}")
    missing_features = [key for key in requested if key not in inputs.files]
    if legacy:
        missing_features = [key for key in missing_features if key != "precipitation"]
    if missing_features:
        missing = ", ".join(
            f"{labels[key]} ({inputs.custom_errors[key]})"
            if key in inputs.custom_errors
            else labels[key]
            for key in missing_features
        )
        raise ValueError(f"선택한 월에서 사용할 수 없는 피처입니다. {missing}")
    selected = tuple(key for key in labels if key in requested and key in inputs.files)
    # 기존 60분 학습·공유 목록과 다른 정답 구성이 섞이지 않게 분리한다.
    output_dir = horizon.dataset_root(output_dir)
    parent = regional_output(output_dir, region)
    if not legacy or include_estimated_zeros:
        parent /= feature_profile(
            selected, include_estimated_zeros=include_estimated_zeros
        )
    destination = parent / month
    if destination.exists():
        raise FileExistsError(f"이 월과 피처 조합은 이미 생성됐습니다. {destination}")

    used = inputs.dataset_source_paths(
        selected, include_estimated_zeros=include_estimated_zeros
    )
    status_files = inputs.files["rental_status"] if include_estimated_zeros else ()
    basis = (
        CONFIRMED_TARGET_BASIS
        if "target_evidence" in inputs.files
        else RECORDED_TARGET_BASIS
    )
    if status_files:
        basis = ESTIMATED_TARGET_BASIS
    sdot = inputs.files["population_sdot"] if "population_sdot" in selected else ()
    sdot_pending = None
    sdot_versions = ()
    if sdot:
        sdot_pending = sdot[0].with_name(SDOT_PENDING)
        if sdot_pending.exists():
            raise ValueError("S-DoT 갱신이 끝난 뒤 학습셋을 다시 생성하세요.")
        sdot_versions = file_versions(sdot)
        sdot_metadata = read_sdot_manifest(sdot[1], inputs.start)
        if sdot_metadata is None or sdot_metadata.get("features_sha256") != checksum(
            sdot[0]
        ):
            raise ValueError(
                "S-DoT 피처와 manifest의 체크섬이 일치하지 않습니다. "
                "S-DoT를 --refresh로 다시 정제하세요."
            )
    initial_versions = file_versions(used)
    sources = [
        {"path": local_data.source_name(path, drive), "sha256": checksum(path)}
        for path in used
    ]
    local_only = any(
        srtm_local_only((*inputs.files[key], *inputs.dependencies.get(key, ())))
        for key in selected
        if key == "srtm_elevation" or key in inputs.custom
    )
    source_hashes = {s["path"]: s["sha256"] for s in sources}
    validate_status_sources(status_files, source_hashes)
    recent_info = None
    if not daejeon and (
        recent_key := next(
            (key for key in selected if key in RECENT_INPUT_GROUPS), None
        )
    ):
        recent_info = recent_metadata(
            inputs.files[recent_key][0], inputs.start, "target_evidence" in inputs.files
        )
        if not recent_info:
            raise ValueError("직전 이용량의 적용 월과 운영·수집 기준을 확인하세요.")
    rental_info = None
    if profile_key := next(
        (key for key in selected if key in RENTAL_PROFILE_GROUPS), None
    ):
        rental_info = profile_metadata(inputs.files[profile_key][0], inputs.start)
        expected_basis = (
            "confirmed" if "target_evidence" in inputs.files else "recorded"
        )
        if not rental_info or rental_info["basis"] != expected_basis:
            raise ValueError("평소 이용량의 적용 월과 운영·수집 기준을 확인하세요.")
        if any(source_hashes.get(k) != v for k, v in rental_info["sources"].items()):
            raise ValueError("평소 이용량 입력 버전이 다릅니다. 다시 정제하세요.")
    if sdot_pending is not None and (
        sdot_pending.exists() or file_versions(sdot) != sdot_versions
    ):
        raise ValueError("S-DoT 입력 확인 중 파일이 변경됐습니다. 다시 실행하세요.")
    report(BuildStage.FEATURES)
    with TemporaryDirectory(prefix="moduta-month-", dir=scratch_root()) as temp:
        scratch = Path(temp)
        feature_path, targets = (
            scratch / "features.parquet",
            scratch / "targets.parquet",
        )
        with duckdb.connect(
            config={
                "temp_directory": str(scratch),
                "memory_limit": duckdb_memory_limit(),
                "threads": 2,
                "preserve_insertion_order": False,
            }
        ) as db:
            weather_info = None
            if daejeon:
                station_hashes = tuple(
                    source_hashes[local_data.source_name(file, drive)]
                    for file in inputs.files["stations"]
                )
                daejeon_monthly.write_features(
                    db, inputs, selected, feature_path, station_hashes=station_hashes
                )
            else:
                weather_info = write_features(db, inputs, selected, feature_path, legacy=legacy)
            feature_count = pq.read_metadata(feature_path).num_rows
            if not feature_count:
                raise ValueError("선택한 월에 사용할 수 있는 대여소 기준판이 없습니다.")
            report(BuildStage.TARGETS)
            if daejeon:
                shutil.copyfile(inputs.files["rentals"][0], targets)
            else:
                write_targets(
                    db,
                    inputs.files["rentals"],
                    inputs.start,
                    inputs.end,
                    targets,
                    evidence=inputs.files.get("target_evidence", ()),
                    status_files=status_files,
                    horizon=horizon,
                )
            report(BuildStage.QUALITY)
            quality = inspect_quality(
                db, feature_path, targets, inputs.start, inputs.end, horizon=horizon
            )
            neighbors = tuple(key for key in selected if key in NEIGHBOR_GROUPS)
            if neighbors:
                quality["neighbor_coverage"] = neighbor_coverage(db, neighbors)
            nd_groups = tuple(key for key in selected if key in ND_GROUPS)
            if nd_groups:
                quality.setdefault("neighbor_coverage", {}).update(
                    nd_coverage(db, feature_path, nd_groups)
                )
            for key in selected:
                if (recipe := inputs.custom.get(key)) and all(
                    quality["feature_missing"][column]["count"] == feature_count
                    for column in recipe.output_columns
                ):
                    raise ValueError(
                        f"{recipe.label} · 학습셋에 연결되는 값이 없습니다. "
                        "대여소·격자 키와 값의 유지 시간을 확인하세요."
                    )
        target_count = pq.read_metadata(targets).num_rows
        if recent_info:
            # 정답과 직전 이용량의 당월 실적은 같아야 합니다. 새로 추가된 전월도 검사합니다.
            recent_paths = {
                f"{RENTAL_COUNTS}/{day:%Y-%m}.parquet"
                for day in (inputs.start, inputs.start - timedelta(days=1))
            }
            actual = {
                item["path"]: item["sha256"]
                for item in sources
                if item["path"] in TARGET_EVIDENCE_FILES or item["path"] in recent_paths
            }
            if actual != recent_info.get("sources"):
                raise ValueError(
                    "10분 집계 또는 운영·수집 근거가 바뀌었습니다. 직전 이용량을 다시 정제하세요."
                )
        if file_versions(used) != initial_versions or (
            sdot_pending is not None and sdot_pending.exists()
        ):
            raise ValueError(
                "학습셋 생성 중 입력 파일이 변경됐습니다. 다시 실행하세요."
            )
        dataset_id = dataset_checksum((feature_path, targets))
        report(BuildStage.SAVE)
        metadata = {
            "schema_version": 2,
            "month": month,
            "dataset_id": dataset_id,
            "code": code_version(),
            "quality_file": "quality.json",
            "feature_groups": selected,
            "local_only": local_only,
            "rental_profile": rental_info,
            "usual_pf": pf_metadata(inputs.files["usual_pf"], inputs.start)
            if "usual_pf" in selected else None,
            "recent_usage": recent_info,
            "neighbor_nd": nd_metadata(selected, inputs.files),
            "recent_t4": {
                "basis": "recorded_nonempty_buckets_v1",
                "previous_month_available": len(inputs.files["recent_t4"]) == 2,
            } if "recent_t4" in selected else None,
            "regional_catalog_sha256": catalog.digest,
            "feature_rows": feature_count,
            "target_rows": target_count,
            "max_minutes": horizon.max_minutes,
            "target_columns": horizon.target_columns,
            "pressure_release": PRESSURE_RELEASE if "pressure" in selected else None,
            "weather_lag_minutes": WEATHER_LAG_MINUTES
            if {"weather", "precipitation", "pressure"}.intersection(selected)
            else None,
            "transit_history_days": TRANSIT_HISTORY_DAYS
            if {"bus", "subway"}.intersection(selected)
            else None,
            "events_retrospective": "events" in selected,
            "target_basis": basis,
            "include_estimated_zeros": include_estimated_zeros,
            "source_files": [source["path"] for source in sources],
            "source_versions": sources,
            "custom_features": {
                key: {
                    **json.loads(recipe.content),
                    "output_columns": recipe.output_columns,
                }
                for key in selected
                if (recipe := inputs.custom.get(key))
            },
        }
        if weather_info:
            metadata["weather_fallback"] = weather_info
        if daejeon:
            metadata["region"] = region
            metadata["dc_case"] = daejeon_monthly.CASE if "dc" in selected else None
            metadata["online_availability_verified"] = False
        quality["dataset_id"] = dataset_id
        quality_path = scratch / "quality.json"
        quality_path.write_text(
            json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest = scratch / "manifest.json"
        manifest.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 복사가 끝난 결과만 완성된 월 폴더 이름으로 게시합니다.
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".publish-") as temp_out:
            ready = Path(temp_out)
            for file in (feature_path, targets, manifest, quality_path):
                shutil.copyfile(file, ready / file.name)
            commit_directory(ready, destination)
    return feature_count, target_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--month", required=True)
    parser.add_argument(
        "--max-minutes",
        type=int,
        choices=SUPPORTED_HORIZONS,
        default=DEFAULT_HORIZON.max_minutes,
        help="정답의 최대 예측 시간(분)",
    )
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), default=SEOUL)
    parser.add_argument(
        "--include-estimated-zeros", action="store_true", help="정답에만 추정 0건 포함"
    )
    parser.add_argument(
        "--features", nargs="*", help="기본 피처 이름 또는 등록된 custom_ ID"
    )
    args = parser.parse_args()
    selected = tuple(args.features) if args.features is not None else None
    try:
        features, targets = build_monthly_dataset(
            args.drive_root,
            args.output_dir,
            args.month,
            selected,
            include_estimated_zeros=args.include_estimated_zeros,
            region=args.region,
            horizon=PredictionHorizon(args.max_minutes),
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(f"{args.month} 저장 · 피처 {features:,}행 · 정답 {targets:,}행")


if __name__ == "__main__":
    main()
