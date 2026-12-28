"""Generate a monthly set of selected features and observed targets."""

import argparse
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from ai_backend.core import settings as storage_settings
from ai_backend.duckdb_config import monthly_config
from ai_backend.features import (
    bundle_generation,
    daejeon_monthly,
    local_data,
    target_bundle,
    unified,
)
from ai_backend.features.custom_features import stage_custom_feature
from ai_backend.features.daejeon_periods import split
from ai_backend.features.data_versions import (
    checksum,
    code_version,
    dataset_checksum,
    file_versions,
)
from ai_backend.features.dataset_catalog import (
    feature_profile,
)
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.monthly_context import (
    calendar_columns,
    load_events,
    load_holidays,
    load_transit,
)
from ai_backend.features.monthly_inputs import (
    CAPACITY_JOIN,
    DAEJEON_PRESSURE_RELEASE,
    DAEJEON_WEATHER_VERSION,
    PRESSURE_RELEASE,
    SRTM_JOIN,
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
from ai_backend.features.profile_versions import GRID_GROUPS
from ai_backend.features.regions import DAEJEON, SEOUL, regional_output
from ai_backend.features.registry import (
    DEFAULT_FEATURES,
    GROUP_OUTPUT_COLUMNS,
    ND_GROUPS,
    NEIGHBOR_GROUPS,
    RECENT_GROUPS,
    RECENT_INPUT_GROUPS,
    RENTAL_COUNTS,
    RENTAL_PROFILE_GROUPS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.features.seoul_weather import (
    stage_pressure,
    stage_weather_fills,
)
from ai_backend.features.sharing_policy import NOTICE, check_dataset, srtm_local_only
from ai_backend.features.station_batches import BatchCallback, write_station_batches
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
from ai_backend.storage.inputs import comparable_sources, seoul_source_metadata
from ai_backend.training import daejeon_policy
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


def write_features(
    db: duckdb.DuckDBPyConnection,
    inputs: MonthInputs,
    selected: tuple[str, ...],
    output: Path,
    *,
    legacy: bool,
    batch_progress: BatchCallback | None = None,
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
    query_params = []
    # 한 달에 적용된 기준판과 시각은 배치마다 바뀌지 않는다. 기준판 선택은
    # 대여소를 나누기 전에 월 전체에 적용해 게시일 다음 날 규칙을 유지한다.
    station_sql = station_query(coordinates="srtm_elevation" in selected)
    station_file = str(files["stations"][0])
    db.execute(
        "CREATE TEMP TABLE monthly_slots AS " + station_sql + f"""
        , slots AS (
            SELECT t AS prediction_at_kst, t::DATE AS day,
                   date_trunc('hour',t) - INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observation_hour
            FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS time_grid(t)
        )
        SELECT slots.*, snapshots.snapshot_month, snapshots.available_on
        FROM slots ASOF JOIN snapshots ON slots.day >= snapshots.available_on
        """, [station_file, start, end],
    )
    db.execute(
        "CREATE TEMP TABLE monthly_stations AS " + station_sql + """
        SELECT * FROM stations WHERE nullif(station_no, '') IS NOT NULL
        AND snapshot_month IN (SELECT snapshot_month FROM monthly_slots)
        """, [station_file],
    )
    columns.extend(calendar_columns(selected))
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

    grid_groups = tuple(key for key in GRID_GROUPS if key in selected)
    weather_info = stage_weather_fills(db, inputs, grid_groups) if grid_groups else {}
    if "pressure" in selected:
        weather_info["pressure_previous_hours"] = stage_pressure(db, inputs)
        joins.append("LEFT JOIN pressure p ON p.observed_at_kst=t.observation_hour")
        columns.append("p.sea_level_pressure_hpa")

    for key in grid_groups:
        joins.append(
            f"LEFT JOIN {key} ON {key}.observed_at=t.observation_hour "
            f"AND {key}.nx=s.nx::INTEGER AND {key}.ny=s.ny::INTEGER"
        )
    use_fills = bool(weather_info.get("stations"))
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

    query = f"""
        SELECT {", ".join(columns)}
        FROM monthly_slots t JOIN monthly_stations s USING (snapshot_month)
        {" ".join(joins)}
        WHERE s.station_no BETWEEN ? AND ?
        ORDER BY s.station_no, t.prediction_at_kst
    """
    stations = [row[0] for row in db.execute(
        "SELECT DISTINCT station_no FROM monthly_stations ORDER BY 1"
    ).fetchall()]
    if not stations:
        raise ValueError("선택한 월에 사용할 수 있는 대여소 기준판이 없습니다.")
    bound_pairs = 1 + len(neighbors) + len(nd_groups) + int(use_t4 and not nd_groups)
    try:
        write_station_batches(
            db, output, stations, unified.project(query, inputs.unified_schema, selected),
            lambda lo, hi: query_params + [lo, hi] * bound_pairs,
            batch_progress=batch_progress,
        )
    finally:
        db.execute("DROP TABLE monthly_stations; DROP TABLE monthly_slots")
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
    batch_progress: BatchCallback | None = None,
    include_estimated_zeros: bool = False,
    region: str = SEOUL,
    target_policy: str | None = None,
    expected_catalog: str | None = None,
    unified_revision: int | None = None,
    expected_station_identity: bool | None = None,
    target_mode: str | None = None,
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
    if target_policy is not None and (
        not daejeon or target_policy not in daejeon_policy.BASES
    ):
        raise ValueError("대전에서만 정답 정책 A·B·C를 선택할 수 있습니다.")
    policy = target_policy or "A"
    if daejeon and include_estimated_zeros:
        raise ValueError("대전의 기본값은 기록 기반 정답입니다. 추정 0건은 --target-policy B 또는 C로 선택하세요.")
    common = unified_revision is not None
    require_estimated = common and (include_estimated_zeros or policy != "A")
    if common:
        policy, include_estimated_zeros = "A", False
    legacy = features is None and not daejeon and not common
    requested = DEFAULT_FEATURES if legacy else (features or ())
    inputs = find_month_inputs(
        drive,
        month,
        custom_keys=None if common else requested, strict=common,
        region=region,
        check_status=common or include_estimated_zeros,
        horizon=horizon,
        target_mode=target_mode,
    )
    if daejeon and expected_station_identity is not None and (
        expected_station_identity != ("station_identity" in inputs.files)
    ):
        raise ValueError("대전 내부 ID 적용 여부가 실행 계획과 다릅니다.")
    output_dir = horizon.dataset_root(output_dir)
    if common:
        requested = unified.groups_for(region, inputs.custom)
        if features is not None and tuple(features) != requested:
            raise ValueError("공통 학습셋의 피처 정의가 변경됐습니다. 다시 확인하세요.")
        schema = unified.schema_for(region, inputs.custom, "station_identity" in inputs.files,
                                    policy, include_estimated_zeros, horizon.max_minutes)
        inputs = replace(inputs, unified_schema=schema)
    selected = inputs.select_features(requested, legacy=legacy, unified=common)
    parent = regional_output(output_dir, region)
    # 기본 호출도 같은 기상 정책 경로에 쓴다. 강수형태 자료가 없는 달에도
    # 기본 스키마는 NULL 열을 포함하므로 명시적으로 강수형태를 뺀 조합과 구분한다.
    groups = requested if common else DEFAULT_FEATURES if legacy else selected
    parent /= unified.profile_name(schema, unified_revision) if common else feature_profile(
        groups, include_estimated_zeros=include_estimated_zeros,
        region=region, station_identity=daejeon and "station_identity" in inputs.files,
        target_policy=policy,
    )
    destination = parent / month
    if destination.exists() and not common:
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
    if policy != "A" and not inputs.can_estimate_targets:
        raise ValueError(inputs.custom_errors.get(
            "daejeon_estimates", "대전 B·C에는 내부 ID와 60분 기준 정답, 10분 실적이 필요합니다."
        ))
    # 사전 생성된 120분 정답은 정책 A에서만 그대로 읽는다.
    extended = daejeon and (policy != "A" or (inputs.extended_targets and horizon.max_minutes == 120))
    scope = None
    if extended:
        from ai_backend.training.daejeon_targets import (
            policy_inputs,
            receipt_scope,
            write_augmented,
        )
        extra = policy_inputs(drive, inputs, policy)
        used = (*used, *extra)
        basis = daejeon_policy.BASES[policy]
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
    estimates_paths, reason = bundle_generation.estimate_inputs(drive, inputs) if common else ((), "")
    if require_estimated and not estimates_paths:
        raise ValueError(f"{month} · {reason}")
    estimate_versions = file_versions(estimates_paths)
    estimate_sources = bundle_generation.source_records(drive, estimates_paths)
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
    if common:
        local_only = local_only or srtm_local_only((*used, *estimates_paths))
    source_hashes = {s["path"]: s["sha256"] for s in sources}
    comparable = comparable_sources(source_hashes)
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
    if not daejeon and (profile_key := next(
        (key for key in selected if key in RENTAL_PROFILE_GROUPS), None
    )):
        rental_info = profile_metadata(inputs.files[profile_key][0], inputs.start)
        expected_basis = (
            "confirmed" if "target_evidence" in inputs.files else "recorded"
        )
        if not rental_info or rental_info["basis"] != expected_basis:
            raise ValueError("평소 이용량의 적용 월과 운영·수집 기준을 확인하세요.")
        if any(
            comparable.get(k) != v
            for k, v in comparable_sources(rental_info["sources"]).items()
        ):
            raise ValueError("평소 이용량 입력 버전이 다릅니다. 다시 정제하세요.")
    if sdot_pending is not None and (
        sdot_pending.exists() or file_versions(sdot) != sdot_versions
    ):
        raise ValueError("S-DoT 입력 확인 중 파일이 변경됐습니다. 다시 실행하세요.")

    def check_inputs():
        if file_versions(estimates_paths) != estimate_versions or file_versions(used) != initial_versions or (
            sdot_pending is not None and sdot_pending.exists()
        ):
            raise ValueError(
                "학습셋 생성 중 입력 파일이 변경됐습니다. 다시 실행하세요."
            )

    # CLI 직접 출력은 게시 함수를 거치지 않는다. Drive에 임시 사본을 만들기 전에 검사한다.
    shared_output = common and destination.resolve().is_relative_to(drive.resolve())
    if shared_output and local_only:
        raise ValueError(NOTICE)
    if common and destination.exists():
        return bundle_generation.add_estimates(destination, inputs, estimates_paths,
            estimate_sources, horizon, sources, catalog.digest, check_inputs, shared=shared_output)
    if common and unified_revision > 1:
        check_inputs()
        reused = unified.reuse_previous(destination, schema, unified_revision, sources,
            [key for key in groups if key not in selected], catalog.digest, local_only, check_inputs, estimate_sources,
            shared=shared_output)
        if reused:
            report(BuildStage.SAVE)
            return reused
    report(BuildStage.FEATURES)
    with TemporaryDirectory(prefix="moduta-month-", dir=scratch_root()) as temp:
        scratch = Path(temp)
        feature_path, targets = (
            scratch / "features.parquet",
            scratch / (target_bundle.RECORDED if common else "targets.parquet"),
        )
        with duckdb.connect(config=monthly_config(scratch)) as db:
            weather_info = None
            if daejeon:
                station_hashes = tuple(
                    source_hashes[local_data.source_name(file, drive)]
                    for file in inputs.files["stations"]
                )
                if "station_identity" in inputs.files:
                    paths = inputs.files["station_identity"]
                    frozen = daejeon_monthly.identity_snapshot(
                        paths, tuple(source_hashes[local_data.source_name(p, drive)] for p in paths),
                        scratch, month, inputs.files["stations"][1],
                    )
                    # 피처와 정답이 같은 사본을 읽고 출처에는 원본 경로를 남긴다.
                    rentals = inputs.files["rentals"]
                    if "prebuilt_release" not in inputs.files:
                        rentals = daejeon_monthly.target_snapshot(
                            drive, month, rentals, frozen[-1],
                            tuple(source_hashes[local_data.source_name(p, drive)] for p in rentals),
                            scratch / "target-snapshot",
                        )
                    inputs = replace(inputs, files={
                        **inputs.files, "station_identity": frozen, "rentals": rentals,
                    })
                rental_info, recent_info = daejeon_monthly.write_features(
                    db, inputs, selected, feature_path, station_hashes=station_hashes
                )
            else:
                weather_info = write_features(
                    db, inputs, selected, feature_path, legacy=legacy, batch_progress=batch_progress
                )
            feature_count = pq.read_metadata(feature_path).num_rows
            if not feature_count:
                raise ValueError("선택한 월에 사용할 수 있는 대여소 기준판이 없습니다.")
            report(BuildStage.TARGETS)
            if extended:
                scope = receipt_scope(inputs, extra)
                estimates = write_augmented(db, inputs, extra, policy, targets, horizon=horizon)
            elif daejeon and horizon.max_minutes == 30 and "station_identity" in inputs.files:
                db.sql("""SELECT station_no,prediction_at_kst,target_rental_0_30,target_return_0_30
                          FROM read_parquet(?) WHERE target_rental_0_30 IS NOT NULL""",
                       params=[str(inputs.files["rentals"][0])]).write_parquet(str(targets), compression="zstd")
            elif daejeon:
                original = inputs.files["rentals"][0]
                shutil.copyfile(original, targets)
                if "prebuilt_release" in inputs.files:
                    digest = checksum(targets)
                    if digest != source_hashes[local_data.source_name(original, drive)]:
                        raise ValueError("대전 사전 생성 정답이 복사 중 변경됐습니다.")
                    from ai_backend.training.daejeon_targets import prebuilt_scope

                    release = daejeon_monthly.validate_prebuilt(
                        inputs.files["prebuilt_release"][0], month,
                        inputs.files.get("station_identity"), digest,
                    )
                    scope = prebuilt_scope(inputs, release)
            else:
                write_targets(
                    db,
                    inputs.files["rentals"],
                    inputs.start,
                    inputs.end,
                    targets,
                    evidence=inputs.files.get("target_evidence", ()),
                    status_files=status_files,
                    batch_progress=batch_progress,
                    horizon=horizon,
                )
            report(BuildStage.QUALITY)
            quality = inspect_quality(
                db, feature_path, targets, inputs.start, inputs.end, horizon=horizon
            )
            if common:
                unified.validate_fields(feature_path, schema)
                from ai_backend.features.monthly_quality import feature_coverage
                quality.update(feature_coverage(db, feature_path, schema))
            neighbors = tuple(key for key in selected if key in NEIGHBOR_GROUPS)
            if neighbors:
                quality["neighbor_coverage"] = neighbor_coverage(db, neighbors)
            nd_groups = tuple(key for key in selected if key in ND_GROUPS)
            if nd_groups:
                quality.setdefault("neighbor_coverage", {}).update(
                    nd_coverage(db, feature_path, nd_groups)
                )
            for key in selected:
                if not common and (recipe := inputs.custom.get(key)) and all(
                    quality["feature_missing"][column]["count"] == feature_count
                    for column in recipe.output_columns
                ):
                    raise ValueError(
                        f"{recipe.label} · 학습셋에 연결되는 값이 없습니다. "
                        "대여소·격자 키와 값의 유지 시간을 확인하세요."
                    )
        target_count = pq.read_metadata(targets).num_rows
        if recent_info and not daejeon:
            # 정답과 직전 이용량의 당월 실적은 같아야 합니다. 새로 추가된 전월도 검사합니다.
            recent_paths = {
                f"{RENTAL_COUNTS}/{day:%Y-%m}.parquet"
                for day in (inputs.start, inputs.start - timedelta(days=1))
            }
            actual = {
                path: digest
                for path, digest in comparable.items()
                if path in TARGET_EVIDENCE_FILES or path in recent_paths
            }
            if actual != comparable_sources(recent_info["sources"]):
                raise ValueError(
                    "10분 집계 또는 운영·수집 근거가 바뀌었습니다. 직전 이용량을 다시 정제하세요."
                )
        check_inputs()
        dataset_id = dataset_checksum((feature_path, targets))
        report(BuildStage.SAVE)
        metadata = {
            "schema_version": 2,
            "month": month,
            "dataset_id": dataset_id,
            "code": code_version(),
            "quality_file": "quality.json",
            "feature_groups": groups,
            "missing_optional_groups": [key for key in groups if key not in selected],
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
            **({"sdot_history_end_exclusive": sdot_metadata["history_end_exclusive"]}
               if sdot else {}),
            "target_basis": basis,
            "include_estimated_zeros": include_estimated_zeros,
            "source_files": [source["path"] for source in sources],
            "source_versions": sources,
            "custom_features": {
                key: {
                    **json.loads(recipe.content),
                    "output_columns": recipe.output_columns,
                }
                for key in groups
                if (recipe := inputs.custom.get(key))
            },
        }
        if common:
            metadata.update(region=region, unified_schema=schema, schema_id=unified.digest(schema),
                            revision=unified_revision)
        if not daejeon:
            metadata.update(seoul_source_metadata(source_hashes))
        if weather_info:
            metadata["weather_fallback"] = weather_info
        if daejeon:
            metadata["region"] = region
            if "pressure" in selected:
                metadata["pressure_release"] = DAEJEON_PRESSURE_RELEASE
            if {"weather", "precipitation"}.intersection(selected):
                metadata["weather_version"] = DAEJEON_WEATHER_VERSION
            metadata.update(daejeon_policy.metadata(basis))
            metadata["target_horizon_minutes"] = horizon.max_minutes
            if scope is not None:
                metadata["target_receipt_scope"] = scope
            if policy == "A" and horizon.max_minutes == 120:
                metadata["target_mode"] = "augmented" if extended else "prebuilt"
            metadata["target_windows"] = [f"{lo}_{hi}" for lo, hi in horizon.intervals]
            if policy != "A":
                metadata["include_estimated_zeros"] = True
                quality["estimated_target_windows"] = estimates
            if "station_identity" in inputs.files:
                metadata["station_identity"] = {
                    "version": "station_rekey_v1",
                    "category": "model_station_id",
                    "snapshot_month": (inputs.start - timedelta(days=1)).strftime("%Y-%m"),
                    "join_key": "station_no",
                }
            metadata["split"] = split(month)
            metadata["gap_policy"] = "within_split"
            metadata["dc_case"] = daejeon_monthly.CASE if "dc" in selected else None
            metadata["online_availability_verified"] = False
        quality["dataset_id"] = dataset_id
        files = [feature_path, targets]
        if common:
            bundle_generation.initialize(metadata, quality, feature_path, targets, reason)
            if estimates_paths:
                bundle_generation.build_estimated(scratch, feature_path, metadata, quality,
                    inputs, estimates_paths, estimate_sources, horizon)
                files.append(scratch / target_bundle.ESTIMATED)
                check_inputs()
        quality_path = scratch / "quality.json"
        quality_path.write_text(
            json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if common:
            metadata["quality_sha256"] = checksum(quality_path)
        manifest = scratch / "manifest.json"
        manifest.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if shared_output:
            check_dataset(scratch, metadata)
        # 복사가 끝난 결과만 완성된 월 폴더 이름으로 게시합니다.
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".publish-") as temp_out:
            ready = Path(temp_out)
            for file in (*files, manifest, quality_path):
                shutil.copyfile(file, ready / file.name)
            commit_directory(ready, destination)
    return feature_count, target_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=storage_settings.TRAINING_SETS)
    parser.add_argument("--month", required=True)
    parser.add_argument("--unified-revision", type=int, help="월별 공통 학습셋 판본 번호")
    parser.add_argument(
        "--max-minutes",
        type=int,
        choices=SUPPORTED_HORIZONS,
        default=DEFAULT_HORIZON.max_minutes,
        help="정답의 최대 예측 시간(분)",
    )
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), default=SEOUL)
    parser.add_argument(
        "--target-policy", choices=tuple(daejeon_policy.BASES), type=str.upper,
        help="대전 A 실기록만(기본), B V4 추정 0건 포함, C 추정 포함 구간의 학습 가중치 0.5",
    )
    parser.add_argument("--include-estimated-zeros", action="store_true", help="정답에만 추정 0건 포함")
    parser.add_argument(
        "--features", nargs="*", help="기본 피처 이름 또는 등록된 custom_ ID"
    )
    args = parser.parse_args()
    if args.unified_revision is not None and args.features is not None:
        parser.error("공통 학습셋 모드에서 --features를 함께 지정할 수 없습니다.")
    selected = tuple(args.features) if args.features is not None else None
    try:
        features, targets = build_monthly_dataset(
            args.drive_root,
            args.output_dir,
            args.month,
            selected,
            unified_revision=args.unified_revision,
            include_estimated_zeros=args.include_estimated_zeros,
            target_policy=args.target_policy,
            region=args.region,
            horizon=PredictionHorizon(args.max_minutes),
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(f"{args.month} 저장 · 피처 {features:,}행 · 정답 {targets:,}행")


if __name__ == "__main__":
    main()
