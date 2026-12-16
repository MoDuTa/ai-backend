"""Generate a monthly set of selected features and observed targets."""

import argparse
import json
import shutil
from collections import defaultdict
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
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
    STATION_SNAPSHOTS_SQL,
    TRANSIT_HISTORY_DAYS,
    WEATHER_LAG_MINUTES,
    MonthInputs,
    find_month_inputs,
    read_sdot_manifest,
)
from ai_backend.features.monthly_quality import inspect_quality
from ai_backend.features.registry import (
    DEFAULT_FEATURES,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
    REQUIRED_LABELS,
)
from ai_backend.local_job import local_job
from ai_backend.preprocessing.sdot import SDOT_PENDING
from ai_backend.scratch import scratch_root
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
    write_targets,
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
) -> None:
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

    for key, dtype in (("weather", "FLOAT"), ("precipitation", "UTINYINT")):
        values = GROUP_OUTPUT_COLUMNS[key]
        if key not in selected:
            if legacy and key == "precipitation":
                columns.append("NULL::UTINYINT AS precipitation_type")
            continue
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
        columns.extend(f"{key}.{name}" for name in values)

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

    query_params = [str(files["stations"][0]), start, end]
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

    db.sql(
        STATION_SNAPSHOTS_SQL
        + f"""
        , snapshots AS (
            SELECT available_on,
                   max(max(snapshot_month)) OVER (ORDER BY available_on) AS snapshot_month
            FROM snapshot_dates GROUP BY available_on
        ), slots AS (
            SELECT t AS prediction_at_kst, t::DATE AS day,
                   date_trunc('hour',t) - INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observation_hour
            FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS time_grid(t)
        ), as_of_slots AS (
            SELECT slots.*, snapshots.snapshot_month
            FROM slots ASOF JOIN snapshots ON slots.day >= snapshots.available_on
        )
        SELECT {", ".join(columns)}
        FROM as_of_slots t JOIN stations s USING (snapshot_month)
        {" ".join(joins)}
        WHERE nullif(s.station_no, '') IS NOT NULL
        ORDER BY s.station_no, t.prediction_at_kst
        """,
        params=query_params,
    ).write_parquet(str(output), compression="zstd")


@local_job()
def build_monthly_dataset(
    drive: Path,
    output_dir: Path,
    month: str,
    features: tuple[str, ...] | None = None,
    *,
    progress: Callable[[BuildStage], None] | None = None,
    expected_catalog: str | None = None,
) -> tuple[int, int]:
    """각 피처 조합의 월별 결과를 덮어쓰기 없이 저장합니다."""
    report = progress if progress is not None else lambda stage: None
    report(BuildStage.INPUTS)
    catalog = read_catalog(drive, "seoul")
    if expected_catalog is not None and catalog.digest != expected_catalog:
        raise ValueError(
            "지역 카탈로그가 변경됐습니다. 목록을 새로고침한 뒤 생성하세요."
        )
    legacy = features is None
    requested = DEFAULT_FEATURES if legacy else features
    inputs = find_month_inputs(drive, month, custom_keys=requested)
    labels = FEATURE_LABELS | {
        key: recipe.label for key, recipe in inputs.custom.items()
    }
    if unknown := set(requested) - labels.keys():
        raise ValueError(f"지원하지 않는 피처입니다. {', '.join(sorted(unknown))}")
    if inputs.missing_required:
        missing = ", ".join(REQUIRED_LABELS[key] for key in inputs.missing_required)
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
    parent = output_dir if legacy else output_dir / feature_profile(selected)
    destination = parent / month
    if destination.exists():
        raise FileExistsError(f"이 월과 피처 조합은 이미 생성됐습니다. {destination}")

    used = inputs.dataset_source_paths(selected)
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
            write_features(db, inputs, selected, feature_path, legacy=legacy)
            feature_count = pq.read_metadata(feature_path).num_rows
            if not feature_count:
                raise ValueError("선택한 월에 사용할 수 있는 대여소 기준판이 없습니다.")
            report(BuildStage.TARGETS)
            write_targets(
                db,
                inputs.files["rentals"],
                inputs.start,
                inputs.end,
                targets,
                evidence=inputs.files.get("target_evidence", ()),
            )
            report(BuildStage.QUALITY)
            quality = inspect_quality(
                db, feature_path, targets, inputs.start, inputs.end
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
        sources = [
            {"path": path.relative_to(drive).as_posix(), "sha256": checksum(path)}
            for path in used
        ]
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
            "regional_catalog_sha256": catalog.digest,
            "feature_rows": feature_count,
            "target_rows": target_count,
            "weather_lag_minutes": WEATHER_LAG_MINUTES
            if {"weather", "precipitation"}.intersection(selected)
            else None,
            "transit_history_days": TRANSIT_HISTORY_DAYS
            if {"bus", "subway"}.intersection(selected)
            else None,
            "events_retrospective": "events" in selected,
            "target_basis": CONFIRMED_TARGET_BASIS
            if "target_evidence" in inputs.files
            else RECORDED_TARGET_BASIS,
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
            ready.rename(destination)
    return feature_count, target_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--month", required=True)
    parser.add_argument(
        "--features", nargs="*", help="기본 피처 이름 또는 등록된 custom_ ID"
    )
    args = parser.parse_args()
    selected = tuple(args.features) if args.features is not None else None
    try:
        features, targets = build_monthly_dataset(
            args.drive_root, args.output_dir, args.month, selected
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(f"{args.month} 저장 · 피처 {features:,}행 · 정답 {targets:,}행")


if __name__ == "__main__":
    main()
