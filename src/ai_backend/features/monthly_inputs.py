"""Find source files that contain usable input for a selected prediction month."""

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.custom_features import (
    CustomFeature,
    has_values,
    load_custom_features,
)
from ai_backend.features.dataset_catalog import (
    MONTH_PATTERN,
    holiday_items,
)
from ai_backend.features.registry import (
    HOLIDAY_FILES,
    NEARBY_TRANSIT,
    PRECIPITATION_FILES,
    RENTAL_COUNTS,
    REQUIRED_LABELS,
    SDOT_FEATURE_FILE,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
    WEATHER_FILES,
)
from ai_backend.preprocessing.sdot import SDOT_PENDING
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication

TRANSIT_HISTORY_DAYS = 56
WEATHER_LAG_MINUTES = 60
# 교통·행사 매핑과 같이 기준월과 게시 다음 날 중 늦은 날부터 적용합니다.
STATION_SNAPSHOTS_SQL = """
WITH stations AS (
    SELECT snapshot_month, try_cast(portal_modified_date AS DATE) AS published_on,
           ltrim(trim(station_no), '0') AS station_no, nx, ny
    FROM read_csv(?, header=true, all_varchar=true)
), snapshot_dates AS (
    SELECT snapshot_month,
           greatest(try_strptime(snapshot_month, '%Y-%m')::DATE,
                    max(published_on) + 1) AS available_on
    FROM stations GROUP BY snapshot_month
    HAVING max(published_on) IS NOT NULL AND try_strptime(snapshot_month, '%Y-%m') IS NOT NULL
)
"""

RENTAL_AVAILABILITY_SQL = """
SELECT 1 WHERE EXISTS (
    SELECT station_no, rental_count, return_count FROM read_parquet(?)
    WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
) OR ?
"""


@dataclass(frozen=True)
class MonthInputs:
    start: date
    end: date
    files: dict[str, tuple[Path, ...]]
    custom: dict[str, CustomFeature] = field(default_factory=dict)
    custom_errors: dict[str, str] = field(default_factory=dict)

    @property
    def missing_required(self) -> tuple[str, ...]:
        return tuple(key for key in REQUIRED_LABELS if key not in self.files)

    def dataset_source_paths(self, features: tuple[str, ...]) -> tuple[Path, ...]:
        return tuple(
            dict.fromkeys(
                path
                for key in (*REQUIRED_LABELS, "target_evidence", *features)
                for path in self.files.get(key, ())
            )
        )


def matching_rows(
    db: duckdb.DuckDBPyConnection,
    files: tuple[Path, ...],
    query: str,
    *params: object,
) -> bool:
    if not files:
        return False
    try:
        return (
            db.execute(query, [[str(path) for path in files], *params]).fetchone()
            is not None
        )
    except duckdb.Error:
        return False


def read_sdot_manifest(path: Path, start: date) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["month"] == start.isoformat()[:7]
            and record["history_end_exclusive"] == start.isoformat()
            and date.fromisoformat(record["location_publication_date"]) < start
        ):
            return record
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def find_month_inputs(
    root: Path, month: str, *, custom_keys: tuple[str, ...] | None = None
) -> MonthInputs:
    if not MONTH_PATTERN.fullmatch(month):
        raise ValueError("월은 YYYY-MM 형식이어야 합니다.")
    start = date.fromisoformat(f"{month}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    previous_day = start - timedelta(days=1)
    history_start = start - timedelta(days=TRANSIT_HISTORY_DAYS)
    files = {}
    custom = load_custom_features(root, custom_keys)
    custom_errors = {}

    def existing(*paths: str) -> tuple[Path, ...]:
        return tuple(root / path for path in paths if (root / path).is_file())

    stations = existing(STATION_SNAPSHOTS)
    rentals = existing(f"{RENTAL_COUNTS}/{month}.parquet")
    evidence = existing(*TARGET_EVIDENCE_FILES)
    use_evidence = len(evidence) == len(TARGET_EVIDENCE_FILES)
    holidays = existing(HOLIDAY_FILES.format(year=start.year))
    transit = existing(
        *(
            f"{NEARBY_TRANSIT}/{year}.parquet"
            for year in sorted({history_start.year, previous_day.year})
            if not pending_publication((root / NEARBY_TRANSIT).parent, year).exists()
        )
    )
    event_dir = f"{STATION_EVENTS}/{start.year}"
    schedule = existing(f"{event_dir}/event_schedule.parquet")
    venues = existing(f"{event_dir}/station_event_venues.parquet")
    sdot = existing(SDOT_FEATURE_FILE.format(month=month))
    with duckdb.connect(config={"threads": 2}) as db:
        if matching_rows(
            db,
            stations,
            STATION_SNAPSHOTS_SQL
            + """
            SELECT station_no FROM stations JOIN snapshot_dates USING (snapshot_month)
            WHERE available_on < ? AND nullif(station_no, '') IS NOT NULL
            LIMIT 1
        """,
            end,
        ):
            files["stations"] = stations
        if use_evidence:
            files["target_evidence"] = evidence
        if matching_rows(
            db,
            rentals,
            RENTAL_AVAILABILITY_SQL,
            start,
            end,
            use_evidence,
        ):
            # 근거가 있으면 희소 집계 파일의 다음 달 첫 50분에 거래 행이 없어도 읽습니다.
            following = existing(f"{RENTAL_COUNTS}/{end.isoformat()[:7]}.parquet")
            if matching_rows(
                db,
                following,
                RENTAL_AVAILABILITY_SQL,
                end,
                datetime.combine(end, time.min) + timedelta(minutes=50),
                use_evidence,
            ):
                rentals = (*rentals, *following)
            files["rentals"] = rentals
        if holidays:
            try:
                if holiday_items(holidays[0]):
                    files["holidays"] = holidays
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        for key, pattern, columns in (
            (
                "weather",
                WEATHER_FILES,
                "temperature_c, precipitation_1h_mm, relative_humidity_pct, wind_speed_ms",
            ),
            ("precipitation", PRECIPITATION_FILES, "precipitation_type"),
        ):
            candidates = existing(
                *(
                    pattern.format(year=year)
                    for year in sorted({previous_day.year, start.year})
                )
            )
            usable = tuple(
                path
                for path in candidates
                if matching_rows(
                    db,
                    (path,),
                    f"""
                SELECT nx, ny, {columns} FROM read_csv(?, header=true, all_varchar=true)
                WHERE try_cast(left(observed_at_kst,19) AS TIMESTAMP) >= ?::DATE - INTERVAL '1 hour'
                  AND try_cast(left(observed_at_kst,19) AS TIMESTAMP) < ?::DATE - INTERVAL '1 hour'
                LIMIT 1
            """,
                    start,
                    end,
                )
            )
            if usable:
                files[key] = usable
        for mode in ("bus", "subway"):
            usable = tuple(
                path
                for path in transit
                if matching_rows(
                    db,
                    (path,),
                    """
                SELECT station_no FROM read_parquet(?)
                WHERE transit_type = ? AND hour_start_kst >= ? AND hour_start_kst < ?
                  AND (boardings IS NOT NULL OR alightings IS NOT NULL) LIMIT 1
            """,
                    mode,
                    history_start,
                    start,
                )
            )
            if usable:
                files[mode] = usable
        if matching_rows(
            db,
            schedule,
            """
            SELECT event_id FROM read_parquet(?)
            WHERE event_date >= ? AND event_date < ? AND venue_id IS NOT NULL LIMIT 1
        """,
            start,
            end,
        ) and matching_rows(
            db,
            venues,
            """
            SELECT station_no, venue_id FROM read_parquet(?) WHERE snapshot_date < ? LIMIT 1
        """,
            end,
        ):
            files["events"] = (*schedule, *venues)
        if sdot and not (sdot[0].parent / SDOT_PENDING).exists():
            metadata = sdot[0].parent / "manifest.json"
            if read_sdot_manifest(metadata, start) is not None and matching_rows(
                db,
                sdot,
                """
                SELECT station_no, snapshot_month, available_on, weekday, slot_10min,
                       sdot_avg_visitors, sdot_observation_count
                FROM read_parquet(?) WHERE available_on < ?
                  AND sdot_avg_visitors IS NOT NULL AND sdot_observation_count > 0 LIMIT 1
                """,
                end,
            ):
                files["population_sdot"] = (*sdot, metadata)
        for key, recipe in custom.items():
            try:
                paths = recipe.source_paths(root)
                if has_values(db, recipe, paths, (start, end)):
                    files[key] = (*paths, recipe.definition(root))
                else:
                    custom_errors[key] = "이 월에 적용할 시각·키·수치 값이 없습니다."
            except (OSError, ValueError, duckdb.Error) as exc:
                custom_errors[key] = str(exc)
    return MonthInputs(start, end, files, custom, custom_errors)
