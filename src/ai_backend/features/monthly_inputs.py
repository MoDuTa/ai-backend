"""Find source files that contain usable input for a selected prediction month."""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.dataset_catalog import (
    HOLIDAY_FILES,
    MONTH_PATTERN,
    NEARBY_TRANSIT,
    PRECIPITATION_FILES,
    RENTAL_COUNTS,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    WEATHER_FILES,
    holiday_items,
)
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication

REQUIRED_LABELS = {
    "stations": "대여소·기상 격자 기준판",
    "rentals": "10분 대여·반납 집계",
}
TRANSIT_HISTORY_DAYS = 56
WEATHER_LAG_MINUTES = 60


@dataclass(frozen=True)
class MonthInputs:
    start: date
    end: date
    files: dict[str, tuple[Path, ...]]

    @property
    def missing_required(self) -> tuple[str, ...]:
        return tuple(key for key in REQUIRED_LABELS if key not in self.files)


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


def find_month_inputs(root: Path, month: str) -> MonthInputs:
    if not MONTH_PATTERN.fullmatch(month):
        raise ValueError("월은 YYYY-MM 형식이어야 합니다.")
    start = date.fromisoformat(f"{month}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    previous_day = start - timedelta(days=1)
    history_start = start - timedelta(days=TRANSIT_HISTORY_DAYS)
    files = {}

    def existing(*paths: str) -> tuple[Path, ...]:
        return tuple(root / path for path in paths if (root / path).is_file())

    stations = existing(STATION_SNAPSHOTS)
    rentals = existing(f"{RENTAL_COUNTS}/{month}.parquet")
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
    with duckdb.connect(config={"threads": 2}) as db:
        if matching_rows(
            db,
            stations,
            """
            SELECT snapshot_month, nx, ny FROM read_csv(?, header=true, all_varchar=true)
            WHERE try_cast(portal_modified_date AS DATE) < ? AND nullif(trim(station_no),'') IS NOT NULL
            LIMIT 1
        """,
            end,
        ):
            files["stations"] = stations
        if matching_rows(
            db,
            rentals,
            """
            SELECT station_no, rental_count, return_count FROM read_parquet(?)
            WHERE bucket_start_kst >= ? AND bucket_start_kst < ? LIMIT 1
        """,
            start,
            end,
        ):
            # 말일의 정답은 다음 달 첫 50분을 읽을 수 있습니다.
            following = existing(f"{RENTAL_COUNTS}/{end.isoformat()[:7]}.parquet")
            if matching_rows(
                db,
                following,
                """SELECT station_no, rental_count, return_count FROM read_parquet(?)
                   WHERE bucket_start_kst >= ?::DATE
                     AND bucket_start_kst < ?::DATE + INTERVAL '50 minutes' LIMIT 1""",
                end,
                end,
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
    return MonthInputs(start, end, files)
