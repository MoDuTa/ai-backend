"""Prepare optional context at the granularity used by the monthly feature join."""

from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.features.dataset_catalog import holiday_items
from ai_backend.features.monthly_inputs import TRANSIT_HISTORY_DAYS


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


def calendar_columns(selected):
    columns = []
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
    return columns


def write_station_batches(
    db, output, numbers, query, query_params, neighbors, order, *, extra_ranges=0
):
    """대여소 범위를 이웃 집계와 본문에 동시에 적용해 정렬 메모리를 제한한다."""
    bound_pairs = 1 + len(neighbors) + extra_ranges
    batch_size = 100 if bound_pairs > 1 else 400
    writer = None
    try:
        for index in range(0, len(numbers), batch_size):
            group = numbers[index:index + batch_size]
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


def load_transit(
    db: duckdb.DuckDBPyConnection, files: dict[str, tuple[Path, ...]], start: date
) -> None:
    # 월의 첫 날까지 이미 관측된 시간만 이용해 같은 요일·시간의 평균을 계산합니다.
    paths = sorted({str(path) for mode in files for path in files[mode]})
    db.execute(
        """
        CREATE TEMP TABLE transit_context AS
        SELECT ltrim(trim(station_no::VARCHAR), '0') AS station_no, transit_type,
               isodow(hour_start_kst) AS weekday, hour(hour_start_kst) AS service_hour,
               avg(boardings)::FLOAT AS boardings, avg(alightings)::FLOAT AS alightings
        FROM read_parquet(?)
        WHERE transit_type IN (SELECT unnest(?::VARCHAR[]))
          AND hour_start_kst >= ? AND hour_start_kst < ?
        GROUP BY ALL
        """,
        [paths, list(files), start - timedelta(days=TRANSIT_HISTORY_DAYS), start],
    )


def load_events(
    db: duckdb.DuckDBPyConnection, files: tuple[Path, ...], start: date, end: date
) -> None:
    # 일정 보관본에는 공개 이력이 없어, 확정된 행사일 기준의 회고 피처로 표시합니다.
    schedule, venues = files
    db.execute(
        """
        CREATE TEMP TABLE event_mappings AS
        SELECT DISTINCT snapshot_date::DATE AS map_day,
               ltrim(trim(station_no::VARCHAR), '0') AS station_no, venue_id
        FROM read_parquet(?) WHERE snapshot_date < ?
        """,
        [str(venues), end],
    )
    db.execute(
        """
        CREATE TEMP TABLE event_context AS
        WITH snapshots AS (
            SELECT DISTINCT map_day FROM event_mappings
        ), event_days AS (
            SELECT DISTINCT event_id, venue_id, event_date::DATE AS day
            FROM read_parquet(?) WHERE event_date >= ? AND event_date < ?
              AND venue_id IS NOT NULL
        ), dated AS (
            SELECT e.*, s.map_day FROM event_days e ASOF JOIN snapshots s ON e.day >= s.map_day
        )
        SELECT m.station_no, d.day, count(DISTINCT d.event_id)::INTEGER AS event_count
        FROM dated d JOIN event_mappings m USING (map_day, venue_id)
        GROUP BY m.station_no, d.day
        """,
        [str(schedule), start, end],
    )
