"""Prepare optional context at the granularity used by the monthly feature join."""

from datetime import date, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.monthly_inputs import TRANSIT_HISTORY_DAYS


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
