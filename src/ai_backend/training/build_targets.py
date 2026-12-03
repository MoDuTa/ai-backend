"""Build observed 30-minute rental and return targets from 10-minute aggregates."""

from datetime import date
from pathlib import Path

import duckdb


def write_targets(
    db: duckdb.DuckDBPyConnection,
    input_files: list[Path],
    start: date,
    end: date,
    output: Path,
) -> None:
    """두 구간의 정답을 각각 기록합니다. 10분 행이 세 칸 연속 있는 곳만 합산합니다."""
    db.sql(
        """
        WITH counts AS (
            SELECT station_no, bucket_start_kst, rental_count, return_count
            FROM read_parquet(?)
            WHERE bucket_start_kst >= ?::DATE AND bucket_start_kst < ?::DATE + INTERVAL '50 minutes'
        ), windows AS (
            SELECT station_no, bucket_start_kst,
                   count(rental_count) OVER bins AS rental_bins,
                   count(return_count) OVER bins AS return_bins,
                   sum(rental_count) OVER bins AS rentals, sum(return_count) OVER bins AS returns
            FROM counts WINDOW bins AS (
                PARTITION BY station_no ORDER BY bucket_start_kst
                RANGE BETWEEN CURRENT ROW AND INTERVAL '20 minutes' FOLLOWING
            )
        ), complete AS (
            SELECT station_no, bucket_start_kst AS t, rentals, returns
            FROM windows WHERE rental_bins=3 AND return_bins=3
        ), aligned AS (
            SELECT station_no, t AS prediction_at_kst, 0 AS half, rentals, returns FROM complete
            UNION ALL
            SELECT station_no, t - INTERVAL '30 minutes', 1, rentals, returns FROM complete
        )
        SELECT station_no, prediction_at_kst,
               max(rentals) FILTER (WHERE half=0)::BIGINT AS target_rental_0_30,
               max(returns) FILTER (WHERE half=0)::BIGINT AS target_return_0_30,
               max(rentals) FILTER (WHERE half=1)::BIGINT AS target_rental_30_60,
               max(returns) FILTER (WHERE half=1)::BIGINT AS target_return_30_60
        FROM aligned WHERE prediction_at_kst >= ?::DATE AND prediction_at_kst < ?::DATE
        GROUP BY station_no, prediction_at_kst ORDER BY station_no, prediction_at_kst
        """,
        params=[[str(path) for path in input_files], start, end, start, end],
    ).write_parquet(str(output), compression="zstd")
