"""Build observed 30-minute rental and return targets from 10-minute aggregates."""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.rental_windows import (
    TARGET_WINDOWS_SQL,
    load_counts,
    load_evidence,
)

RECORDED_TARGET_BASIS = "three consecutive recorded buckets; absent buckets are unknown"
CONFIRMED_TARGET_BASIS = "three consecutive operation- and collection-confirmed buckets"


def write_targets(
    db: duckdb.DuckDBPyConnection,
    input_files: tuple[Path, ...],
    start: date,
    end: date,
    output: Path,
    *,
    evidence: tuple[Path, ...] = (),
) -> None:
    """연속 세 구간의 정답을 합산하고, 근거가 있는 빈 구간만 0건으로 채웁니다."""
    first_slot = datetime.combine(start, time.min)
    slot_end = datetime.combine(end, time.min) + timedelta(minutes=50)
    load_counts(db, list(input_files), first_slot, slot_end)
    if evidence:
        operations, coverage = evidence
        load_evidence(db, operations, coverage)
        db.sql(
            TARGET_WINDOWS_SQL
            + """
            SELECT station_no, bucket_start_kst AS prediction_at_kst,
                   target_rental_0_30, target_return_0_30, target_rental_30_60, target_return_30_60
            FROM targets WHERE bucket_start_kst < ?
               AND coalesce(target_rental_0_30, target_rental_30_60) IS NOT NULL
            ORDER BY station_no, bucket_start_kst
            """,
            params=[first_slot, slot_end, end],
        ).write_parquet(str(output), compression="zstd")
        return

    db.sql(
        """
        WITH windows AS (
            SELECT station_no, bucket_start_kst,
                   count(rental_count) OVER bins AS rental_bins,
                   count(return_count) OVER bins AS return_bins,
                   sum(rental_count) OVER bins AS rentals, sum(return_count) OVER bins AS returns
            FROM source_counts WINDOW bins AS (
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
        params=[start, end],
    ).write_parquet(str(output), compression="zstd")
