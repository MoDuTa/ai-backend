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
ESTIMATED_TARGET_BASIS = "three consecutive recorded or confirmed/estimated zero buckets (seoul_rental_status_v1)"


def append_zero_buckets(
    db: duckdb.DuckDBPyConnection,
    status_files: tuple[Path, ...],
    first_slot: datetime,
    slot_end: datetime,
) -> None:
    """빈 칸의 0만 추가합니다. 실제 거래는 원본 집계에서 읽고 미확인은 비워 둡니다."""
    db.execute(
        """
        CREATE TEMP TABLE zero_buckets AS
        SELECT station_no, bucket_start_kst, usage_status,
               experiment_rental_count AS rentals, experiment_return_count AS returns,
               inventory_pair AND city_hour_ok AND station_bracketed AND net_matches AS supported
        FROM read_parquet(?)
        WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
          AND usage_status IN ('confirmed_zero', 'estimated_zero')
        """,
        [[str(path) for path in status_files], first_slot, slot_end],
    )
    if db.execute(
        """
        SELECT 1 FROM zero_buckets
        WHERE rentals IS DISTINCT FROM 0 OR returns IS DISTINCT FROM 0
           OR (usage_status='estimated_zero' AND supported IS NOT TRUE)
           OR station_no IS NULL OR NOT regexp_full_match(station_no, '[1-9][0-9]*')
           OR bucket_start_kst != time_bucket(INTERVAL '10 minutes', bucket_start_kst)
        LIMIT 1
        """
    ).fetchone():
        raise ValueError("0건 판정표의 키·건수 또는 추정 근거가 올바르지 않습니다.")
    db.execute("INSERT INTO source_counts SELECT station_no, bucket_start_kst, 0, 0 FROM zero_buckets")
    if db.execute(
        """
        SELECT 1 FROM source_counts
        GROUP BY station_no, bucket_start_kst HAVING count(*) > 1 LIMIT 1
        """
    ).fetchone():
        raise ValueError("0건 판정표의 키가 중복되거나 실제 10분 집계와 충돌합니다.")
    db.execute("DROP TABLE zero_buckets")


def write_targets(
    db: duckdb.DuckDBPyConnection,
    input_files: tuple[Path, ...],
    start: date,
    end: date,
    output: Path,
    *,
    evidence: tuple[Path, ...] = (),
    status_files: tuple[Path, ...] = (),
) -> None:
    """연속 세 구간의 정답을 합산하고, 근거가 있는 빈 구간만 0건으로 채웁니다."""
    first_slot = datetime.combine(start, time.min)
    slot_end = datetime.combine(end, time.min) + timedelta(minutes=50)
    load_counts(db, list(input_files), first_slot, slot_end)
    if status_files:
        append_zero_buckets(db, status_files, first_slot, slot_end)
        write_recorded_targets(db, start, end, output)
        return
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

    write_recorded_targets(db, start, end, output)


def write_recorded_targets(
    db: duckdb.DuckDBPyConnection, start: date, end: date, output: Path
) -> None:
    """검증된 source_counts에서 연속 세 칸을 두 예측 구간에 각각 연결한다."""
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
