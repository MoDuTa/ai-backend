"""Build observed interval rental and return targets from 10-minute aggregates."""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.profile_versions import LEGACY_ESTIMATED_TARGET_BASIS
from ai_backend.features.rental_windows import (
    load_counts,
    load_evidence,
    target_windows_sql,
)
from ai_backend.features.station_batches import BatchCallback, write_station_batches
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

RECORDED_TARGET_BASIS = "three consecutive recorded buckets; absent buckets are unknown"
CONFIRMED_TARGET_BASIS = "three consecutive operation- and collection-confirmed buckets"
ESTIMATED_TARGET_BASIS = (
    LEGACY_ESTIMATED_TARGET_BASIS + " with split guard v2 (28 days)"
)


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
    db.execute("ALTER TABLE source_counts ADD COLUMN estimated BOOLEAN DEFAULT false")
    db.execute(
        """INSERT INTO source_counts
           SELECT station_no, bucket_start_kst, 0, 0, usage_status='estimated_zero'
           FROM zero_buckets"""
    )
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
    batch_progress: BatchCallback | None = None,
    evidence: tuple[Path, ...] = (),
    status_files: tuple[Path, ...] = (),
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> None:
    """구간별 10분 실적을 합산하고, 근거가 있는 빈 구간만 0건으로 채웁니다."""
    first_slot = datetime.combine(start, time.min)
    slot_end = datetime.combine(end, time.min) + timedelta(
        minutes=horizon.next_month_minutes
    )
    load_counts(db, list(input_files), first_slot, slot_end)
    if status_files:
        append_zero_buckets(db, status_files, first_slot, slot_end)
    elif evidence:
        operations, coverage = evidence
        load_evidence(db, operations, coverage)
        columns = ", ".join(horizon.target_columns)
        # 거래가 없어도 운영과 수집이 확인된 대여소의 0건 정답은 유지한다.
        stations = db.execute(
            "SELECT station_no FROM evidence WHERE station_no IS NOT NULL "
            "UNION SELECT station_no FROM source_counts ORDER BY 1"
        ).fetchall()
        query = (
            target_windows_sql(horizon, batched=True)
            + f"""
            SELECT station_no, bucket_start_kst AS prediction_at_kst, {columns}
            FROM targets WHERE bucket_start_kst < ?
               AND coalesce({columns}) IS NOT NULL
            ORDER BY station_no, bucket_start_kst
        """
        )
        write_station_batches(
            db,
            output,
            [row[0] for row in stations],
            query,
            lambda lo, hi: [first_slot, slot_end, lo, hi, end],
            batch_progress=batch_progress,
        )
        return

    # 다음 달에 반납된 기록도 같은 대여소 배치에 남아 있어야 한다.
    stations = db.execute(
        "SELECT DISTINCT station_no FROM source_counts ORDER BY 1"
    ).fetchall()
    write_station_batches(
        db,
        output,
        [row[0] for row in stations],
        _recorded_sql(horizon, bool(status_files), batched=True),
        lambda lo, hi: [lo, hi, start, end],
        batch_progress=batch_progress,
    )


def write_recorded_targets(
    db: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    output: Path,
    *,
    include_estimated: bool = False,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> None:
    """Q04와 대전은 기존 단일 파일 생성 방식과 정답 계산식을 사용한다."""
    db.sql(
        _recorded_sql(horizon, include_estimated), params=[start, end]
    ).write_parquet(str(output), compression="zstd")


def _recorded_sql(
    horizon: PredictionHorizon, include_estimated: bool, *, batched: bool = False
) -> str:
    """관측한 10분 칸이 하나도 빠지지 않은 구간만 기준 시각에 맞춰 합산한다."""
    # 실적이 없는 시각에는 행이 없으므로 ROWS 대신 실제 시간 범위로 누락을 검사한다.
    # 0~30과 30~60은 같은 30분 창을 사용하고 60~120은 60분 창을 사용한다.
    widths = sorted({hi - lo for lo, hi in horizon.intervals})
    windows = ", ".join(
        f"bins_{width} AS (PARTITION BY station_no ORDER BY bucket_start_kst "
        f"RANGE BETWEEN CURRENT ROW AND INTERVAL '{width - 10} minutes' FOLLOWING)"
        for width in widths
    )
    sums = ", ".join(
        f"CASE WHEN count(rental_count) OVER bins_{width} = {width // 10} "
        f"AND count(return_count) OVER bins_{width} = {width // 10} "
        f"THEN sum({direction}_count) OVER bins_{width} END AS {direction}_{width}"
        for width in widths
        for direction in ("rental", "return")
    )
    if include_estimated:
        # 판정 근거는 추정 칸에만 남긴다. 실측과 확인된 0건은 28일 제한을 받지 않는다.
        sums += "".join(
            f", max(bucket_start_kst) FILTER (WHERE estimated) "
            f"OVER bins_{width} AS estimated_at_{width}"
            for width in widths
        )
    offsets = ", ".join(f"({lo})" for lo, _ in horizon.intervals)
    valid = " OR ".join(
        f"(shift_min={lo} AND rental_{hi - lo} IS NOT NULL)"
        for lo, hi in horizon.intervals
    )
    columns = ", ".join(
        f"max({direction}_{hi - lo}) FILTER (WHERE shift_min={lo})::BIGINT "
        f"AS target_{direction}_{lo}_{hi}"
        for lo, hi in horizon.intervals
        for direction in ("rental", "return")
    )
    if include_estimated:
        # 유효한 창만 aligned에 있으므로 결측 구간의 표식도 NULL이다.
        columns += "".join(
            f", max(estimated_at_{hi - lo}) FILTER (WHERE shift_min={lo}) "
            f"AS last_estimate_{lo}_{hi}"
            for lo, hi in horizon.intervals
        )
    station_filter = "WHERE station_no BETWEEN ? AND ?" if batched else ""
    return f"""
        WITH windows AS (
            SELECT station_no, bucket_start_kst, {sums}
            FROM source_counts {station_filter} WINDOW {windows}
        ), aligned AS (
            SELECT *, bucket_start_kst - shift_min * INTERVAL '1 minute' AS prediction_at_kst
            FROM windows CROSS JOIN (VALUES {offsets}) AS shifts(shift_min)
            WHERE {valid}
        )
        SELECT station_no, prediction_at_kst, {columns}
        FROM aligned WHERE prediction_at_kst >= ?::DATE AND prediction_at_kst < ?::DATE
        GROUP BY station_no, prediction_at_kst ORDER BY station_no, prediction_at_kst
        """
