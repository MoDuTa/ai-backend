"""운영·수집 구간을 바탕으로 10분 이용량, 과거 평균, 30·60분 정답을 만듭니다."""

import argparse
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

# 월별 학습셋 정답도 같은 운영·수집 확인 규칙을 사용합니다.
MERGED_EVIDENCE_SQL = """
WITH distinct_evidence AS (
    SELECT DISTINCT station_no, start_kst, end_kst FROM evidence
), ordered_evidence AS (
    SELECT *, max(end_kst) OVER (
        PARTITION BY station_no ORDER BY start_kst, end_kst
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS previous_end
    FROM distinct_evidence
), interval_groups AS (
    SELECT *, sum(CASE WHEN start_kst <= previous_end THEN 0 ELSE 1 END) OVER (
        PARTITION BY station_no ORDER BY start_kst, end_kst ROWS UNBOUNDED PRECEDING
    ) AS interval_group
    FROM ordered_evidence
), merged_evidence AS (
    SELECT station_no, min(start_kst) AS start_kst, max(end_kst) AS end_kst
    FROM interval_groups GROUP BY station_no, interval_group
), coverage AS (
    SELECT start_kst, end_kst FROM merged_evidence WHERE station_no IS NULL
), operations AS (
    SELECT station_no, start_kst, end_kst FROM merged_evidence WHERE station_no IS NOT NULL
)
"""

_OBSERVATIONS_TEMPLATE = (
    MERGED_EVIDENCE_SQL
    + """
, time_slots AS (
    SELECT bucket_start_kst, bucket_start_kst + INTERVAL '10 minutes' AS bucket_end_kst
    FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS slots(bucket_start_kst)
), covered_slots AS (
    SELECT bucket_start_kst, bucket_end_kst,
           coalesce(bucket_end_kst <= c.end_kst, false)
               AND strftime(bucket_start_kst, '%Y-%m') IN (SELECT month FROM source_months)
               AS coverage_confirmed
    FROM time_slots s ASOF LEFT JOIN coverage c ON s.bucket_start_kst >= c.start_kst
), stations AS (
    SELECT station_no FROM operations UNION SELECT station_no FROM source_counts
), station_slots AS (
    SELECT * FROM stations CROSS JOIN covered_slots {station_filter}
), status AS (
    SELECT s.station_no, s.bucket_start_kst, s.coverage_confirmed,
           coalesce(s.bucket_end_kst <= o.end_kst, false) AS operation_confirmed
    FROM station_slots s ASOF LEFT JOIN operations o
        ON s.station_no = o.station_no AND s.bucket_start_kst >= o.start_kst
), observations AS (
    SELECT s.*,
           CASE WHEN operation_confirmed AND coverage_confirmed
                THEN coalesce(c.rental_count, 0) END AS rental_count,
           CASE WHEN operation_confirmed AND coverage_confirmed
                THEN coalesce(c.return_count, 0) END AS return_count
    FROM status s LEFT JOIN source_counts c USING (station_no, bucket_start_kst)
)
"""
)


OBSERVATIONS_SQL = _OBSERVATIONS_TEMPLATE.format(station_filter="")


def target_windows_sql(horizon: PredictionHorizon, *, batched: bool = False) -> str:
    """운영·수집 근거로 만든 연속 10분 표에서 해당 구간의 모든 칸이 확인된 구간만 합산한다."""
    windows = []
    columns = []
    for start, end in horizon.intervals:
        name = f"bins_{start}_{end}"
        windows.append(
            f"{name} AS (station_time ROWS BETWEEN {start // 10} FOLLOWING "
            f"AND {end // 10 - 1} FOLLOWING)"
        )
        for direction in ("rental", "return"):
            columns.append(
                f"CASE WHEN count({direction}_count) OVER {name} = {(end - start) // 10} "
                f"THEN sum({direction}_count) OVER {name} END::BIGINT "
                f"AS target_{direction}_{start}_{end}"
            )
    return (
        _OBSERVATIONS_TEMPLATE.format(
            station_filter="WHERE station_no BETWEEN ? AND ?" if batched else ""
        )
        + f"""
    , targets AS (
        SELECT *, {", ".join(columns)}
        FROM observations
        WINDOW station_time AS (PARTITION BY station_no ORDER BY bucket_start_kst),
               {", ".join(windows)}
    )
    """
    )


TARGET_WINDOWS_SQL = target_windows_sql(DEFAULT_HORIZON)


WINDOWS_SQL = (
    TARGET_WINDOWS_SQL
    + """
, with_history AS (
    SELECT *, target_rental_0_30 + target_rental_30_60 AS target_rental_0_60,
           target_return_0_30 + target_return_30_60 AS target_return_0_60,
           avg(rental_count) OVER history AS avg_rental_10min,
           avg(return_count) OVER history AS avg_return_10min,
           avg(target_rental_0_30) OVER history AS avg_rental_0_30,
           avg(target_return_0_30) OVER history AS avg_return_0_30,
           avg(target_rental_30_60) OVER history AS avg_rental_30_60,
           avg(target_return_30_60) OVER history AS avg_return_30_60
    FROM targets
    WINDOW history AS (
        PARTITION BY station_no, isodow(bucket_start_kst),
                     hour(bucket_start_kst), minute(bucket_start_kst)
        ORDER BY bucket_start_kst ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
)
SELECT * FROM with_history WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
ORDER BY bucket_start_kst, station_no
"""
)


def load_evidence(
    db: duckdb.DuckDBPyConnection, operations: Path, coverage: Path
) -> None:
    """대여소별 운영 구간과 전체 수집 구간을 읽습니다. 수집 구간의 대여소 키는 NULL입니다."""
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE evidence AS
        SELECT coalesce(ltrim(trim(station_no::VARCHAR), '0'), '') AS station_no,
               try_cast(start_kst AS TIMESTAMP) AS start_kst,
               try_cast(end_kst AS TIMESTAMP) AS end_kst
        FROM read_parquet(?)
        UNION ALL
        SELECT NULL, try_cast(start_kst AS TIMESTAMP), try_cast(end_kst AS TIMESTAMP)
        FROM read_parquet(?)
        """,
        [str(operations), str(coverage)],
    )
    invalid = db.execute(
        """
        SELECT count(*) FROM evidence
        WHERE (station_no IS NOT NULL AND NOT regexp_full_match(station_no, '[1-9][0-9]*'))
           OR start_kst IS NULL OR end_kst IS NULL OR start_kst >= end_kst
           OR NOT isfinite(start_kst) OR NOT isfinite(end_kst)
        """
    ).fetchall()[0][0]
    if invalid:
        raise ValueError(
            f"운영·수집 구간에 잘못된 대여소 번호 또는 시각이 {invalid:,}행 있습니다."
        )


def load_counts(
    db: duckdb.DuckDBPyConnection, paths: list[Path], start: datetime, end: datetime
) -> None:
    db.execute(
        "CREATE TEMP TABLE source_months AS SELECT unnest(?::VARCHAR[]) AS month",
        [[path.stem for path in paths]],
    )
    if not paths:
        db.execute(
            """CREATE TEMP TABLE source_counts (station_no VARCHAR, bucket_start_kst TIMESTAMP,
                                               rental_count BIGINT, return_count BIGINT)"""
        )
        return
    db.execute(
        """
        CREATE TEMP TABLE source_counts AS
        SELECT ltrim(trim(station_no::VARCHAR), '0') AS station_no,
               bucket_start_kst::TIMESTAMP AS bucket_start_kst,
               rental_count::BIGINT AS rental_count, return_count::BIGINT AS return_count
        FROM read_parquet(?) WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
        """,
        [[str(path) for path in paths], start, end],
    )
    bad_key = db.execute(
        """
        SELECT station_no, bucket_start_kst FROM source_counts
        GROUP BY station_no, bucket_start_kst
        HAVING count(*) > 1 OR station_no IS NULL OR NOT regexp_full_match(station_no, '[1-9][0-9]*')
            OR bucket_start_kst <> time_bucket(INTERVAL '10 minutes', bucket_start_kst)
            OR count(rental_count) <> count(*) OR count(return_count) <> count(*)
            OR min(rental_count) < 0 OR min(return_count) < 0
        LIMIT 1
        """
    ).fetchone()
    if bad_key:
        raise ValueError(f"10분 집계의 키 또는 건수를 확인하세요: {bad_key}")


def build_month(
    raw_dir: Path,
    operations: Path,
    coverage: Path,
    output_dir: Path,
    month: str,
    history_from: str,
    overwrite: bool,
) -> None:
    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    missing_inputs = [
        f"{option} {path}"
        for option, path in (("--operations", operations), ("--coverage", coverage))
        if not path.is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(
            "운영·수집 확인 Parquet 파일을 찾을 수 없습니다. "
            f"실제 근거 파일 경로를 지정하세요. ({', '.join(missing_inputs)})"
        )
    if raw_dir.resolve() == output_dir.resolve():
        raise ValueError("10분 원본 집계와 결과에 다른 폴더를 지정하세요.")
    destination = output_dir / f"{month}.parquet"
    if destination.resolve() in {operations.resolve(), coverage.resolve()}:
        raise ValueError("운영·수집 구간 파일에 결과를 덮어쓸 수 없습니다.")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"이미 있는 결과입니다: {destination}")

    first_day = date.fromisoformat(f"{month}-01")
    following_day = (first_day + timedelta(days=32)).replace(day=1)
    start = datetime.combine(first_day, time.min)
    end = datetime.combine(following_day, time.min)
    history_start = datetime.fromisoformat(f"{history_from}-01")
    # 월말 23:50 기준 60분 정답에는 다음 달 00:40까지의 10분 구간이 필요합니다.
    slot_end = end + timedelta(minutes=50)
    source_paths = sorted(
        path
        for path in raw_dir.glob("*.parquet")
        if re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", path.stem)
        and history_from <= path.stem <= following_day.isoformat()[:7]
    )

    with TemporaryDirectory(prefix="rental-windows-") as temp:
        scratch = Path(temp)
        result = scratch / destination.name
        with duckdb.connect(config={"temp_directory": str(scratch)}) as db:
            load_evidence(db, operations, coverage)
            load_counts(db, source_paths, history_start, slot_end)
            # 같은 요일·시각의 이전 행은 최소 7일 전이라 그 행의 60분 구간도 이미 끝난 상태입니다.
            db.sql(
                WINDOWS_SQL, params=[history_start, slot_end, start, end]
            ).write_parquet(str(result), compression="zstd")
            rows, observed = db.execute(
                "SELECT count(*), count(rental_count) FROM read_parquet(?)",
                [str(result)],
            ).fetchone()
        print(
            f"{month}: 10분 구간 {rows:,}행, 관측 확인 {observed:,}행, 결측 {rows - observed:,}행",
            flush=True,
        )
        publish(
            [result], output_dir, overwrite, lock_name=f".rental_windows_{month}.lock"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, help="월별 10분 대여·반납 Parquet 폴더")
    parser.add_argument(
        "--operations", type=Path, required=True, help="대여소별 운영 구간 Parquet"
    )
    parser.add_argument(
        "--coverage", type=Path, required=True, help="전체 수집 확인 구간 Parquet"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--month", type=parse_month, required=True, help="출력 월 (YYYY-MM)"
    )
    parser.add_argument(
        "--history-from", type=parse_month, help="평소 이용량 계산을 시작할 월"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    history_from = args.history_from or args.month
    if history_from > args.month:
        parser.error("--history-from은 --month와 같거나 이전이어야 합니다.")
    try:
        build_month(
            args.raw_dir,
            args.operations,
            args.coverage,
            args.output_dir,
            args.month,
            history_from,
            args.overwrite,
        )
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
