"""서울 대여소별로 예측 시각 직전 10·30·60분의 실제 대여·반납량을 계산합니다."""

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.registry import (
    RECENT_USAGE,
    RENTAL_COUNTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.features.rental_windows import (
    OBSERVATIONS_SQL,
    load_counts,
    load_evidence,
)
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.scratch import scratch_root
from ai_backend.storage.inputs import input_path

# 08:20 행은 08:20~08:30의 실적이므로 08:30부터 입력에 쓸 수 있습니다.
# load_counts가 10분 정렬과 키 중복을 검사합니다. 따라서 3칸·6칸의 첫 시각을
# 확인하면 중간에 빠진 칸을 건너뛰고 더 오래된 거래를 더하는 일을 막을 수 있습니다.
RECENT_SQL = """
, windows AS (
    SELECT station_no, bucket_start_kst + INTERVAL '10 minutes' AS prediction_at_kst,
           rental_count AS rental_last_10m, return_count AS return_last_10m,
           CASE WHEN lag(bucket_start_kst, 2) OVER station = bucket_start_kst - INTERVAL '20 minutes'
                THEN sum(rental_count) OVER half_hour END::BIGINT AS rental_last_30m,
           CASE WHEN lag(bucket_start_kst, 2) OVER station = bucket_start_kst - INTERVAL '20 minutes'
                THEN sum(return_count) OVER half_hour END::BIGINT AS return_last_30m,
           CASE WHEN lag(bucket_start_kst, 5) OVER station = bucket_start_kst - INTERVAL '50 minutes'
                THEN sum(rental_count) OVER full_hour END::BIGINT AS rental_last_60m,
           CASE WHEN lag(bucket_start_kst, 5) OVER station = bucket_start_kst - INTERVAL '50 minutes'
                THEN sum(return_count) OVER full_hour END::BIGINT AS return_last_60m
    FROM observations
    WHERE rental_count IS NOT NULL AND return_count IS NOT NULL
    WINDOW station AS (PARTITION BY station_no ORDER BY bucket_start_kst),
           half_hour AS (station ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
           full_hour AS (station ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)
)
SELECT * FROM windows WHERE prediction_at_kst >= ? AND prediction_at_kst < ?
ORDER BY station_no, prediction_at_kst
"""


def recent_metadata(
    path: Path, start: date, confirmed: bool, *, allow_empty: bool = False
) -> dict | None:
    """적용 월과 정답의 관측 기준이 같은 정제본만 연결합니다."""
    try:
        meta = pq.read_metadata(path)
        info = json.loads((meta.metadata or {})[b"recent_usage"])
        if (
            (meta.num_rows or allow_empty)
            and info["month"] == start.strftime("%Y-%m")
            and info["basis"] == ("confirmed" if confirmed else "recorded")
        ):
            return info
    except (KeyError, ValueError, TypeError, OSError):
        pass
    return None


def build_recent_usage(root: Path, month: str, *, overwrite: bool = False) -> Path:
    start = datetime.combine(date.fromisoformat(f"{month}-01"), time.min)
    end = (start + timedelta(days=32)).replace(day=1)
    first = start - timedelta(hours=1)
    folder = input_path(root, RENTAL_COUNTS)
    previous = folder / f"{first:%Y-%m}.parquet"
    current = folder / f"{month}.parquet"
    if not current.is_file():
        raise FileNotFoundError(current)
    # 전월이 없을 때도 당월에서 관측이 충분한 시각부터 값을 만듭니다.
    paths = [previous, current] if previous.is_file() else [current]
    evidence = tuple(input_path(root, key) for key in TARGET_EVIDENCE_FILES)
    if not all(path.is_file() for path in evidence):
        evidence = ()
    inputs = (*paths, *evidence)
    versions = file_versions(inputs)
    info = {
        "month": month,
        "basis": "confirmed" if evidence else "recorded",
        "previous_month_available": previous in paths,
        "sources": {p.relative_to(root).as_posix(): checksum(p) for p in inputs},
    }
    output = input_path(root, RECENT_USAGE.format(month=month))
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        staged = Path(tmp) / output.name
        with duckdb.connect(
            config={
                "memory_limit": duckdb_memory_limit(),
                "threads": 2,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db:
            load_counts(db, paths, first, end)
            # 정답과 같은 근거로 확인된 빈 칸만 0건으로 처리합니다.
            if evidence:
                load_evidence(db, *evidence)
                source = OBSERVATIONS_SQL
                params = [first, end]
            else:
                source = "WITH observations AS (SELECT * FROM source_counts)"
                params = []
            db.execute(
                "COPY (" + source + RECENT_SQL + ") TO ? "
                "(FORMAT PARQUET, COMPRESSION ZSTD, KV_METADATA {recent_usage: ?})",
                [*params, start, end, str(staged), json.dumps(info)],
            )
        if not recent_metadata(staged, start.date(), bool(evidence)):
            raise ValueError(f"{month}의 직전 이용량을 계산할 수 있는 관측이 없습니다.")
        if file_versions(inputs) != versions:
            raise ValueError("정제 중 입력이 바뀌었습니다. 다시 실행하세요.")
        publish([staged], output.parent, overwrite, lock_name=".recent_usage.lock")
        print(f"{month} · {pq.read_metadata(staged).num_rows:,}행", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--from-month", required=True, type=parse_month)
    parser.add_argument("--to-month", type=parse_month)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    month = args.from_month
    stop = args.to_month or month
    if stop < month:
        parser.error("종료 월이 시작 월보다 빠릅니다.")
    try:
        while month <= stop:
            build_recent_usage(args.drive_root, month, overwrite=args.overwrite)
            month = (date.fromisoformat(f"{month}-01") + timedelta(days=32)).strftime(
                "%Y-%m"
            )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
