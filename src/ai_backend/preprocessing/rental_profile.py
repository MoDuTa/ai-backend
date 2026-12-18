"""서울의 과거 10분 실적을 적용 월별 대여소·요일·시간대 평균으로 정제합니다."""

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
    RENTAL_COUNTS,
    RENTAL_PROFILE,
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

HISTORY_DAYS = 56

# 07:10은 07:10 이상 07:20 미만의 실적입니다. 출근과 퇴근은 따로 계산합니다.
# 각 시간대의 합계를 전체 표본 수로 나눠 관측 일수가 적은 칸의 과대 반영을 막습니다.
PROFILE_SQL = """
, slots AS (
    SELECT station_no, isodow(bucket_start_kst)::UTINYINT AS weekday,
           (hour(bucket_start_kst)*6 + minute(bucket_start_kst)//10)::UTINYINT AS slot_10min,
           sum(rental_count) AS rentals, sum(return_count) AS returns,
           count(*)::UTINYINT AS sample_count
    FROM observations
    WHERE rental_count IS NOT NULL AND return_count IS NOT NULL
    GROUP BY 1, 2, 3
), bands AS (
    SELECT *, CASE WHEN weekday <= 5 AND slot_10min BETWEEN 42 AND 53 THEN 1
                   WHEN weekday <= 5 AND slot_10min BETWEEN 102 AND 113 THEN 2
                   ELSE 0 END AS band
    FROM slots
)
SELECT station_no, weekday, slot_10min, sample_count,
       (rentals/sample_count)::FLOAT AS avg_rental_10min,
       (returns/sample_count)::FLOAT AS avg_return_10min,
       CASE WHEN band = 0 THEN 0 ELSE
           sum(returns-rentals) OVER peak / sum(sample_count) OVER peak
       END::FLOAT AS commute_net_inflow
FROM bands WINDOW peak AS (PARTITION BY station_no, weekday, band)
ORDER BY station_no, weekday, slot_10min
"""


def profile_metadata(path: Path, start: date) -> dict | None:
    """잘못된 월의 파일이 섞이거나 미래 실적이 들어간 표를 선택하지 않습니다."""
    try:
        meta = pq.read_metadata(path)
        info = json.loads((meta.metadata or {})[b"rental_profile"])
        if (
            meta.num_rows
            and info["end_exclusive"] == start.isoformat()
            and start - timedelta(days=HISTORY_DAYS)
            <= date.fromisoformat(info["start"])
            < start
            and info["basis"] in ("recorded", "confirmed")
        ):
            return info
    except (KeyError, ValueError, TypeError, OSError):
        pass
    return None


def history_files(root: Path, end: date, days: int) -> list[Path]:
    """최초 보유 월부터 전월까지 연속된 10분 실적만 반환한다."""
    # 적용 월의 첫날 00:00 이후 자료는 입력 목록에서도 제외합니다.
    start = end - timedelta(days=days)
    directory = input_path(root, RENTAL_COUNTS)
    paths = []
    for key in sorted(
        {(start + timedelta(days=i)).strftime("%Y-%m") for i in range(days)}
    ):
        path = directory / f"{key}.parquet"
        if path.is_file():
            paths.append(path)
        elif paths:
            raise FileNotFoundError(f"과거 집계 누락: {path}")
    if not paths:
        raise FileNotFoundError(f"{end:%Y-%m} 이전 {days}일에 사용할 10분 집계가 없습니다.")
    return paths


def profile_inputs(root: Path, month: str):
    end = date.fromisoformat(f"{month}-01")
    start = end - timedelta(days=HISTORY_DAYS)
    paths = history_files(root, end, HISTORY_DAYS)
    # 최초 수집 월부터만 계산합니다. 예를 들어 2022-02에는 1월만 사용합니다.
    start = max(start, date.fromisoformat(f"{paths[0].stem}-01"))
    evidence = tuple(input_path(root, key) for key in TARGET_EVIDENCE_FILES)
    if not all(p.is_file() for p in evidence):
        evidence = ()
    return start, end, paths, evidence


def build_profile(root: Path, month: str, *, overwrite: bool = False) -> Path:
    start, end, paths, evidence = profile_inputs(root, month)
    inputs = (*paths, *evidence)
    versions = file_versions(inputs)
    info = {
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "basis": "confirmed" if evidence else "recorded",
        "sources": {p.relative_to(root).as_posix(): checksum(p) for p in inputs},
    }
    output = input_path(root, RENTAL_PROFILE.format(month=month))
    first, last = (datetime.combine(day, time.min) for day in (start, end))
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
            load_counts(db, paths, first, last)
            # 정답 생성과 마찬가지로 운영·수집이 모두 확인된 빈 구간만 0건입니다.
            if evidence:
                load_evidence(db, *evidence)
                source = OBSERVATIONS_SQL
                params = [first, last]
            else:
                source = "WITH observations AS (SELECT * FROM source_counts)"
                params = []
            db.execute(
                "COPY (" + source + PROFILE_SQL + ") TO ? "
                "(FORMAT PARQUET, COMPRESSION ZSTD, KV_METADATA {rental_profile: ?})",
                [*params, str(staged), json.dumps(info)],
            )
        if not profile_metadata(staged, end) or file_versions(inputs) != versions:
            raise ValueError(f"{month}의 관측값이 없거나 입력이 변경됐습니다.")
        publish([staged], output.parent, overwrite, lock_name=".rental_profile.lock")
        print(
            f"{month} · {start} ~ {end} 미만 · {pq.read_metadata(staged).num_rows:,}행",
            flush=True,
        )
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
            build_profile(args.drive_root, month, overwrite=args.overwrite)
            day = date.fromisoformat(f"{month}-01") + timedelta(days=32)
            month = day.strftime("%Y-%m")
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
