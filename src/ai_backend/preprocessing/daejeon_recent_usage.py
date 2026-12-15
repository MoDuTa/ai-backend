"""타슈 10분 실적에서 대여소별 직전 10·30·60분 이용량을 월별로 계산한다."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.preprocessing.recent_usage import RECENT_SQL, recent_metadata
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.scratch import scratch_root

# 전월 마지막 한 시간까지 읽는다. 전체 대여 공백 중 남은 반납도
# 평소 이용량과 같은 기준으로 제외한다. 빈 구간을 0으로 간주하지 않는다.
SOURCE_SQL = """
WITH observations AS (
    SELECT station_no, bucket_start_kst, rental_count, return_count
    FROM read_parquet(?)
    WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
      AND NOT EXISTS (
          SELECT 1 FROM gaps WHERE bucket_start_kst >= lo AND bucket_start_kst < hi
      )
)
"""


def validate_month(db, path, month, meta):
    """서울의 숫자 ID 검사 대신 ST 접두사와 앞자리 0을 보존해 검사한다."""
    if checksum(path) != meta["sha256"]:
        raise ValueError(f"{month} 실적 해시 불일치")
    rows, keys, bad = db.execute(
        """
        SELECT count(*), count(DISTINCT (station_no, bucket_start_kst)),
               count(*) FILTER (WHERE station_no IS NULL
                 OR NOT regexp_full_match(station_no, 'ST[0-9]+')
                 OR station_no IN (SELECT unnest(?::VARCHAR[]))
                 OR bucket_start_kst IS NULL OR strftime(bucket_start_kst,'%Y-%m') <> ?
                 OR time_bucket(INTERVAL '10 minutes',bucket_start_kst) <> bucket_start_kst
                 OR rental_count IS NULL OR return_count IS NULL
                 OR rental_count<0 OR return_count<0 OR rental_count+return_count=0)
        FROM read_parquet(?)
    """,
        [sorted(INTERNAL), month, str(path)],
    ).fetchone()
    if bad or not rows or rows != keys or rows != meta["rows"]:
        raise ValueError(f"{month} 실적 키·건수 오류")


def build_month(db, paths, start, end, dest, info):
    # 08:30 기준 직전 10분은 [08:20, 08:30). 서울과 같은 연속성 검사를
    # 공용 SQL로 수행하므로 결측 전의 오래된 실적을 당겨서 더하지 않는다.
    db.execute(
        "COPY (" + SOURCE_SQL + RECENT_SQL + ") TO ? "
        "(FORMAT PARQUET, COMPRESSION ZSTD, KV_METADATA {recent_usage: ?})",
        [
            [str(p) for p in paths],
            start - timedelta(hours=1),
            end,
            start,
            end,
            str(dest),
            json.dumps(info),
        ],
    )
    if recent_metadata(dest, start.date(), False) != info:
        raise ValueError(f"{dest.name} 결과 또는 관측 기준 확인 필요")
    rows, stations, half, full, first, last = db.execute(
        """
        SELECT count(*), count(DISTINCT station_no),count(rental_last_30m),
            count(rental_last_60m), min(prediction_at_kst), max(prediction_at_kst)
        FROM read_parquet(?)
    """,
        [str(dest)],
    ).fetchone()
    if not start <= first <= last < end or not full <= half <= rows:
        raise ValueError(f"{dest.name} 시각 또는 집계 오류")
    return {
        **info,
        "rows": rows,
        "stations": stations,
        "valid_30m": half,
        "valid_60m": full,
        "first": str(first),
        "last": str(last),
        "sha256": checksum(dest),
    }


def run(trips: Path, output: Path, overwrite=False):
    source = trips / "manifest.json"
    digest = checksum(source)
    meta = json.loads(source.read_text(encoding="utf-8"))
    first, last = [datetime.strptime(m, "%Y-%m") for m in meta["range"]]
    if (
        meta["region"] != "daejeon"
        or set(meta["excluded_if_either_station"]) != set(INTERNAL)
        or first > last
    ):
        raise ValueError("타슈 10분 실적 지역·제외 기준·기간 확인 필요")
    months = {}
    start = first
    while start <= last:
        end = (start + timedelta(days=32)).replace(day=1)
        months[start.strftime("%Y-%m")] = (start, end)
        start = end
    if set(months) != set(meta["outputs"]):
        raise ValueError("10분 원본 월 누락 또는 범위 불일치")
    files = [trips / f"{month}.parquet" for month in months]
    versions = file_versions(tuple(files))
    gaps = meta["citywide_no_rentals_12h_kst_half_open"]
    report = {
        "region": "daejeon",
        "basis": "recorded",
        "range": meta["range"],
        "keys": ["station_no", "prediction_at_kst"],
        "unit": "건",
        "window": "KST [prediction_at_kst - duration, prediction_at_kst)",
        "excluded_gaps_kst": gaps,
        "excluded_ids": sorted(INTERNAL),
        "input_manifest_sha256": digest,
        "script_sha256": checksum(Path(__file__)),
        "online_availability_verified": False,
        "outputs": {},
    }
    with (
        TemporaryDirectory(dir=scratch_root()) as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        db.execute("CREATE TEMP TABLE gaps(lo TIMESTAMP, hi TIMESTAMP)")
        if gaps:
            db.executemany("INSERT INTO gaps VALUES (?,?)", gaps)
        work = Path(tmp)
        for i, (month, (start, end)) in enumerate(months.items()):
            validate_month(db, files[i], month, meta["outputs"][month])
            paths = files[max(0, i - 1) : i + 1]
            info = {
                "month": month,
                "region": "daejeon",
                "basis": "recorded",
                "previous_month_available": i > 0,
                "sources": {p.name: meta["outputs"][p.stem]["sha256"] for p in paths},
            }
            stats = build_month(db, paths, start, end, work / files[i].name, info)
            report["outputs"][month] = stats
            print(f"[{i + 1}/{len(files)}] {month} · {stats['rows']:,}행", flush=True)
        if checksum(source) != digest or file_versions(tuple(files)) != versions:
            raise ValueError("처리 중 10분 실적 변경")
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            overwrite,
            lock_name=".recent_usage.lock",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    run(**vars(parser.parse_args()))
