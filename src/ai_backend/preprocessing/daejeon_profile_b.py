"""타슈 월별 평소 이용량 B. 적용 월 전까지 판정한 V4와 실제 거래를 함께 집계한다."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ai_backend.features.data_versions import checksum
from ai_backend.features.registry import DAEJEON_PROFILE_BASIS, DAEJEON_PROFILE_WINDOWS
from ai_backend.preprocessing import daejeon_rekey as rk
from ai_backend.preprocessing import daejeon_rental_profile as rp
from ai_backend.preprocessing import daejeon_rental_status as st
from ai_backend.preprocessing.tashu_10min import INTERNAL

BASIS = "daejeon_profile_b_v1"
BASIS_120M = DAEJEON_PROFILE_BASIS


def status_month(db, trips, ids, tm, month, cache):
    periods = pd.period_range(
        max(min(ids), st.history_start(month).to_period("M")), month
    )
    # 매월 다시 읽는 과거 거래까지 검증하고, 검증된 사본만 번호 보정에 넘긴다.
    sources = {}
    with TemporaryDirectory(dir=cache) as temp:
        snapshot = Path(temp)
        for m in periods:
            copy = snapshot / f"{m}.parquet"
            shutil.copyfile(trips / copy.name, copy)
            digest = checksum(copy)
            if digest != tm["outputs"][str(m)]["sha256"]:
                raise ValueError(f"{m} 대전 10분 실적 판본 불일치")
            sources[str(m)] = digest
        paths = rk.remap_history(db, ids, month, periods, snapshot, cache / "scratch")
    path = cache / (str(month) + ".parquet")
    gaps = st.gaps_at_month_end(tm["citywide_no_rentals_12h_kst_half_open"], month)
    _, entry = st.build_month(db, paths, month, min(ids), gaps, path)
    entry["sources"] = sources
    return entry


def build_profile(db, ids, tm, month, cache, output, *, include_120m=False):
    """V4는 이력 월 말에 동결하고, 서로 다른 달의 번호는 적용 직전 장소에 맞춘다."""
    end = month.start_time.date()
    start = max(min(ids).start_time.date(), end - pd.Timedelta(days=rp.HISTORY_DAYS))
    months = pd.period_range(pd.Period(start, "M"), month - 1)
    target = rk.aliases_at(ids, month - 1)
    gaps = rp.known_gaps(tm["citywide_no_rentals_12h_kst_half_open"], start, end)
    db.execute("CREATE OR REPLACE TEMP TABLE gaps(lo TIMESTAMP, hi TIMESTAMP)")
    if gaps:
        db.executemany("INSERT INTO gaps VALUES (?,?)", gaps)
    db.execute("""CREATE OR REPLACE TEMP TABLE eligible(
        station_no VARCHAR, bucket_start_kst TIMESTAMP, rental_count INTEGER,
        return_count INTEGER, estimated BOOLEAN)""")
    sources = {}
    for k in months:
        table = cache / f"{k}.parquet"
        info = rk.read(table.with_suffix(".json"))
        if (
            info["sha256"] != checksum(table)
            or info["cutoff_exclusive_kst"] != (k + 1).start_time.isoformat()
        ):
            raise ValueError(f"{k} V4 판본 또는 판정 기준일 불일치")
        sources.update(info["sources"])
        names = ids[k].map(target).rename("alias").reset_index()
        db.register("names", names)
        db.execute(
            """INSERT INTO eligible
            SELECT alias,bucket_start_kst,rental_count_v4,return_count_v4,status_v4='estimated_zero'
            FROM read_parquet(?) JOIN names USING(station_no)
            WHERE alias IS NOT NULL AND bucket_start_kst>=? AND bucket_start_kst<?
              AND status_v4 IN ('observed','estimated_zero')
              AND NOT EXISTS (SELECT 1 FROM gaps WHERE bucket_start_kst>=lo AND bucket_start_kst<hi)
        """,
            [str(table), start, end],
        )
    db.fetchall()
    history = db.sql(
        "SELECT * FROM eligible ORDER BY station_no,bucket_start_kst"
    ).to_arrow_table()
    db.execute("DROP TABLE eligible")
    if not len(history) or any(c.null_count for c in history.columns):
        raise ValueError(f"{month} 평소 이용량의 실적이 없거나 필수 열이 비었습니다.")

    # 한 대여소의 시계열을 자르지 않고 100곳씩 집계해 메모리 사용량을 제한한다.
    ends = pc.run_end_encode(history["station_no"].combine_chunks()).run_ends.to_numpy()
    chunks = []
    offset = 0
    for stop in [*ends[99:-1:100], ends[-1]]:
        batch = history.slice(offset, int(stop) - offset)
        chunks.append(rp.profile(batch, start, end, include_120m=include_120m))
        offset = int(stop)
    result = pa.concat_tables(chunks)
    path = output / f"{month}.parquet"
    pq.write_table(result, path, compression="zstd")
    return {
        "region": "daejeon",
        "basis": BASIS_120M if include_120m else BASIS,
        "start": str(start),
        "end_exclusive": str(end),
        "excluded_gaps_kst": gaps,
        "rows": len(result),
        "stations": len(ends),
        "sources": {f"{m}.parquet": sources[str(m)] for m in months},
        "v4_sources": sources,
        "sha256": checksum(path),
    }


def make_manifest(identity: Path, *, include_120m=False):
    receipt = {
        "region": "daejeon",
        "basis": BASIS_120M if include_120m else BASIS,
        "history_days": rp.HISTORY_DAYS,
        "gap_policy": "known_at_month_start",
        "zero_rule": "daejeon_v4_month_end_v1",
        "ratio_basis": "estimated_slots_over_valid_slots",
        "identity_sha256": checksum(identity),
        "outputs": {},
    }
    if include_120m:
        receipt["complete_windows_minutes_half_open"] = list(map(list, DAEJEON_PROFILE_WINDOWS))
    return receipt


def run(bike: Path, output: Path, cache: Path, *, include_120m=False):
    trips = bike / "rental_10min"
    identity = bike / "station_identity_v1/station_identity.parquet"
    ids = rk.identities(identity)
    tm = rk.read(trips / "manifest.json")
    first, last = map(pd.Period, tm["range"])
    if (
        min(ids) != first
        or max(ids) != last
        or set(tm["excluded_if_either_station"]) != set(INTERNAL)
    ):
        raise ValueError("대전 내부 ID와 거래 기간·제외 정책을 확인하세요.")
    output.mkdir(parents=True, exist_ok=False)
    receipt = make_manifest(identity, include_120m=include_120m)
    with duckdb.connect(config={"threads": 2, "memory_limit": "768MB"}) as db:
        db.execute("SET temp_directory=?", [str(cache / "spill")])
        for k in pd.period_range(first, last - 1):
            meta = status_month(db, trips, ids, tm, k, cache)
            rk.save(cache / f"{k}.json", meta)
            receipt["outputs"][str(k + 1)] = build_profile(
                db, ids, tm, k + 1, cache, output, include_120m=include_120m
            )
            print(f"{k + 1} 완료", flush=True)
    rk.save(output / "manifest.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bike", type=Path, required=True, help="대전 processed/bike 폴더"
    )
    parser.add_argument("--output", type=Path, required=True, help="새 로컬 출력 폴더")
    parser.add_argument(
        "--include-120m", action="store_true", help="60~120분의 연속 6칸 통계를 추가한 B v2 생성"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="tashu-profile-b-") as cache:
        run(args.bike, args.output, Path(cache), include_120m=args.include_120m)


if __name__ == "__main__":
    main()
