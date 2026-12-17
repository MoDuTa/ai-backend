"""대전 타슈의 적용 월 직전 실적으로 대여소·요일·시간대별 평소 이용량을 만든다."""

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.preprocessing.rental_profile import HISTORY_DAYS
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.scratch import scratch_root

DAY = 144
WEEK = 7 * DAY
WINDOWS = {"0_30": 0, "30_60": 3, "60_90": 6}


def known_gaps(gaps, start, end):
    """월초까지 이미 12시간을 채운 공백만 과거 표본에서 제외한다."""
    cutoff = datetime.combine(end, datetime.min.time())
    lower = datetime.combine(start, datetime.min.time())
    result = []
    for lo, hi in gaps:
        begin = datetime.fromisoformat(lo)
        stop = min(datetime.fromisoformat(hi), cutoff)
        if stop > lower and stop - begin >= timedelta(hours=12):
            result.append([str(max(begin, lower)), str(stop)])
    return result


def history(db, paths, start, end, gaps):
    # 원본에 기록된 구간만 사용한다. 긴 대여 공백에 남은 반납도 평균에서 제외한다.
    db.execute("CREATE OR REPLACE TEMP TABLE gaps(lo TIMESTAMP, hi TIMESTAMP)")
    if gaps:
        db.executemany("INSERT INTO gaps VALUES (?,?)", gaps)
    table = db.execute(
        """
        SELECT station_no, bucket_start_kst, rental_count, return_count
        FROM read_parquet(?)
        WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
          AND NOT EXISTS (SELECT 1 FROM gaps WHERE bucket_start_kst >= lo AND bucket_start_kst < hi)
        ORDER BY station_no,bucket_start_kst
    """,
        [[str(p) for p in paths], start, end],
    ).to_arrow_table()
    if not len(table) or any(c.null_count for c in table.columns):
        raise ValueError("실적이 없거나 필수 열에 결측이 있습니다.")
    return table


def profile(
    table: pa.Table, start: date, end: date, *, include_120m: bool = False
) -> pa.Table:
    """같은 요일의 표본을 합산한다. 월말을 넘어간 미래 관측은 받지 않는다."""
    ids = table["station_no"].combine_chunks().dictionary_encode()
    stations = ids.dictionary
    if not pc.all(pc.match_substring_regex(stations, "^ST[0-9]+$")).as_py() or set(
        stations.to_pylist()
    ) & set(INTERNAL):
        raise ValueError("대여소 ID와 제외 정책을 확인하세요.")
    station = ids.indices.to_numpy().astype(np.int64)
    time = table["bucket_start_kst"].to_numpy()
    delta = time - np.datetime64(start)
    bucket = delta // np.timedelta64(10, "m")
    duration = (end - start).days * DAY
    rentals = table["rental_count"].to_numpy()
    returns = table["return_count"].to_numpy()
    # B 방식은 V4로 판정된 빈 칸만 0건으로 가져온다. 미확인 칸은 입력에서 제외한다.
    estimated = None
    if "estimated" in table.column_names:
        if table["estimated"].null_count or not pa.types.is_boolean(table["estimated"].type):
            raise ValueError("추정 0건 여부를 확인하세요.")
        estimated = table["estimated"].to_numpy().astype(np.uint8)
    empty = (rentals + returns) == 0
    if (
        not 0 < duration <= HISTORY_DAYS * DAY
        or (bucket < 0).any()
        or (bucket >= duration).any()
        or (delta != bucket * np.timedelta64(10, "m")).any()
        or (rentals < 0).any()
        or (returns < 0).any()
        or (empty.any() if estimated is None else not np.array_equal(empty, estimated))
    ):
        raise ValueError("10분 시각 또는 건수 오류")
    # 대여소 경계에 빈 한 칸을 둬 서로 다른 대여소의 연속 시각을 합치지 않는다.
    sequence = station * (duration + 1) + bucket
    if (np.diff(sequence) <= 0).any():
        raise ValueError("대여소·시각 중복 또는 정렬 오류")
    # 월요일 00:00부터 일요일 23:50까지 대여소당 1,008칸으로 집계한다.
    size = len(stations) * WEEK

    def indices(s, t):
        return s * WEEK + (t + start.weekday() * DAY) % WEEK

    def aggregate(idx, r, t):
        count = np.bincount(idx, minlength=size)

        def mean(values):
            total = np.bincount(idx, weights=values, minlength=size)
            return np.divide(
                total,
                count,
                out=np.full(size, np.nan, dtype=np.float32),
                where=count > 0,
            )

        return count.astype(np.uint8), mean(r), mean(t)

    count, avg_r, avg_t = aggregate(indices(station, bucket), rentals, returns)
    columns = {
        "sample_count": count,
        "avg_rental_10min": avg_r,
        "avg_return_10min": avg_t,
    }
    present = count > 0

    def ratio(idx, zeros, slots):
        # 분모는 유효 표본에 들어간 10분 칸 수다. 표본이 없으면 비율도 미확인이다.
        return np.divide(
            np.bincount(idx, weights=zeros, minlength=size), slots,
            out=np.full(size, np.nan, dtype=np.float32), where=slots > 0,
        )

    if estimated is not None:
        columns["estimated_zero_ratio_10min"] = ratio(indices(station, bucket), estimated, count)
    # 서울과 동일하게 평일 출근·퇴근 시간대의 표본 가중 순반납량을 사용한다.
    commute = np.zeros(size, dtype=np.float32)
    shape = (-1, 7, DAY)
    for band in (slice(42, 54), slice(102, 114)):
        peak = np.s_[:, :5, band]
        weights = count.reshape(shape)[peak]
        net = avg_t.reshape(shape)[peak] - avg_r.reshape(shape)[peak]
        total = np.nansum(net * weights, axis=2, keepdims=True)
        commute.reshape(shape)[peak] = total / np.maximum(
            weights.sum(axis=2, keepdims=True), 1
        )
    commute[count == 0] = np.nan
    columns["commute_net_inflow"] = commute


    def add_windows(width, windows):
        # 시각이 엄격히 증가하므로 양 끝의 차이가 칸 수와 맞아야 중간 누락이 없다.
        span = width - 1
        pos = np.flatnonzero(sequence[span:] - sequence[:-span] == span)

        def totals(values):
            result = values[pos].astype(np.int64)
            for step in range(1, width):
                result += values[pos + step]
            return result

        rental_sum, return_sum = totals(rentals), totals(returns)
        zeros = totals(estimated) if estimated is not None else None
        for name, shift in windows.items():
            # 자정을 넘더라도 요일과 시간대는 예측 기준 시각으로 복원한다.
            valid = bucket[pos] >= shift
            first = pos[valid]
            idx = indices(station[first], bucket[first] - shift)
            n, r, t = aggregate(idx, rental_sum[valid], return_sum[valid])
            if zeros is not None:
                columns[f"estimated_zero_ratio_{name}"] = ratio(idx, zeros[valid], n * width)
            columns[f"sample_count_{name}"] = n
            columns[f"avg_rental_{name}"] = r
            columns[f"avg_return_{name}"] = t
            columns[f"avg_net_inflow_{name}"] = t - r
            np.logical_or(present, n > 0, out=present)

    add_windows(3, WINDOWS)
    if include_120m:
        # 같은 과거 날짜의 60~120분 여섯 칸을 하나의 표본으로 사용한다.
        add_windows(6, {"60_120": 6})
    keys = np.flatnonzero(present)
    return pa.table(
        {
            "station_no": stations.take(keys // WEEK),
            "weekday": (keys % WEEK // DAY + 1).astype(np.uint8),
            "slot_10min": (keys % DAY).astype(np.uint8),
            **{k: pa.array(v[keys], from_pandas=True) for k, v in columns.items()},
        }
    )


def run(folder: Path, output: Path, overwrite=False):
    source = folder / "manifest.json"
    digest = checksum(source)
    meta = json.loads(source.read_text(encoding="utf-8"))
    first, last = [date.fromisoformat(m + "-01") for m in meta["range"]]
    if (
        first >= last
        or meta["region"] != "daejeon"
        or set(meta["excluded_if_either_station"]) != set(INTERNAL)
    ):
        raise ValueError("대전 10분 집계 기간과 제외 기준을 확인하세요.")
    paths = {m: folder / f"{m}.parquet" for m in meta["outputs"]}
    versions = file_versions(tuple(paths.values()))
    for m, p in paths.items():
        if checksum(p) != meta["outputs"][m]["sha256"]:
            raise ValueError(f"{m} 실적 해시 불일치")
    gaps = meta["citywide_no_rentals_12h_kst_half_open"]
    audit = {
        "region": "daejeon",
        "basis": "recorded",
        "history_days": HISTORY_DAYS,
        "keys": ["station_no", "weekday", "slot_10min"],
        "script_sha256": checksum(Path(__file__)),
        "input_manifest_sha256": digest,
        "no_history_month": first.strftime("%Y-%m"),
        "gap_policy": "known_at_month_start",
        "outputs": {},
    }
    with (
        TemporaryDirectory(dir=scratch_root()) as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": tmp,
            }
        ) as db,
    ):
        work = Path(tmp)
        end = (first + timedelta(days=32)).replace(day=1)
        while end <= last:
            month = end.strftime("%Y-%m")
            start = max(first, end - timedelta(days=HISTORY_DAYS))
            months = sorted(
                {
                    (start + timedelta(days=i)).strftime("%Y-%m")
                    for i in range((end - start).days)
                }
            )
            if month not in paths or not set(months) <= paths.keys():
                raise ValueError(f"{month} 집계 월 누락")
            info = {
                "start": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "basis": "recorded",
                "sources": {
                    paths[m].name: meta["outputs"][m]["sha256"] for m in months
                },
                "region": "daejeon",
                "excluded_gaps_kst": known_gaps(gaps, start, end),
            }
            data = history(
                db, [paths[m] for m in months], start, end, info["excluded_gaps_kst"]
            )
            result = profile(data, start, end)
            if pc.sum(result["sample_count"]).as_py() != len(data):
                raise ValueError(f"{month} 표본 합계 불일치")
            path = work / f"{month}.parquet"
            pq.write_table(
                result.replace_schema_metadata({"rental_profile": json.dumps(info)}),
                path,
                compression="zstd",
            )
            audit["outputs"][month] = {
                **info,
                "rows": len(result),
                "sha256": checksum(path),
                "stations": pc.count_distinct(result["station_no"]).as_py(),
                "samples": {
                    k: pc.sum(result[k]).as_py()
                    for k in result.column_names
                    if k.startswith("sample_count")
                },
                "nulls": {k: result[k].null_count for k in result.column_names},
            }
            print(f"{month} · {len(result):,}행", flush=True)
            del data, result
            end = (end + timedelta(days=32)).replace(day=1)
        if (
            checksum(source) != digest
            or file_versions(tuple(paths.values())) != versions
        ):
            raise ValueError("처리 중 10분 집계 변경")
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            overwrite,
            lock_name=".rental_profile.lock",
        )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args.trips, args.output, args.overwrite)
