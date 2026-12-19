"""서울 10분 이용량의 0건 판정표를 월별로 만듭니다. 이후 실적을 참조하는 사후 분석 전용입니다."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.monthly_inputs import STATION_SNAPSHOTS_SQL
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    SOURCES,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.features.rental_windows import (
    MERGED_EVIDENCE_SQL,
    load_counts,
    load_evidence,
)
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.scratch import scratch_root
from ai_backend.storage.inputs import input_path

SLOTS_PER_DAY = 144
WEEK = 7 * SLOTS_PER_DAY
NEAR = 36  # 앞뒤 각각 6시간. 판단 대상 칸 자체는 제외합니다.
STATUSES = ("observed", "confirmed_zero", "estimated_zero", "unknown")


def station_days(db, snapshot, start, end):
    """기준판에 포함된 날짜만 출력합니다. 등록 자체를 운영 증거로 쓰지 않습니다."""
    rows = db.execute(
        STATION_SNAPSHOTS_SQL
        + """
        , daily AS (
            SELECT day, snapshot_month
            FROM range(?::DATE, ?::DATE, INTERVAL '1 day') AS d(day)
            ASOF JOIN snapshots ON day >= available_on
        )
        SELECT station_no, date_diff('day', ?::DATE, day) AS d
        FROM daily JOIN stations USING (snapshot_month)
        """,
        [str(snapshot), start, end, start],
    ).fetchnumpy()
    ids, indices = np.unique(rows["station_no"], return_inverse=True)
    if not len(ids) or any(not s or not s.isdecimal() for s in ids):
        raise ValueError("대여소 기준판의 번호와 게시일을 확인하세요.")
    active = np.zeros((len(ids), (end - start).days), dtype=bool)
    active[indices, rows["d"]] = True
    if active.sum() != len(indices) or not active.any(axis=0).all():
        raise ValueError("대여소 기준판에 키 중복 또는 적용할 수 없는 날짜가 있습니다.")
    db.register("station_ids", pa.table({"station_no": ids, "i": np.arange(len(ids))}))
    return ids, active


def city_hours(db, paths, start, end, slots):
    """같은 요일·시각의 앞뒤 4주 중앙값과 비교합니다. 없는 월은 비교에서 뺍니다."""
    totals = db.execute(
        """
        SELECT date_diff('minute', ?::TIMESTAMP, bucket_start_kst) // 10 AS t,
               sum(rental_count)::BIGINT AS rentals, sum(return_count)::BIGINT AS returns
        FROM read_parquet(?) WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
        GROUP BY bucket_start_kst
        """,
        [
            start,
            [str(p) for p in paths],
            start - timedelta(weeks=4),
            end + timedelta(weeks=4),
        ],
    ).fetchnumpy()
    # 파일이 있는 월의 공백은 도시 거래량 검사에서만 0으로 셉니다.
    pad = WEEK * 4
    city = np.zeros((2, slots + 2 * pad))
    city[:, totals["t"] + pad] = [totals["rentals"], totals["returns"]]
    months = {path.stem for path in paths}
    if (start - timedelta(days=1)).strftime("%Y-%m") not in months:
        city[:, :pad] = np.nan
    if end.strftime("%Y-%m") not in months:
        city[:, -pad:] = np.nan
    refs = np.stack([city[:, k * WEEK : k * WEEK + slots] for k in range(9) if k != 4])
    # 비교 가능한 주가 없으면 통과시키지 않습니다.
    median = np.ma.median(np.ma.masked_invalid(refs), axis=0).filled(np.nan)
    current = city[:, pad:-pad]
    healthy = ((current > 0) & (current >= median * 0.1)).all(axis=0)
    return healthy.reshape(-1, 6).all(axis=1)


def inventory(db, paths, start, end, n, slots):
    rows = db.execute(
        """
        SELECT i, date_diff('hour', ?::TIMESTAMP, observed_at_kst) AS h,
               stock_count::INTEGER AS stock,
               observed_at_kst = date_trunc('hour', observed_at_kst) AS aligned
        FROM read_parquet(?) inv JOIN station_ids
          ON ltrim(trim(inv.station_no::VARCHAR), '0') = station_ids.station_no
        WHERE observed_at_kst BETWEEN ? AND ?
        """,
        [start, [str(p) for p in paths], start, end],
    ).fetchnumpy()
    # -1은 미관측입니다. 재고 0대도 양쪽 정각 비교에 사용합니다.
    stock = np.full((n, slots // 6 + 1), -1, dtype=np.int32)
    if (
        np.ma.is_masked(rows["stock"])
        or (rows["stock"] < 0).any()
        or not rows["aligned"].all()
    ):
        raise ValueError("정각 재고에 잘못된 시각 또는 재고가 있습니다.")
    stock[rows["i"], rows["h"]] = rows["stock"]
    if (stock >= 0).sum() != len(rows["i"]):
        raise ValueError("정각 재고의 대여소·시각 키가 중복됩니다.")
    return stock


def confirmed_slots(db, evidence, start, end, shape):
    """운영·수집 구간이 각각 10분 전체를 포함할 때만 확인된 0건을 허용합니다."""
    confirmed = np.zeros(shape, dtype=bool)
    if not evidence:
        return confirmed
    load_evidence(db, *evidence)
    intervals = db.execute(
        MERGED_EVIDENCE_SQL
        + """
        SELECT i, greatest(start_kst, ?::TIMESTAMP), least(end_kst, ?::TIMESTAMP)
        FROM merged_evidence LEFT JOIN station_ids USING (station_no)
        WHERE (station_no IS NULL OR i IS NOT NULL) AND end_kst > ? AND start_kst < ?
        """,
        [start, end, start, end],
    ).fetchall()
    coverage = np.zeros(shape[1], dtype=bool)
    step = timedelta(minutes=10)
    for i, left, right in intervals:
        first = -((start - left) // step)  # 시작은 올림, 끝은 내림
        last = (right - start) // step
        mask = coverage if i is None else confirmed[i]
        mask[first:last] = True
    confirmed &= coverage
    return confirmed


def activity(db, paths, start, end, n, slots, *, cutoff=None):
    """월 경계를 넘어 앞뒤 6시간을 읽고, 기록이 있는 칸만 거래 근거로 삼습니다."""
    margin = timedelta(minutes=10 * NEAR)
    # DC 계산에서는 적용 월부터의 거래를 전후 거래 근거로 쓸 수 없습니다.
    until = end + margin if cutoff is None else min(end + margin, cutoff)
    load_counts(db, paths, start - margin, until)
    rows = db.execute(
        """
        SELECT i, date_diff('minute', ?::TIMESTAMP, bucket_start_kst) // 10 AS t,
               rental_count::INTEGER AS r, return_count::INTEGER AS b
        FROM source_counts JOIN station_ids USING (station_no)
        """,
        [start - margin],
    ).fetchnumpy()
    present = np.zeros((n, slots + 2 * NEAR), dtype=bool)
    present[rows["i"], rows["t"]] = True
    rentals = np.zeros((n, slots), dtype=np.int32)
    returns = np.zeros_like(rentals)
    internal = (rows["t"] >= NEAR) & (rows["t"] < NEAR + slots)
    index = rows["i"][internal], rows["t"][internal] - NEAR
    rentals[index] = rows["r"][internal]
    returns[index] = rows["b"][internal]
    # 누적합의 차이로 이전 36칸과 이후 36칸을 각각 검사합니다.
    prefix = np.zeros((n, present.shape[1] + 1), dtype=np.int16)
    np.cumsum(present, axis=1, out=prefix[:, 1:])
    before = prefix[:, NEAR : NEAR + slots] > prefix[:, :slots]
    after = prefix[:, 2 * NEAR + 1 :] > prefix[:, NEAR + 1 : NEAR + slots + 1]
    return rentals, returns, present[:, NEAR:-NEAR], before & after


def write_status(path, start, ids, active, counts, stock, city, confirmed, info):
    rentals, returns, observed, bracketed = counts
    slots = rentals.shape[1]
    pair = (stock[:, :-1] >= 0) & (stock[:, 1:] >= 0)
    net = (returns - rentals).reshape(len(ids), -1, 6).sum(axis=2)
    matches = pair & (np.diff(stock, axis=1) == net)
    times = np.datetime64(start, "us") + np.arange(slots) * np.timedelta64(10, "m")
    totals = np.zeros(4, dtype=np.int64)
    # 서울 한 달 약 1,200만 행을 한꺼번에 문자열 표로 만들지 않습니다.
    with pq.ParquetWriter(path, SCHEMA, compression="zstd") as writer:
        for offset in range(0, len(ids), 100):
            i, t = np.nonzero(
                np.repeat(active[offset : offset + 100], SLOTS_PER_DAY, axis=1)
            )
            i += offset
            h = t // 6
            candidate = matches[i, h] & city[h] & bracketed[i, t]
            # 실제 기록을 먼저 보존하고 빈 칸에서만 확인/추정/미확인을 구분합니다.
            status = np.select(
                [observed[i, t], confirmed[i, t], candidate], [0, 1, 2], default=3
            )
            totals += np.bincount(status, minlength=4)
            writer.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array(ids).take(i),
                        pa.array(times[t]),
                        pa.array(STATUSES).take(status),
                        pa.array(rentals[i, t], mask=status == 3),
                        pa.array(returns[i, t], mask=status == 3),
                        pair[i, h],
                        city[h],
                        bracketed[i, t],
                        matches[i, h],
                    ],
                    schema=SCHEMA,
                )
            )
        info["counts"] = dict(zip(STATUSES, totals.tolist(), strict=True))
        writer.add_key_value_metadata({"rental_status": json.dumps(info)})
    if pq.read_metadata(path).num_rows != active.sum() * SLOTS_PER_DAY:
        raise ValueError("기준판의 대여소별 예상 10분 구간 수와 저장 행 수가 다릅니다.")


SCHEMA = pa.schema(
    [
        ("station_no", pa.string()),
        ("bucket_start_kst", pa.timestamp("us")),
        ("usage_status", pa.string()),
        ("experiment_rental_count", pa.int32()),
        ("experiment_return_count", pa.int32()),
        ("inventory_pair", pa.bool_()),
        ("city_hour_ok", pa.bool_()),
        ("station_bracketed", pa.bool_()),
        ("net_matches", pa.bool_()),
    ]
)


def status_inputs(root: Path, month: str):
    start = datetime.fromisoformat(f"{parse_month(month)}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    snapshot = input_path(root, STATION_SNAPSHOTS)
    previous = (start - timedelta(days=1)).strftime("%Y-%m")
    following = end.strftime("%Y-%m")
    rental_paths = [
        input_path(root, RENTAL_COUNTS) / f"{m}.parquet" for m in (previous, month, following)
    ]
    stock_paths = [input_path(root, INVENTORY_COUNTS) / f"{m}.parquet" for m in (month, following)]
    for required in (snapshot, rental_paths[1], stock_paths[0]):
        if not required.is_file():
            raise FileNotFoundError(required)
    evidence = tuple(input_path(root, key) for key in TARGET_EVIDENCE_FILES)
    if not all(p.is_file() for p in evidence):
        evidence = ()
    rentals = [p for p in rental_paths if p.is_file()]
    stocks = [p for p in stock_paths if p.is_file()]
    return snapshot, rental_paths, stock_paths, rentals, stocks, evidence


def build_rental_status(root: Path, month: str, *, overwrite: bool = False) -> Path:
    start = datetime.fromisoformat(f"{parse_month(month)}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    output = input_path(root, SOURCES["rental_status"].pattern.format(month=month))
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"이미 저장된 월입니다. 교체하려면 --overwrite 사용: {output}"
        )
    snapshot, rental_paths, stock_paths, rentals, stocks, evidence = status_inputs(root, month)
    sources = (snapshot, *rentals, *stocks, *evidence)
    versions = file_versions(sources)
    info = {
        "month": month,
        "basis": "seoul_rental_status_v1",
        "retrospective_only": True,
        "station_window_minutes": NEAR * 10,
        "reference_weeks_each_side": 4,
        "min_city_fraction": 0.1,
        "has_evidence": bool(evidence),
        "sources": {p.relative_to(root).as_posix(): checksum(p) for p in sources},
        "missing": [
            p.relative_to(root).as_posix()
            for p in (
                *rental_paths,
                *stock_paths,
                *(input_path(root, key) for key in TARGET_EVIDENCE_FILES),
            )
            if not p.is_file()
        ],
    }
    slots = (end - start).days * SLOTS_PER_DAY
    print(f"{month} · 기준판, 도시 거래량 및 재고 확인", flush=True)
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
            ids, active = station_days(db, snapshot, start, end)
            city = city_hours(db, rentals, start, end, slots)
            stock = inventory(db, stocks, start, end, len(ids), slots)
            confirmed = confirmed_slots(db, evidence, start, end, (len(ids), slots))
            print(f"{month} · {len(ids):,}개 대여소 앞뒤 거래 확인", flush=True)
            counts = activity(db, rentals, start, end, len(ids), slots)
        print(f"{month} · 공백 판정 및 저장", flush=True)
        write_status(staged, start, ids, active, counts, stock, city, confirmed, info)
        if file_versions(sources) != versions:
            raise ValueError("정제 중 입력이 바뀌었습니다. 다시 실행하세요.")
        publish([staged], output.parent, overwrite, lock_name=".rental_status.lock")
    print(
        f"{month} · " + ", ".join(f"{k} {v:,}" for k, v in info["counts"].items()),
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
            build_rental_status(args.drive_root, month, overwrite=args.overwrite)
            month = (
                datetime.fromisoformat(f"{month}-01") + timedelta(days=32)
            ).strftime("%Y-%m")
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
