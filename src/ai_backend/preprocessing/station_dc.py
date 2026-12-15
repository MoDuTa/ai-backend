"""서울 DC 월별 이웃을 생성합니다. 기본 기준은 추정 0건 포함, 공통 720시간입니다."""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.monthly_inputs import STATION_SNAPSHOTS_SQL
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.preprocessing.rental_10min import parse_month
from ai_backend.preprocessing.rental_status import (
    SLOTS_PER_DAY,
    WEEK,
    activity,
    confirmed_slots,
    inventory,
)

DEFAULT_HOURS = 720
DEFAULT_BASIS = "with_zeros"
THRESHOLDS = (24, 72, 168, DEFAULT_HOURS)
MIN_CORR = 0.5
TOP_K = 10


def prior_city_hours(db, paths, start, end):
    """시간별로 6칸 모두 서울 거래량이 직전 8주 동일 요일·시각 중앙값의 10% 이상인지 검사."""
    pad = 8 * WEEK
    size = (end - start).days * SLOTS_PER_DAY
    first = start - timedelta(weeks=8)
    rows = db.execute(
        """
        SELECT date_diff('minute', ?::TIMESTAMP, bucket_start_kst) // 10 AS t,
               sum(rental_count)::BIGINT AS r, sum(return_count)::BIGINT AS b
        FROM read_parquet(?) WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
        GROUP BY bucket_start_kst
    """,
        [first, [str(p) for p in paths], first, end],
    ).fetchnumpy()
    city = np.zeros((2, pad + size))
    city[:, rows["t"]] = [rows["r"], rows["b"]]
    # 이력 초기에 파일 자체가 없는 달은 비교에서 제외합니다.
    months = {p.stem for p in paths}
    for day in range(56):
        if (first + timedelta(days=day)).strftime("%Y-%m") not in months:
            city[:, day * SLOTS_PER_DAY : (day + 1) * SLOTS_PER_DAY] = np.nan
    samples = np.stack([city[:, k * WEEK : k * WEEK + size] for k in range(8)])
    median = np.ma.median(np.ma.masked_invalid(samples), axis=0).filled(np.nan)
    today = city[:, pad:]
    return (
        ((today > 0) & (today >= 0.1 * median)).all(axis=0).reshape(-1, 6).all(axis=1)
    )


def hourly_block(db, ids, month, cutoff, trips, stocks, evidence):
    """적용 월 기준 대여소에 대해 10분 실적을 합칩니다. 한 칸이라도 미확인이면 결측입니다."""
    start, end = (
        month.start_time.to_pydatetime(),
        (month + 1).start_time.to_pydatetime(),
    )
    if end > cutoff:
        raise ValueError("DC 이력은 적용 월 시작 전까지입니다.")
    n, slots = len(ids), (end - start).days * SLOTS_PER_DAY
    db.register("station_ids", pa.table({"station_no": ids, "i": np.arange(n)}))
    city = prior_city_hours(
        db, [trips[m] for m in (month - 2, month - 1, month) if m in trips], start, end
    )
    stock_paths = [stocks[m] for m in (month, month + 1) if m in stocks]
    # 마지막 달에는 다음 정각이 마감 시각과 같으므로 그 재고를 읽지 않습니다.
    stock_end = min(end, cutoff - timedelta(microseconds=1))
    stock = inventory(db, stock_paths, start, stock_end, n, slots)
    confirmed = confirmed_slots(db, evidence, start, end, (n, slots))
    paths = [trips[m] for m in (month - 1, month, month + 1) if m in trips]
    rentals, returns, observed, nearby = activity(
        db, paths, start, end, n, slots, cutoff=cutoff
    )
    pair = (stock[:, :-1] >= 0) & (stock[:, 1:] >= 0)
    r = rentals.reshape(n, -1, 6).sum(axis=2, dtype=np.int32)
    b = returns.reshape(n, -1, 6).sum(axis=2, dtype=np.int32)
    balanced = pair & (np.diff(stock, axis=1) == b - r) & city
    confirmed &= ~observed
    estimated = nearby & ~(confirmed | observed) & np.repeat(balanced, 6, axis=1)
    observed_n, confirmed_n, estimated_n = (
        x.reshape(n, -1, 6).sum(axis=2, dtype=np.uint8)
        for x in (observed, confirmed, estimated)
    )
    unknown_n = 6 - observed_n - confirmed_n - estimated_n
    return r, b, observed_n, confirmed_n, estimated_n, unknown_n


def write_hours(path, ids, months, cutoff, trips, stocks, evidence):
    """실제 거래만 쓴 경우와 0건을 더한 경우를 같은 대여소·시각에서 비교합니다."""
    shape = (len(ids), sum(m.days_in_month * 24 for m in months))
    rentals, returns = (np.zeros(shape, dtype=np.int32) for _ in range(2))
    observed, complete = (np.zeros(shape, dtype=bool) for _ in range(2))
    schema = pa.schema(
        [
            ("station_no", pa.string()),
            ("hour_start_kst", pa.timestamp("us")),
            ("rental_count", pa.int32()),
            ("return_count", pa.int32()),
            ("recorded_slots", pa.uint8()),
            ("confirmed_zero_slots", pa.uint8()),
            ("estimated_zero_slots", pa.uint8()),
            ("unknown_slots", pa.uint8()),
        ]
    )
    offset = 0
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for month in months:
            with duckdb.connect(
                config={"threads": 2, "memory_limit": duckdb_memory_limit()}
            ) as db:
                r, b, o, c, e, u = hourly_block(
                    db, ids, month, cutoff, trips, stocks, evidence
                )
            length = r.shape[1]
            block = slice(offset, offset + length)
            rentals[:, block], returns[:, block] = r, b
            observed[:, block], complete[:, block] = o == 6, u == 0
            times = np.datetime64(str(month) + "-01", "us") + np.arange(
                length
            ) * np.timedelta64(1, "h")
            mask = (u != 0).ravel()
            writer.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array(ids).take(np.repeat(np.arange(len(ids)), length)),
                        pa.array(np.tile(times, len(ids))),
                        pa.array(r.ravel(), mask=mask),
                        pa.array(b.ravel(), mask=mask),
                        o.ravel(),
                        c.ravel(),
                        e.ravel(),
                        u.ravel(),
                    ],
                    schema=schema,
                )
            )
            print(
                f"{month} · 기록 {int((o == 6).sum()):,}시간 · 0건 포함 {int((u == 0).sum()):,}시간",
                flush=True,
            )
            offset += length
    return rentals, returns, observed, complete


def correlations(values, mask, common):
    """각 쌍에서 동시에 유효한 시간만으로 평균·분산·공분산을 계산합니다."""
    x = values * mask
    sums = x @ mask.T
    variance = common * ((x * x) @ mask.T) - sums * sums
    numerator = common * (x @ x.T) - sums * sums.T
    valid = (variance > 0) & (variance.T > 0) & (common >= 2)
    denominator = np.sqrt(np.maximum(variance, 0) * np.maximum(variance.T, 0))
    corr = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, out=corr, where=valid)
    np.fill_diagonal(corr, np.nan)
    return corr


def pair_activity(values, valid, left, right, common_hours):
    """선택된 이웃의 공통 시간에서 해당 방향의 거래가 있었던 시간 수를 셉니다."""
    active = (values > 0) & valid
    counts = np.empty((3, len(left)), dtype=np.int32)
    # 전체 대여소 쌍 × 1년의 불리언 배열을 만들지 않도록 나눠 계산합니다.
    for start in range(0, len(left), 256):
        block = slice(start, start + 256)
        i, j = left[block], right[block]
        a, b = active[i], active[j]
        counts[0, block] = (a & valid[j]).sum(axis=1)
        counts[1, block] = (b & valid[i]).sum(axis=1)
        counts[2, block] = (a & b).sum(axis=1)
    station, neighbor, both = counts
    either = station + neighbor - both
    zeros = common_hours - either
    return {
        "station_active_hours": station,
        "neighbor_active_hours": neighbor,
        "both_active_hours": both,
        "either_active_hours": either,
        "both_zero_hours": zeros,
        "both_zero_ratio": zeros / common_hours,
    }


def compare(ids, rentals, returns, observed, complete, *, default_only=False):
    summaries = []
    links = []
    for basis, valid in (("observed", observed), (DEFAULT_BASIS, complete)):
        if default_only and basis != DEFAULT_BASIS:
            continue
        mask = valid.astype(np.float64)
        common = mask @ mask.T
        for direction, x in (("rental", rentals), ("return", returns)):
            corr = correlations(x, mask, common)
            # 상관계수가 같으면 공통 시간이 많은 순, 그다음 번호순입니다.
            for minimum in THRESHOLDS:
                is_default = basis == DEFAULT_BASIS and minimum == DEFAULT_HOURS
                if default_only and not is_default:
                    continue
                i, j = np.nonzero((common >= minimum) & (corr >= MIN_CORR))
                counts = np.bincount(i, minlength=len(ids))
                summaries.append(
                    {
                        "basis": basis,
                        "direction": direction,
                        "min_hours": minimum,
                        "is_default": is_default,
                        "stations": len(ids),
                        "mapped": int((counts > 0).sum()),
                        "full_top10": int((counts >= TOP_K).sum()),
                        "links": int(np.minimum(counts, TOP_K).sum()),
                    }
                )
                order = np.lexsort((j, -common[i, j], -corr[i, j], i))
                rank = (
                    np.arange(len(i)) - np.repeat(counts.cumsum() - counts, counts) + 1
                )
                keep = rank <= TOP_K
                i, j = i[order[keep]], j[order[keep]]
                hours = common[i, j].astype(int)
                links.append(
                    pd.DataFrame(
                        {
                            "basis": basis,
                            "direction": direction,
                            "min_hours": minimum,
                            "is_default": is_default,
                            "station_no": ids[i],
                            "neighbor_station_no": ids[j],
                            "rank": rank[keep],
                            "common_hours": hours,
                            "correlation": corr[i, j],
                            **pair_activity(x, valid, i, j, hours),
                        }
                    )
                )
            print(f"{basis} · {direction} 비교 완료", flush=True)
    return pd.DataFrame(summaries), pd.concat(links, ignore_index=True)


def build_dc(root: Path, output: Path, apply_month: str, *, compare_all=False):
    apply = pd.Period(parse_month(apply_month), freq="M")
    cutoff = apply.start_time.to_pydatetime()
    destination = output / str(apply)
    if destination.exists():
        raise FileExistsError(f"기존 비교 결과가 있습니다. {destination}")
    # 마감 시각 이전 파일만 선택합니다. 앞의 두 달은 직전 8주 참조에만 씁니다.
    periods = pd.period_range(apply - 14, apply - 1, freq="M")
    trips = {
        m: p for m in periods if (p := root / RENTAL_COUNTS / f"{m}.parquet").is_file()
    }
    if not trips or min(trips) > apply - 1:
        raise ValueError("적용 월 이전의 대여·반납 집계가 없습니다.")
    months = pd.period_range(max(min(trips), apply - 12), apply - 1, freq="M")
    stocks = {m: root / INVENTORY_COUNTS / f"{m}.parquet" for m in months}
    for month in months:
        if month not in trips or not stocks[month].is_file():
            raise ValueError(f"{month}의 10분 집계 또는 재고가 누락됐습니다.")
    stations = root / STATION_SNAPSHOTS
    evidence = tuple(root / key for key in TARGET_EVIDENCE_FILES)
    if not all(p.is_file() for p in evidence):
        evidence = ()
    inputs = (stations, *trips.values(), *stocks.values(), *evidence)
    versions = file_versions(inputs)
    with duckdb.connect() as db:
        snapshot = db.execute(
            STATION_SNAPSHOTS_SQL
            + """
            SELECT station_no, snapshot_month FROM stations
            JOIN (SELECT snapshot_month FROM snapshots WHERE available_on<=?
                  ORDER BY available_on DESC LIMIT 1) USING (snapshot_month)
            ORDER BY station_no::BIGINT
        """,
            [str(stations), cutoff.date()],
        ).fetchnumpy()
    ids = snapshot["station_no"]
    if not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("적용 월의 대여소 기준판이 없거나 번호가 중복됩니다.")
    print(
        f"{apply} 적용 · {len(ids):,}개 대여소 · {months[0]} ~ {months[-1]}", flush=True
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".dc-") as tmp:
        work = Path(tmp)
        data = write_hours(
            work / "hourly.parquet", ids, months, cutoff, trips, stocks, evidence
        )
        summary, links = compare(ids, *data, default_only=not compare_all)
        # 이력이 짧아 선정된 이웃이 없는 달도 다른 달과 같은 문자열 키로 읽습니다.
        if links.empty:
            links = links.astype({"station_no": "str", "neighbor_station_no": "str"})
        links["apply_month"] = str(apply)
        links.to_parquet(work / "neighbors.parquet", compression="zstd", index=False)
        summary.to_csv(work / "comparison.csv", index=False, encoding="utf-8-sig")
        manifest = {
            "apply_month": str(apply),
            "cutoff_exclusive_kst": cutoff.isoformat(),
            "history_start": str(months[0]),
            "history_end": str(months[-1]),
            "snapshot_month": snapshot["snapshot_month"][0],
            "station_count": len(ids),
            "thresholds": THRESHOLDS if compare_all else [DEFAULT_HOURS],
            "default_basis": DEFAULT_BASIS,
            "default_min_hours": DEFAULT_HOURS,
            "selection_reason": (
                "2025-01 서울 비교에서 168시간 대비 720시간은 대여·반납 각각 "
                "4곳만 감소해 더 많은 공통 표본을 요구하는 720시간을 선택했다."
            ),
            "min_correlation": MIN_CORR,
            "top_k": TOP_K,
            "city_reference_weeks": 8,
            "min_city_fraction": 0.1,
            "station_window_hours": 6,
            "observed_hours": int(data[2].sum()),
            "with_zeros_hours": int(data[3].sum()),
            "has_evidence": bool(evidence),
            "availability_basis": "event time, not publication time",
            "sources": {p.relative_to(root).as_posix(): checksum(p) for p in inputs},
            "outputs": {p.name: checksum(p) for p in work.iterdir()},
        }
        if versions != file_versions(inputs):
            raise ValueError("처리 중 입력 파일이 변경됐습니다.")
        (work / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        work.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--apply-month", type=parse_month, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/seoul_dc/v1"))
    parser.add_argument(
        "--compare",
        action="store_true",
        help="기록만·0건 포함 및 4개 시간 기준을 함께 비교",
    )
    args = parser.parse_args()
    try:
        print(
            build_dc(
                args.drive_root,
                args.output_dir,
                args.apply_month,
                compare_all=args.compare,
            ).to_string(index=False)
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
