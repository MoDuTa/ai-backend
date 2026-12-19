"""대전 DC 이웃 선정용 10분 무거래 추정 실험. 실측·정답·온라인 피처와 분리한다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.preprocessing.daejeon_rental_profile import known_gaps
from ai_backend.preprocessing.publication import PENDING, PUBLISH_LOCK
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.scratch import scratch_root

DAY = 144
LOOKBACK = 84  # 전후 28일 중 월 경계·장애로 빠진 날을 이전 날짜로 보충
GROUPS = ("low", "medium", "high", "insufficient")
HOURS = (12, 6, 3, 0)
MIN_DAYS = (28, 42, 49, 57)
STATUSES = pa.array(["unknown", "observed", "estimated_zero"])


def reference_days(valid):
    """대상일을 제외한 56일과 같은 요일 8일을 고른다. 다음 달은 읽지 않는다."""
    good = valid.reshape(-1, DAY).all(axis=1)
    for d in range(LOOKBACK, len(good)):
        future = [j for j in range(d + 1, min(d + 29, len(good))) if good[j]]
        past = [j for j in range(d - 1, d - LOOKBACK - 1, -1) if good[j]]
        weekly = [j for j in future + past if (j - d) % 7 == 0]
        yield (future + past)[:56], weekly[:8]


def day_profiles(daily, city, valid):
    """전후 활동일 수와 도시 대여·반납별 거래량 하한을 계산한다."""
    n = daily.shape[1] - LOOKBACK
    tier = np.full((len(daily), n), 3, dtype=np.uint8)
    active = np.zeros_like(tier)
    threshold = np.full((2, n, DAY), np.inf)
    for d, (days, weeks) in enumerate(reference_days(valid)):
        if len(days) == 56:
            history = daily[:, days]
            tier[:, d] = np.searchsorted([10, 50], history.mean(axis=1), side="right")
            active[:, d] = np.count_nonzero(history, axis=1)
        if len(weeks) == 8:
            median = np.median(city[:, weeks, :], axis=1)
            threshold[:, d] = np.maximum(1, median * 0.1)
    return tier, active, threshold.reshape(2, -1)


def bracket_distance(seen, valid):
    """대상 칸 자체는 제외하고 양쪽의 가장 가까운 실적까지 거리 중 큰 값을 구한다."""
    t = np.arange(seen.shape[1], dtype=np.int32)
    # 장애 칸에서 탐색을 끊는다. 끝 위치에는 반대쪽 자료가 없으므로 큰 값을 쓴다.
    inf = len(t) * 2
    edges = seen | ~valid
    before = np.maximum.accumulate(np.where(edges, t, -inf), axis=1)
    after = np.minimum.accumulate(np.where(edges, t, inf)[:, ::-1], axis=1)[:, ::-1]
    prev = np.pad(before[:, :-1], ((0, 0), (1, 0)), constant_values=-inf)
    nxt = np.pad(after[:, 1:], ((0, 0), (0, 1)), constant_values=inf)
    blocked = ~valid[prev.clip(0, len(t) - 1)] | ~valid[nxt.clip(0, len(t) - 1)]
    return np.where(
        blocked | (prev < 0) | (nxt >= len(t)), inf, np.maximum(t - prev, nxt - t)
    )


def candidates(counts, valid, city, profiles):
    """실적이 있는 칸은 그 칸만 가렸을 때의 오판 가능성을 동시에 계산한다."""
    tier, active, threshold = profiles
    start = LOOKBACK * DAY
    totals = city.reshape(2, -1)[:, start:]
    eligible = valid[start:]
    # 빈 칸은 차감량이 0이고, 기록 칸은 해당 대여소의 대여·반납을 모두 뺀다.
    # 등급·활동일·도시 중앙값도 대상일 전체를 제외했으므로 가린 값이 근거에 남지 않는다.
    city_ok = ((totals[:, None] - counts[:, :, start:]) >= threshold[:, None]).all(
        axis=0
    )
    seen = counts[:, :, start - 72 :].any(axis=0)
    distance = bracket_distance(seen, valid[start - 72 :])[:, 72:]
    ok = city_ok & eligible
    limit = np.repeat(np.take(HOURS, tier), DAY, axis=1)
    continuity = np.repeat(active >= np.take(MIN_DAYS, tier), DAY, axis=1)
    v3 = ok & (distance <= limit * 6)
    return seen[:, 72:] & eligible, {
        "V1": ok & (distance <= 18),
        "V2": ok & (distance <= 36),
        "V3": v3,
        "V4": v3 & continuity,
    }


def measure(seen, rules, valid, tier):
    """정각부터 여섯 칸을 모두 확보한 시간과 1개 칸씩 가렸을 때의 오판을 센다."""
    results = []
    for k, name in enumerate(GROUPS):
        group = np.repeat(tier == k, DAY, axis=1)
        observed = seen & group
        empty = group & valid & ~seen
        if not group.any():
            continue
        for version, candidate in {"V0": np.zeros_like(seen), **rules}.items():
            estimated = empty & candidate
            full = (observed | estimated).reshape(len(seen), -1, 6).all(axis=2)
            results.append(
                {
                    "group": name,
                    "version": version,
                    "observed": int(observed.sum()),
                    "empty": int(empty.sum()),
                    "estimated": int(estimated.sum()),
                    "masked_as_zero": int((observed & candidate).sum()),
                    "complete_hours": int(full.sum()),
                }
            )
    return results


def batch_table(ids, times, counts, seen, rules, tier, active):
    """원래 값이 있는 칸만 기록값을 저장한다. V3·V4 추정과 미확인을 구분한다."""
    station_index = np.repeat(np.arange(len(ids), dtype=np.int32), len(times))
    columns = {
        "station_no": pa.array(ids).take(station_index),
        "bucket_start_kst": pa.array(np.tile(times, len(ids))),
        "tier": pa.array(GROUPS).take(np.repeat(tier.ravel(), DAY)),
        "active_days_56": pa.array(
            np.repeat(active.ravel(), DAY), mask=np.repeat(tier.ravel() == 3, DAY)
        ),
    }
    for version in ("V3", "V4"):
        code = np.where(seen, 1, np.where(rules[version], 2, 0)).astype(np.int8)
        columns["status_" + version.lower()] = STATUSES.take(code.ravel())
        for direction, values in zip(("rental", "return"), counts, strict=True):
            columns[f"{direction}_count_{version.lower()}"] = pa.array(
                values.ravel(), mask=code.ravel() == 0
            )
    return pa.table(columns)


def history_start(month: pd.Period) -> pd.Timestamp:
    """해당 판정 월에 참조할 수 있는 가장 이른 거래 시각입니다."""
    return month.start_time - pd.Timedelta(days=LOOKBACK)


def gaps_at_month_end(gaps, month):
    """V4 판정 시점까지 12시간을 채운 공백만 이력 구간에 적용한다."""
    return known_gaps(gaps, history_start(month).date(), (month + 1).start_time.date())


def build_dc_month(db, paths, month, first, gaps, path):
    """일반 집계와 번호 변경 재집계 모두 해당 월 마감 시점의 공백만 사용한다."""
    frozen = gaps_at_month_end(gaps, month)
    summary, entry = build_month(db, paths, month, first, frozen, path)
    entry["month_end_gaps"] = frozen
    return summary, entry


def build_month(db, paths, month, first, gaps, path):
    """월말에 동결한다. 해당 월과 이전 월에 기록된 자료만 사용한다."""
    end = (month + 1).start_time
    begin = history_start(month)
    times = pd.date_range(begin, end, freq="10min", inclusive="left")
    valid = times >= first.start_time
    for lo, hi in gaps:
        valid &= ~((times >= pd.Timestamp(lo)) & (times < pd.Timestamp(hi)))
    data = db.execute(
        """
        SELECT station_no, date_diff('minute', ?::TIMESTAMP, bucket_start_kst)//10 AS t,
               rental_count, return_count
        FROM read_parquet(?) WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
    """,
        [begin.to_pydatetime(), paths, begin.to_pydatetime(), end.to_pydatetime()],
    ).df()
    t = data.t.to_numpy()
    start = LOOKBACK * DAY
    ids = np.sort(data.station_no[t >= start].unique().to_numpy())
    # 도시 합계에는 해당 월에 활동하지 않은 대여소의 과거 기록도 포함한다.
    city = np.stack(
        [
            np.bincount(t, weights=data[key], minlength=len(times))
            for key in ("rental_count", "return_count")
        ]
    ).astype(np.int64)
    city[:, ~valid] = 0
    city = city.reshape(2, -1, DAY)
    station = pd.Index(ids).get_indexer(data.station_no)
    keep = (station >= 0) & valid[t]
    station, t = station[keep], t[keep]
    values = data[["rental_count", "return_count"]].to_numpy(dtype=np.int32)[keep]
    del data
    metrics = []
    schema = pa.schema(
        [
            ("station_no", pa.string()),
            ("bucket_start_kst", pa.timestamp("us")),
            ("tier", pa.string()),
            ("active_days_56", pa.uint8()),
            *[
                (f"{key}_{v}", typ)
                for v in ("v3", "v4")
                for key, typ in (
                    ("status", pa.string()),
                    ("rental_count", pa.int32()),
                    ("return_count", pa.int32()),
                )
            ],
        ]
    )
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for offset in range(0, len(ids), 128):
            block = ids[offset : offset + 128]
            counts = np.zeros((2, len(block), len(times)), dtype=np.int32)
            sel = (station >= offset) & (station < offset + len(block))
            counts[:, station[sel] - offset, t[sel]] = values[sel].T
            daily = counts.reshape(2, len(block), -1, DAY).sum(axis=(0, 3))
            profiles = day_profiles(daily, city, valid)
            seen, rules = candidates(counts, valid, city, profiles)
            tier, active, _ = profiles
            metrics.extend(measure(seen, rules, valid[start:], tier))
            table = batch_table(
                block,
                times[start:].to_numpy(dtype="datetime64[us]"),
                counts[:, :, start:],
                seen,
                rules,
                tier,
                active,
            )
            writer.write_table(table.cast(schema))
    stats = pd.DataFrame(metrics).groupby(["version", "group"], as_index=False).sum()
    stats.insert(0, "month", str(month))
    rows = len(ids) * (len(times) - start)
    if pq.read_metadata(path).num_rows != rows:
        raise ValueError(f"{month}: 저장 행 수 불일치")
    return stats, {
        "rows": rows,
        "stations": len(ids),
        "cutoff_exclusive_kst": end.isoformat(),
        "gap_slots": int((~valid[start:]).sum()) * len(ids),
        "sha256": checksum(path),
    }


def run(trips: Path, output: Path, from_month: str, to_month: str):
    source = trips / "manifest.json"
    digest = checksum(source)
    meta = json.loads(source.read_text(encoding="utf-8"))
    first, last = [pd.Period(m, freq="M") for m in meta["range"]]
    months = pd.period_range(from_month, to_month, freq="M")
    if (
        not len(months)
        or months[0] < first
        or months[-1] > last
        or meta["region"] != "daejeon"
        or set(meta["excluded_if_either_station"]) != set(INTERNAL)
    ):
        raise ValueError("기간 또는 타슈 집계 기준을 확인하세요.")
    if (
        not (output / PENDING).exists()
        and output.exists()
        and any(
            p.name not in {PUBLISH_LOCK, ".daejeon_status.lock"}
            for p in output.iterdir()
        )
    ):
        raise FileExistsError(f"새 출력 폴더를 지정하세요: {output}")
    gaps = meta["citywide_no_rentals_12h_kst_half_open"]
    report = {
        "region": "daejeon",
        "range": [from_month, to_month],
        "timezone": "Asia/Seoul",
        "purpose": "DC 과거 이웃 선정 실험 전용. 정답·온라인 입력으로 사용 금지",
        "point_in_time_verified": False,
        "input_manifest_sha256": digest,
        "script_sha256": checksum(Path(__file__)),
        "gaps": gaps,
        "groups": GROUPS,
        "tier_edges": [10, 50],
        "hours": HOURS[:3],
        "min_days": MIN_DAYS[:3],
        "history": "각 판정일 제외, 이후 최대 28일과 이전 최대 84일에서 56일 확보. 해당 월 말 마감.",
        "city": "각 방향별 양수이며 동일 요일과 시각 8일 중앙값의 10% 이상",
        "inputs": {},
        "outputs": {},
    }
    records = []
    with (
        TemporaryDirectory(dir=scratch_root()) as tmp,
        duckdb.connect(
            config={"threads": 2, "memory_limit": duckdb_memory_limit()}
        ) as db,
    ):
        work = Path(tmp)
        for i, m in enumerate(months, 1):
            paths = []
            lo = max(first, history_start(m).to_period("M"))
            for p in pd.period_range(lo, m, freq="M"):
                path = trips / f"{p}.parquet"
                if str(p) not in report["inputs"]:
                    entry = meta["outputs"][str(p)]
                    validate_month(db, path, str(p), entry)
                    report["inputs"][str(p)] = entry["sha256"]
                paths.append(str(path))
            dest = work / f"{m}.parquet"
            table, result = build_dc_month(db, paths, m, first, gaps, dest)
            records.append(table)
            result["trip_checksums"] = {
                Path(p).stem: report["inputs"][Path(p).stem] for p in paths
            }
            report["outputs"][dest.name] = result
            print(f"[{i}/{len(months)}] {m} {result['rows']:,}칸", flush=True)
        if checksum(source) != digest or any(
            checksum(trips / f"{m}.parquet") != h for m, h in report["inputs"].items()
        ):
            raise ValueError("실험 중 입력이 변경되었습니다.")
        monthly = pd.concat(records, ignore_index=True)
        summary = (
            monthly.drop(columns="month")
            .groupby("version", as_index=False)
            .sum(numeric_only=True)
        )
        for name, table in [("comparison", monthly), ("summary", summary)]:
            table["filled_pct"] = (
                100 * table.estimated / table["empty"].replace(0, np.nan)
            )
            table["masked_as_zero_pct"] = (
                100 * table.masked_as_zero / table.observed.replace(0, np.nan)
            )
            table.to_csv(work / f"{name}.csv", index=False, encoding="utf-8-sig")
        report["reports"] = {p.name: checksum(p) for p in work.glob("*.csv")}
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), *work.glob("*.csv"), manifest],
            output,
            False,
            lock_name=".daejeon_status.lock",
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-month", type=parse_month, required=True)
    parser.add_argument("--to-month", type=parse_month, required=True)
    print(run(**vars(parser.parse_args())).to_string(index=False))
