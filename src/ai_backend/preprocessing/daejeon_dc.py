"""대전 타슈 DC 후보를 학습 구간 안에서 월별로 비교한다. 정답과 실적은 수정하지 않는다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_dc_report import write_report
from ai_backend.preprocessing.daejeon_rental_status import gaps_at_month_end
from ai_backend.preprocessing.rental_10min import parse_month
from ai_backend.preprocessing.station_dc import pair_activity
from ai_backend.preprocessing.tashu_10min import INTERNAL

THRESHOLDS = (24, 72, 168, 720)
MIN_CORR = 0.5
TOP_K = 10
# 각 묶음 안에서 24, 72, 168, 720시간 순서로 실험 번호를 부여한다.
GROUPS = (("V0", False), ("V3", False), ("V3", True), ("V4", False), ("V4", True))
TIERS = ("low", "medium", "high")
REVIEW_CASES = (11, 19)


def history(month):
    """적용 월 1일 0시 직전까지 마감된 과거만 사용한다."""
    return pd.period_range(max(pd.Period("2022-08"), month - 12), month - 1, freq="M")


def read_checked(path, meta, columns=None):
    if checksum(path) != meta["sha256"]:
        raise ValueError(f"입력 해시 불일치 {path}")
    table = pq.read_table(path, columns=columns)
    if len(table) != meta["rows"] or checksum(path) != meta["sha256"]:
        raise ValueError(f"입력 변경 또는 행 수 불일치 {path}")
    return table


def population(trips, manifest, prior):
    """전월 실적이 한 칸이라도 있는 대여소를 고정하고, 도시 공백에 걸친 날은 이용량 분모와 분자에서 뺀다."""
    meta = manifest["outputs"][str(prior)]
    df = read_checked(trips / f"{prior}.parquet", meta).to_pandas()
    days = df.bucket_start_kst.dt.normalize()
    if not days.between(prior.start_time, prior.end_time).all():
        raise ValueError(f"{prior} 외 거래 발견")
    valid_days = pd.date_range(prior.start_time, periods=prior.days_in_month)
    gaps = gaps_at_month_end(manifest["citywide_no_rentals_12h_kst_half_open"], prior)
    for start, end in gaps:
        overlap = (valid_days < pd.Timestamp(end)) & (
            valid_days + pd.Timedelta(days=1) > pd.Timestamp(start)
        )
        valid_days = valid_days[~overlap]
    ids = pd.Index(df.station_no.unique()).difference(list(INTERNAL)).sort_values()
    if not len(ids) or not len(valid_days):
        raise ValueError(f"{prior} 모집단 또는 이용량 산출일 부족")
    totals = (
        df.loc[days.isin(valid_days)]
        .groupby("station_no")[["rental_count", "return_count"]]
        .sum()
    )
    daily = totals.sum(axis=1).reindex(ids, fill_value=0) / len(valid_days)
    tiers = np.select([daily < 10, daily < 50], TIERS[:2], default=TIERS[2])
    return pd.DataFrame(
        {"station_no": ids, "daily_trips": daily.to_numpy(), "tier": tiers}
    ), len(valid_days)


def validate_history(hourly, trips, months):
    """판정표의 과거 참조 월까지 포함해 시간 집계와 현재 거래 판본을 대조합니다."""
    versions = {}
    for month in months:
        entry = hourly["outputs"].get(f"{month}.parquet", {})
        gaps = trips.get("citywide_no_rentals_12h_kst_half_open", [])
        period = pd.Period(month, freq="M")
        cutoff = (period + 1).start_time
        if "month_end_gaps" in entry:
            mismatch = entry["month_end_gaps"] != gaps_at_month_end(gaps, period)
        else:
            # 구판은 전체 공백을 적용했다. 월말 이후에야 확정된 공백이 겹칠 때만 재생성한다.
            mismatch = any(
                cutoff - pd.Timedelta(hours=12) < pd.Timestamp(lo) < cutoff
                for lo, _ in gaps
            )
        if mismatch:
            raise ValueError(f"{month} 월말 공백 기준 불일치. 판정표와 시간별 집계를 다시 생성하세요.")
        sources = entry.get("trip_checksums")
        if not isinstance(sources, dict) or not sources.get(str(month)):
            raise ValueError(f"{month} 원천 판본 누락. 시간별 집계를 다시 생성하세요.")
        for key, digest in sources.items():
            if (
                not digest
                or key > str(month)
                or trips["outputs"].get(key, {}).get("sha256") != digest
            ):
                raise ValueError(
                    f"{key} 거래 판본 불일치. {month} 판정표·시간별 집계를 다시 생성하세요."
                )
            versions[key] = digest
    return versions


def hourly_inputs(root, manifest, months, ids):
    """4단계 출력의 대여소 순서가 월마다 달라서 ID로 행을 맞춘다. 이력 없는 시간은 -1로 보존한다."""
    width = sum(m.days_in_month * 24 for m in months)
    shape = (len(ids), width)
    counts = {d: np.full(shape, -1, np.int16) for d in ("rental", "return")}
    valid = {v: np.zeros(shape, bool) for v in ("V0", "V3", "V4")}
    estimated = {v: np.zeros(shape, bool) for v in ("V3", "V4")}
    offset = 0
    for m in months:
        path = root / f"{m}.parquet"
        meta = manifest["outputs"][path.name]
        if pd.Timestamp(meta["cutoff_exclusive_kst"]) != (m + 1).start_time:
            raise ValueError(f"{m} 마감 시각 불일치")
        table = read_checked(path, meta)
        hours = 24 * m.days_in_month

        def matrix(col, table=table, hours=hours):
            return table[col].to_numpy().reshape(-1, hours)

        stations = matrix("station_no")
        keys = pd.Index(stations[:, 0])
        if (
            not keys.is_unique
            or not (stations == stations[:, :1]).all()
            or not (
                matrix("hour_start_kst")
                == pd.date_range(m.start_time, periods=hours, freq="h").to_numpy()
            ).all()
        ):
            raise ValueError(f"{m} 대여소·정각 키 오류")
        if m == months[-1]:
            # 공백 중 반납만 기록된 대여소도 원본 모집단에 속합니다. 집계 값은 미확인으로 둡니다.
            active = set(keys) - set(INTERNAL)
            if active != set(ids):
                raise ValueError("전월 10분 실적과 시간별 집계의 대여소 불일치")
        indices = keys.get_indexer(ids)
        rows = indices >= 0
        dest = (rows, slice(offset, offset + hours))
        # 추정 칸은 0건만 더하므로 세 방식에서 유효한 값은 모두 V3와 같아야 한다.
        for direction, values in counts.items():
            base = matrix(f"{direction}_count_v3")
            if np.any((base < 0) | (base > np.iinfo(values.dtype).max)):
                raise ValueError("시간 합계 범위 초과")
            values[dest] = np.nan_to_num(base[indices[rows]], nan=-1)
            for version, version_mask in valid.items():
                raw = matrix(f"{direction}_count_{version.lower()}")
                present = ~np.isnan(raw)
                if np.any(present & (raw != base)):
                    raise ValueError("유효 합계 불일치")
                mask = present[indices[rows]]
                if direction == "return" and not np.array_equal(
                    version_mask[dest], mask
                ):
                    raise ValueError("대여·반납 유효 시간 불일치")
                version_mask[dest] = mask
        for version, fully_estimated in estimated.items():
            full = matrix(f"estimated_zero_slots_{version.lower()}")[indices[rows]] == 6
            if np.any(
                full
                & (
                    ~valid[version][dest]
                    | (counts["rental"][dest] != 0)
                    | (counts["return"][dest] != 0)
                )
            ):
                raise ValueError("전부 추정된 시간에 결측 또는 거래 발견")
            fully_estimated[dest] = full
        offset += hours
    return counts, valid, estimated


def pearson(n, sums, squares, cross):
    # 각 쌍이 공유하는 시간에서만 구한 합계다. 분모가 0인 쌍과 자기 자신은 순위에서 뺀다.
    variance = n * squares - sums**2
    valid = (n >= 2) & (variance > 0) & (variance.T > 0)
    denom = np.sqrt(np.maximum(variance, 0) * np.maximum(variance.T, 0))
    corr = np.full(n.shape, np.nan)
    np.divide(n * cross - sums * sums.T, denom, out=corr, where=valid)
    np.fill_diagonal(corr, np.nan)
    return corr


def correlations(values, mask, common, joint):
    # 정수 내적이 float32의 정확한 표현 범위를 넘을 수 있으면 배정밀도로 계산한다.
    x = np.where(mask, values, 0).astype(np.float32)
    if np.sum(x * x, axis=1, dtype=np.float64).max(initial=0) >= 2**24:
        x = x.astype(np.float64)
    sums = (x @ mask.T).astype(np.float64)
    squares = ((x * x) @ mask.T).astype(np.float64)
    cross = (x @ x.T).astype(np.float64)
    before = pearson(common, sums, squares, cross)
    # 양쪽 모두 0인 행을 빼면 합·제곱합·곱의 합은 그대로이고 표본 수만 줄어든다.
    after = pearson(common - joint, sums, squares, cross) if joint is not None else None
    return before, after


def select(corr, common, minimum):
    # ID 배열은 오름차순이다. 동률일 때 공통 시간 내림차순, 이웃 ID 오름차순을 적용한다.
    i, j = np.nonzero((common >= minimum) & (corr >= MIN_CORR))
    order = np.lexsort((j, -common[i, j], -corr[i, j], i))
    sizes = np.bincount(i, minlength=len(common))
    rank = np.arange(len(i)) - np.repeat(sizes.cumsum() - sizes, sizes) + 1
    keep = rank <= TOP_K
    take = order[keep]
    return i[take], j[take], rank[keep]


def cases(ids, counts, validity, estimated, *, review=False):
    for version, valid in validity.items():
        if review and version == "V0":
            continue
        mask = valid.astype(np.float32)
        common = (mask @ mask.T).astype(np.int32)
        joint = None
        if version in estimated:
            full = estimated[version].astype(np.float32)
            joint = (full @ full.T).astype(np.int32)
        for direction, values in counts.items():
            before, after = correlations(values, mask, common, joint)
            for exclude in [False, True] if joint is not None else [False]:
                n = common - joint if exclude else common
                corr = after if exclude else before
                group = GROUPS.index((version, exclude))
                for k, minimum in enumerate(THRESHOLDS):
                    # 재검토에서는 11·19번과 동시 추정 제외 전 비교에 필요한 7·15번만 계산한다.
                    if review and minimum != 168:
                        continue
                    config = {
                        "case": group * 4 + k + 1,
                        "version": version,
                        "exclude_joint": exclude,
                        "min_hours": minimum,
                        "direction": direction,
                    }
                    i, j, rank = select(corr, n, minimum)
                    hours = n[i, j]
                    both_est = (
                        joint[i, j] if joint is not None else np.zeros_like(hours)
                    )
                    pairs = pd.DataFrame(
                        {
                            "station_no": ids[i],
                            "neighbor_station_no": ids[j],
                            "rank": rank,
                            "correlation": corr[i, j],
                            "common_hours": hours,
                            "hours_before": common[i, j],
                            "corr_before": before[i, j],
                            "joint_estimated_hours_before": both_est,
                            "joint_estimated_ratio_before": both_est / common[i, j],
                            "joint_estimated_ratio": np.zeros(len(i))
                            if exclude
                            else both_est / hours,
                            **pair_activity(values, valid, i, j, hours),
                        }
                    )
                    # 동일한 쌍의 제외 전후 계수 변화는 순위 탈락 여부와 무관하게 기록한다.
                    if after is not None:
                        pairs["corr_after"] = after[i, j]
                        pairs["hours_after"] = common[i, j] - both_est
                    else:
                        pairs["corr_after"] = before[i, j]
                        pairs["hours_after"] = hours
                    yield config, pairs


def jaccard(current, previous):
    if previous is None or not (current or previous):
        return np.nan
    return len(current & previous) / len(current | previous)


def summarize(stations, pairs):
    mapped = stations.neighbors > 0
    result = {
        "stations": len(stations),
        "mapped": int(mapped.sum()),
        "links": len(pairs),
        "coverage": mapped.mean(),
        "full10_rate": (stations.neighbors == TOP_K).mean(),
        "mean_neighbors": stations.neighbors.mean(),
        "stable_samples": stations.jaccard.count(),
        "stability": stations.jaccard.mean(),
        "changed_sets": stations.changed.sum(),
        "versus_included": stations.vs_included.mean(),
        "corr_change": (pairs.corr_after - pairs.corr_before).mean(),
    }
    for name in (
        "correlation",
        "common_hours",
        "station_active_hours",
        "neighbor_active_hours",
        "both_active_hours",
        "both_zero_ratio",
        "joint_estimated_ratio_before",
        "joint_estimated_ratio",
    ):
        result["mean_" + name] = pairs[name].mean()
        result["median_" + name] = pairs[name].median()
    return result


def compare(month, population_df, inputs, previous, *, review=False):
    ids = population_df.station_no.to_numpy()
    monthly, by_tier, edges, details = [], [], [], []
    current = {}
    for config, pairs in cases(ids, *inputs, review=review):
        case, direction = config["case"], config["direction"]
        groups = pairs.groupby("station_no")["neighbor_station_no"].agg(set).to_dict()
        sets = {station: groups.get(station, set()) for station in ids}
        current[case, direction] = sets
        if review and case not in REVIEW_CASES:
            continue
        last = previous.get((case, direction), {})
        baseline = current[case - 4, direction] if config["exclude_joint"] else sets
        key = dict(month=str(month), **config)
        stations = population_df.assign(
            **key,
            neighbors=[len(s) for s in sets.values()],
            jaccard=[jaccard(sets[s], last.get(s)) for s in ids],
            changed=[sets[s] != baseline[s] for s in ids],
            vs_included=[jaccard(sets[s], baseline[s]) for s in ids],
        )
        pairs = pairs.assign(**key)
        pairs["tier"] = pairs.station_no.map(stations.set_index("station_no").tier)
        monthly.append({**key, **summarize(stations, pairs)})
        for tier in TIERS:
            by_tier.append(
                {
                    **key,
                    "tier": tier,
                    **summarize(
                        stations[stations.tier == tier], pairs[pairs.tier == tier]
                    ),
                }
            )
        edges.append(pairs)
        details.append(stations)
    return (
        pd.DataFrame(monthly),
        pd.DataFrame(by_tier),
        pd.concat(edges, ignore_index=True),
        pd.concat(details, ignore_index=True),
        current,
    )


def save_month(folder, report, by_tier, pairs, details, meta):
    folder.mkdir()
    if (
        len(report) != (4 if meta.get("review") else 40)
        or len(details) != report.stations.sum()
        or len(pairs) != report.links.sum()
    ):
        raise ValueError("조건·대여소·연결 집계 불일치")
    if (
        pairs.duplicated(
            ["case", "direction", "station_no", "neighbor_station_no"]
        ).any()
        or (
            (pairs.station_no == pairs.neighbor_station_no)
            | (pairs.common_hours < pairs.min_hours)
            | ~pairs.correlation.between(MIN_CORR, 1 + 1e-12)
            | (pairs["rank"] > TOP_K)
            | (pairs.both_zero_hours < 0)
        ).any()
    ):
        raise ValueError("선정 기준 또는 집계 불일치")
    for name, frame in (
        ("comparison.csv", report),
        ("tiers.csv", by_tier),
        ("neighbors.parquet", pairs),
        ("station_metrics.parquet", details),
    ):
        path = folder / name
        if name.endswith(".csv"):
            frame.to_csv(path, index=False, encoding="utf-8-sig")
        else:
            frame.to_parquet(path, index=False, compression="zstd")
        meta["outputs"][name] = {"rows": len(frame), "sha256": checksum(path)}
    (folder / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8"
    )


def pooled(output, report):
    """월별 평균의 평균을 피하고, 대여소·월과 연결·월 각각의 원래 분모를 쓴다."""
    folders = [output / month for month in report.month.unique()]
    stations = pd.concat(
        [pd.read_parquet(f / "station_metrics.parquet") for f in folders]
    )
    pairs = pd.concat([pd.read_parquet(f / "neighbors.parquet") for f in folders])
    rows = []
    keys = ["case", "direction", "version", "exclude_joint", "min_hours"]
    for values, group in stations.groupby(keys):
        selected = pairs[(pairs.case == values[0]) & (pairs.direction == values[1])]
        for tier in ("all", *TIERS):
            subset = group if tier == "all" else group[group.tier == tier]
            links = selected if tier == "all" else selected[selected.tier == tier]
            rows.append(
                {
                    **dict(zip(keys, values, strict=True)),
                    "tier": tier,
                    **summarize(subset, links),
                }
            )
    return pd.DataFrame(rows)


def rolling_inputs(cache, months, ids, hourly, hm, trips, tm):
    """재검토에서 같은 거래 월을 반복 해독하지 않고 직전 최대 12개월만 유지한다."""
    for old in set(cache).difference(months):
        del cache[old]
    width = sum(m.days_in_month * 24 for m in months)
    combined = [{}, {}, {}]
    offset = 0
    for m in months:
        if m not in cache:
            keys = (
                ids
                if m == months[-1]
                else population(trips, tm, m)[0].station_no.to_numpy()
            )
            # 전체 매핑에서는 학습 기간과 후속 기간 집계를 별도 폴더에 보존한다.
            root = hourly[m] if isinstance(hourly, dict) else hourly
            cache[m] = pd.Index(keys), hourly_inputs(root, hm, [m], keys)
        keys, blocks = cache[m]
        indices = keys.get_indexer(ids)
        rows = indices >= 0
        end = offset + m.days_in_month * 24
        for target, block in zip(combined, blocks, strict=True):
            for key, values in block.items():
                if key not in target:
                    # 해당 달에 등장하지 않은 대여소는 미확인이다.
                    fill = False if values.dtype == bool else -1
                    target[key] = np.full((len(ids), width), fill, dtype=values.dtype)
                target[key][rows, offset:end] = values[indices[rows]]
        offset = end
    return combined


def run(hourly, trips, output, start, end, *, review=False):
    if not "2022-09" <= start <= end <= "2025-06":
        raise ValueError("실험 적용 월은 2022-09~2025-06 학습 기간으로 제한합니다.")
    hm, tm = [
        json.loads((p / "manifest.json").read_text(encoding="utf8"))
        for p in (hourly, trips)
    ]
    if (
        hm["region"] != "daejeon"
        or hm["timezone"] != "Asia/Seoul"
        or tm["region"] != "daejeon"
    ):
        raise ValueError("지역 또는 시간대 불일치")
    required = pd.period_range(
        history(pd.Period(start, freq="M"))[0], pd.Period(end, freq="M") - 1
    )
    versions = validate_history(hm, tm, required)
    if any(checksum(trips / f"{m}.parquet") != h for m, h in versions.items()):
        raise ValueError("10분 실적 해시 불일치")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".dc-") as tmp:
        ready = Path(tmp) / "report"
        ready.mkdir()
        _write_comparison(hourly, trips, ready, start, end, review, hm, tm)
        ready.rename(output)


def _write_comparison(hourly, trips, output, start, end, review, hm, tm):
    previous, reports, tiers = {}, [], []
    cache = {}
    for month in pd.period_range(start, end, freq="M"):
        months = history(month)
        pop, days = population(trips, tm, month - 1)
        print(f"{month} · 과거 {months[0]}~{months[-1]} · {len(pop):,}곳", flush=True)
        with threadpool_limits(limits=4, user_api="blas"):
            ids = pop.station_no.to_numpy()
            inputs = (
                rolling_inputs(cache, months, ids, hourly, hm, trips, tm)
                if review
                else hourly_inputs(hourly, hm, months, ids)
            )
            report, by_tier, pairs, details, previous = compare(
                month, pop, inputs, previous, review=review
            )
            del inputs
        meta = {
            "region": "daejeon",
            "timezone": "Asia/Seoul",
            "apply_month": str(month),
            "cutoff_exclusive_kst": month.start_time.isoformat(),
            "purpose": "DC comparison only",
            "review": review,
            "cases": list(REVIEW_CASES) if review else list(range(1, 21)),
            "script_sha256": checksum(Path(__file__)),
            "min_correlation": MIN_CORR,
            "top_k": TOP_K,
            "trip_month": str(month - 1),
            "trip_sha256": tm["outputs"][str(month - 1)]["sha256"],
            "trip_checksums": validate_history(hm, tm, months),
            "valid_days": days,
            "excluded_ids": sorted(INTERNAL),
            "hourly_sha256": {
                str(m): hm["outputs"][f"{m}.parquet"]["sha256"] for m in months
            },
            "outputs": {},
        }
        save_month(output / str(month), report, by_tier, pairs, details, meta)
        print(f"{month} · {len(report)}개 비교 · {len(pairs):,}개 연결", flush=True)
        reports.append(report)
        tiers.append(by_tier)
        del pairs, details
    cache.clear()
    summary = pd.concat(reports)
    grouped = pd.concat(tiers)
    aggregate = pooled(output, summary)
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    grouped.to_csv(output / "tiers.csv", index=False, encoding="utf-8-sig")
    aggregate.to_csv(output / "aggregate.csv", index=False, encoding="utf-8-sig")
    write_report(output, summary, grouped, aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hourly", "trips", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("from-month", "to-month"):
        parser.add_argument("--" + arg, type=parse_month, required=True)
    parser.add_argument("--review", action="store_true", help="6단계 11·19번 재검토")
    args = parser.parse_args()
    run(
        args.hourly,
        args.trips,
        args.output,
        args.from_month,
        args.to_month,
        review=args.review,
    )


if __name__ == "__main__":
    main()
