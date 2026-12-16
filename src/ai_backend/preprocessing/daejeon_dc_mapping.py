"""타슈 DC 19번을 고정해 월별 대여·반납 이웃을 생성한다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import daejeon_dc as dc
from ai_backend.preprocessing.rental_10min import parse_month
from ai_backend.preprocessing.tashu_10min import INTERNAL

BASIS = "v4_exclude_joint_estimated"
MIN_HOURS = 168
CASE = 19


def sources(hourly, trips, months):
    """서로 다른 시점에 생성한 시간별 집계도 달마다 한 판만 선택한다."""
    tm = json.loads((trips / "manifest.json").read_text("utf8"))
    if tm["region"] != "daejeon" or set(tm["excluded_if_either_station"]) != set(
        INTERNAL
    ):
        raise ValueError("타슈 실적의 지역 또는 제외 대여소가 다릅니다.")
    roots, entries = {}, {}
    for folder in hourly:
        meta = json.loads((folder / "manifest.json").read_text("utf8"))
        if meta["region"] != "daejeon" or meta["timezone"] != "Asia/Seoul":
            raise ValueError("시간별 집계의 지역 또는 시간대가 다릅니다.")
        for m in months:
            name = f"{m}.parquet"
            if name not in meta["outputs"]:
                continue
            if m in roots:
                raise ValueError(f"{m} 시간별 집계 중복")
            roots[m] = folder
            entries[name] = meta["outputs"][name]
    for m in months:
        if m not in roots or str(m) not in tm["outputs"]:
            raise ValueError(f"{m} 시간별 집계 또는 실적 누락")
    hm = {"outputs": entries}
    versions = dc.validate_history(hm, tm, months)
    if any(checksum(trips / f"{m}.parquet") != h for m, h in versions.items()):
        raise ValueError("10분 실적 해시 불일치")
    return roots, hm, tm


def mapping(month, ids, inputs):
    """6단계와 동일한 쌍별 계산을 사용하고 19번의 순위만 저장한다."""
    counts, validity, estimated = inputs
    edges, summaries = [], []
    for config, pairs in dc.cases(
        ids, counts, {"V4": validity["V4"]}, estimated, review=True
    ):
        if config["case"] != CASE:
            continue
        if not config["exclude_joint"] or config["min_hours"] != MIN_HOURS:
            raise ValueError("19번 기준 불일치")
        pairs = pairs.assign(
            apply_month=str(month), basis=BASIS, is_default=True, **config
        )
        # 이웃이 없는 첫 달도 같은 열과 문자열 키를 유지한다.
        pairs = pairs.astype(
            dict.fromkeys(
                [
                    "station_no",
                    "neighbor_station_no",
                    "apply_month",
                    "direction",
                    "version",
                    "basis",
                ],
                "string",
            )
        )
        sizes = pairs.groupby("station_no").size()
        summaries.append(
            {
                "apply_month": str(month),
                **config,
                "basis": BASIS,
                "is_default": True,
                "stations": len(ids),
                "mapped": len(sizes),
                "coverage": len(sizes) / len(ids),
                "full_top10": int((sizes == dc.TOP_K).sum()),
                "links": len(pairs),
            }
        )
        edges.append(pairs)
    if {row["direction"] for row in summaries} != {"rental", "return"}:
        raise ValueError("방향별 결과 누락")
    return pd.concat(edges, ignore_index=True), pd.DataFrame(summaries)


def validate(pairs, ids):
    keys = ["direction", "station_no"]
    ordered = pairs.sort_values(
        [*keys, "correlation", "common_hours", "neighbor_station_no"],
        ascending=[True, True, False, False, True],
    )
    ranks = ordered.groupby(keys).cumcount() + 1
    if (
        pairs.duplicated([*keys, "neighbor_station_no"]).any()
        or not (ordered["rank"] == ranks).all()
        or (ranks > dc.TOP_K).any()
        or not pairs.station_no.isin(ids).all()
        or not pairs.neighbor_station_no.isin(ids).all()
        or (pairs.station_no == pairs.neighbor_station_no).any()
        or not pairs.correlation.between(dc.MIN_CORR, 1 + 1e-12).all()
        or not pairs.common_hours.ge(MIN_HOURS).all()
        or not pairs.common_hours.eq(
            pairs.hours_before - pairs.joint_estimated_hours_before
        ).all()
        or not pairs.both_zero_hours.between(0, pairs.common_hours).all()
    ):
        raise ValueError("DC 키·순위·공통 시간·상관계수 검증 실패")


def write_json(path, info):
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")


def run(hourly, trips, output, start, end):
    if not "2022-09" <= start <= end:
        raise ValueError("2022-09 이후의 적용 월 범위를 확인하세요.")
    months = pd.period_range(start, end, freq="M")
    required = pd.period_range(dc.history(months[0])[0], months[-1] - 1, freq="M")
    roots, hm, tm = sources(hourly, trips, required)
    cache, reports = {}, []
    info = {
        "region": "daejeon",
        "timezone": "Asia/Seoul",
        "range": [start, end],
        "case": CASE,
        "version": "V4",
        "default_basis": BASIS,
        "default_min_hours": MIN_HOURS,
        "min_correlation": dc.MIN_CORR,
        "top_k": dc.TOP_K,
        "excluded_ids": sorted(INTERNAL),
        "availability_basis": "거래 시각 기준 월말 마감. 실제 공개 시점 미확인",
        "population": "전월에 실기록이 있는 대여소",
        "scripts": {
            path.name: checksum(path) for path in (Path(__file__), Path(dc.__file__))
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"새 출력 폴더를 지정하세요. {output}")
    # 모든 달이 검증된 뒤 한 번에 공개한다. 이전 실험 결과와 원본은 그대로 둔다.
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        threadpool_limits(limits=4, user_api="blas"),
    ):
        work = Path(tmp) / "dc"
        work.mkdir()
        manifests = {}
        for i, m in enumerate(months, 1):
            history = dc.history(m)
            pop, _ = dc.population(trips, tm, m - 1)
            ids = pop.station_no.to_numpy()
            inputs = dc.rolling_inputs(cache, history, ids, roots, hm, trips, tm)
            pairs, summary = mapping(m, ids, inputs)
            del inputs
            validate(pairs, ids)
            folder = work / str(m)
            folder.mkdir()
            pairs.to_parquet(
                folder / "neighbors.parquet", compression="zstd", index=False
            )
            summary.to_csv(folder / "comparison.csv", index=False, encoding="utf-8-sig")
            outputs = {p.name: checksum(p) for p in folder.iterdir()}
            meta = {
                **info,
                "apply_month": str(m),
                "cutoff_exclusive_kst": m.start_time.isoformat(),
                "history_start": str(history[0]),
                "history_end": str(m - 1),
                "station_count": len(ids),
                "links": len(pairs),
                "trip_month": str(m - 1),
                "trip_sha256": tm["outputs"][str(m - 1)]["sha256"],
                "trip_checksums": dc.validate_history(hm, tm, history),
                "hourly_sha256": {
                    str(h): hm["outputs"][f"{h}.parquet"]["sha256"] for h in history
                },
                "outputs": outputs,
            }
            write_json(folder / "manifest.json", meta)
            manifests[str(m)] = checksum(folder / "manifest.json")
            reports.append(summary)
            print(
                f"[{i}/{len(months)}] {m} · {len(ids):,}곳 · {len(pairs):,}개 연결",
                flush=True,
            )
        totals = pd.concat(reports, ignore_index=True)
        totals.to_csv(work / "summary.csv", index=False, encoding="utf-8-sig")
        for m in required:
            name = f"{m}.parquet"
            if (
                checksum(roots[m] / name) != hm["outputs"][name]["sha256"]
                or checksum(trips / name) != tm["outputs"][str(m)]["sha256"]
            ):
                raise ValueError(f"{m} 처리 중 입력 변경")
        write_json(
            work / "manifest.json",
            {
                **info,
                "months": manifests,
                "summary_sha256": checksum(work / "summary.csv"),
                "links": int(totals.links.sum()),
            },
        )
        work.rename(output)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hourly", type=Path, nargs="+", required=True)
    parser.add_argument("--trips", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-month", type=parse_month, dest="start", required=True)
    parser.add_argument("--to-month", type=parse_month, dest="end", required=True)
    run(**vars(parser.parse_args()))
