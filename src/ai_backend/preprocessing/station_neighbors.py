"""서울 대여소 간 거리(SD) 기준판 및 월별 양방향 이동량(OD) 매핑 생성."""

import argparse
import json
import math
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.rental_10min import input_files, parse_month, publish
from ai_backend.preprocessing.station_od import od_neighbors, prepare_trips
from ai_backend.preprocessing.station_transit_map import (
    Snapshot,
    bike_snapshots,
    latest_snapshot,
    nearby_point_indices,
)
from ai_backend.scratch import scratch_root


def sd_neighbors(snapshot: Snapshot, radius_m: float, limit: int) -> pd.DataFrame:
    """자기 자신만 제외한다. 같은 좌표의 다른 번호는 거리 0m인 이웃이다."""
    points = snapshot.points
    left, right, distance = nearby_point_indices(points, points, radius_m)
    ids = points.station_no.to_numpy()
    frame = pd.DataFrame(
        {
            "station_no": ids[left],
            "neighbor_station_no": ids[right],
            "distance_m": distance,
        }
    )
    frame = frame[frame.station_no != frame.neighbor_station_no].copy()
    # 거리 동률은 숫자 대여소 번호 순으로 고정한다.
    frame["number"] = frame.neighbor_station_no.astype("int64")
    frame = frame.sort_values(["station_no", "distance_m", "number"])
    frame["rank"] = frame.groupby("station_no").cumcount() + 1
    frame["is_default"] = (frame.distance_m <= 1000) & (frame["rank"] <= 10)
    return (
        frame.loc[frame["rank"] <= limit].drop(columns="number").reset_index(drop=True)
    )


def save_map(frame: pd.DataFrame, snapshot: Snapshot, path: Path) -> dict:
    """이웃이 없는 대여소도 월별 품질 집계에 포함한다."""
    frame["snapshot_month"] = snapshot.basis_date.strftime("%Y-%m")
    frame["available_from"] = snapshot.available_from
    if frame.duplicated(["station_no", "neighbor_station_no"]).any():
        raise ValueError(f"{path.name}: 이웃 중복")
    if frame.station_no.eq(frame.neighbor_station_no).any():
        raise ValueError(f"{path.name}: 자기 자신과의 연결")
    frame.to_parquet(path, compression="zstd", index=False)
    defaults = frame[frame.is_default]
    print(f"{path.name} 후보 {len(frame):,}건 · 기본 {len(defaults):,}건", flush=True)
    return {
        "sha256": checksum(path),
        "snapshot_month": snapshot.basis_date.strftime("%Y-%m"),
        "available_from": snapshot.available_from.isoformat(),
        "rows": len(frame),
        "station_count": len(snapshot.points),
        "mapped_stations": int(frame.station_no.nunique()),
        "default_rows": len(defaults),
        "default_stations": int(defaults.station_no.nunique()),
    }


def build_sd(snapshots, start, end, work, radius_m, limit):
    # 1월 1일에 적용되던 이전 기준판도 포함하고, 게시 당일에는 교체하지 않는다.
    dates = {start} | {
        s.available_from for s in snapshots if start < s.available_from <= end
    }
    outputs = {}
    for day in sorted(dates):
        snapshot = latest_snapshot(snapshots, day)
        if snapshot is None:
            raise ValueError(f"{day}에 유효한 대여소 기준판이 없습니다.")
        path = work / snapshot.basis_date.strftime("%Y-%m.parquet")
        if path.name in outputs:
            continue
        frame = sd_neighbors(snapshot, radius_m, limit)
        outputs[path.name] = save_map(frame, snapshot, path)
    return {"radius_m": radius_m, "default_radius_m": 1000, "outputs": outputs}


def history_windows(first, last, history_start, history_months):
    """적용 월은 제외한다. 이력 시작 전인 월과 첫 달은 빈 목록이 된다."""
    windows = {}
    for month in pd.period_range(first, last, freq="M"):
        begin = max(pd.Period(history_start, freq="M"), month - history_months)
        windows[str(month)] = [
            str(m) for m in pd.period_range(begin, month - 1, freq="M")
        ]
    return windows


def build_od(snapshots, windows, trips, work, limit):
    outputs = {}
    with duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": duckdb_memory_limit(),
            "preserve_insertion_order": False,
            "temp_directory": str(work / "spill"),
        }
    ) as db:
        for month, history in windows.items():
            if not history:
                continue
            cutoff = date.fromisoformat(f"{month}-01")
            snapshot = latest_snapshot(snapshots, cutoff)
            if snapshot is None:
                raise ValueError(f"{month}: 월초에 유효한 기준판이 없습니다.")
            sources = [trips[m][0] for m in history]
            frame = od_neighbors(db, sources, snapshot, cutoff, limit)
            frame["apply_month"] = month
            frame["history_start"] = history[0]
            frame["history_end"] = history[-1]
            path = work / f"{month}.parquet"
            outputs[path.name] = {
                **save_map(frame, snapshot, path),
                "history_start": history[0],
                "history_end": history[-1],
                "history_months": len(history),
            }
    return {
        "inputs": {month: trips[month][1] for month in sorted(trips)},
        "no_history": [month for month, history in windows.items() if not history],
        "outputs": outputs,
    }


def run(args):
    first = date.fromisoformat(f"{args.from_month}-01")
    last = pd.Period(args.to_month, freq="M").end_time.date()
    if (
        first > last
        or args.limit < 10
        or not math.isfinite(args.radius_m)
        or args.radius_m < 1000
    ):
        raise ValueError("대상 기간, 후보 수(10 이상), 거리(1,000m 이상)를 확인하세요.")
    digest = checksum(args.stations)
    snapshots = bike_snapshots(args.stations, last)
    output = args.output_dir / args.method
    if not (output / PENDING).exists() and (
        (output / "manifest.json").exists() and not args.overwrite
    ):
        raise FileExistsError(f"기존 매핑이 있습니다: {output}")
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        work = Path(tmp)
        if args.method == "sd":
            report = build_sd(snapshots, first, last, work, args.radius_m, args.limit)
        else:
            if not args.trips:
                raise ValueError("OD 생성에는 --trips로 대여 원본을 지정하세요.")
            windows = history_windows(
                args.from_month, args.to_month, args.history_start, args.history_months
            )
            months = {m for history in windows.values() for m in history}
            trips = prepare_trips(input_files(args.trips), months, args.cache_dir)
            report = build_od(snapshots, windows, trips, work, args.limit)
            report["history_months"] = args.history_months
        if checksum(args.stations) != digest:
            raise ValueError("처리 중 대여소 기준판이 변경됐습니다.")
        report.update(
            region="seoul",
            method=args.method,
            limit=args.limit,
            default_limit=10,
            from_month=args.from_month,
            to_month=args.to_month,
            stations_file=args.stations.name,
            stations_sha256=digest,
            timezone="Asia/Seoul",
        )
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            args.overwrite,
            lock_name=".station_neighbors.lock",
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sd", "od"))
    parser.add_argument("--stations", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="sd와 od를 저장할 mappings 폴더"
    )
    parser.add_argument("--from-month", type=parse_month, required=True)
    parser.add_argument("--to-month", type=parse_month, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--radius-m", type=float, default=2000)
    parser.add_argument("--trips", type=Path, nargs="+")
    parser.add_argument("--history-start", type=parse_month, default="2022-01")
    parser.add_argument(
        "--history-months", type=int, choices=(3, 6, 12, 24), default=12
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/seoul_neighbors/cache")
    )
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
