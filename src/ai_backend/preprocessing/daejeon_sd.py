"""타슈 직전 월의 대여소 좌표로 적용 월별 거리 이웃(SD)을 만든다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_stations import KEY, check_ids
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.preprocessing.station_transit_map import (
    EARTH_RADIUS_M,
    nearby_point_indices,
)
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.scratch import scratch_root

RADIUS_M, LIMIT = 2000, 20
DEFAULT_RADIUS_M, DEFAULT_LIMIT = 1000, 10


def distance_map(snapshot: pd.DataFrame, month: pd.Period) -> tuple[pd.DataFrame, dict]:
    """한 달의 후보와 기본 이웃을 구하고, 이웃이 없는 이유를 구분한다."""
    check_ids(snapshot, KEY)
    # 월 전체 거래에서 좌표를 추정하므로 당월 자료는 당월에 사용할 수 없다.
    if (
        not (
            snapshot.snapshot_month.eq(str(month - 1))
            & snapshot.month_end_exclusive_kst.eq(month.start_time)
        )
        .fillna(False)
        .all()
    ):
        raise ValueError(f"{month}: 직전 기준 월과 마감 시각을 확인하세요.")
    if snapshot[["excluded_from_trips", "has_location"]].isna().any().any():
        raise ValueError(f"{month}: 제외 여부 또는 위치 확인 여부 누락")
    internal = snapshot.station_no.isin(INTERNAL)
    if not internal.eq(snapshot.excluded_from_trips).all():
        raise ValueError(f"{month}: 내부 대여소 제외 기준 불일치")
    eligible = snapshot.loc[~internal]
    points = eligible.loc[eligible.has_location]
    valid = points.latitude.between(33, 39) & points.longitude.between(124, 132)
    if not valid.fillna(False).all():
        raise ValueError(f"{month}: 대여소 좌표 오류")

    # 서울과 같은 Haversine 거리 계산을 사용하되 타슈 ID는 문자열로 유지한다.
    left, right, distance = nearby_point_indices(points, points, RADIUS_M)
    ids = points.station_no.to_numpy()
    edges = pd.DataFrame(
        {
            "station_no": pd.array(ids[left], dtype="string"),
            "neighbor_station_no": pd.array(ids[right], dtype="string"),
            "distance_m": distance,
        }
    )
    # 같은 위치의 다른 대여소는 유지한다. 거리 동률은 ID로 정렬한다.
    edges = edges.loc[edges.station_no != edges.neighbor_station_no].sort_values(
        ["station_no", "distance_m", "neighbor_station_no"]
    )
    edges["rank"] = edges.groupby("station_no").cumcount() + 1
    edges = edges.loc[edges["rank"] <= LIMIT].copy()
    edges["is_default"] = (edges.distance_m <= DEFAULT_RADIUS_M) & (
        edges["rank"] <= DEFAULT_LIMIT
    )
    edges.insert(0, "snapshot_month", str(month - 1))
    edges.insert(0, "apply_month", str(month))
    defaults = edges.loc[edges.is_default]
    return edges, {
        "snapshot_month": str(month - 1),
        "cutoff_exclusive_kst": month.start_time.isoformat(),
        "excluded_count": int(internal.sum()),
        "missing_location_ids": sorted(
            eligible.loc[~eligible.has_location, "station_no"]
        ),
        "station_count": len(points),
        "rows": len(edges),
        "mapped_stations": edges.station_no.nunique(),
        "no_candidate_ids": sorted(set(ids) - set(edges.station_no)),
        "default_rows": len(defaults),
        "default_stations": defaults.station_no.nunique(),
        "no_default_ids": sorted(set(ids) - set(defaults.station_no)),
    }


def run(stations: Path, output: Path, from_month: str, to_month: str) -> dict:
    """월별 기준정보의 해시와 범위를 검사한 뒤 완성된 파일만 게시한다."""
    source = stations / "monthly/monthly.parquet"
    info = json.loads((stations / "manifest.json").read_text(encoding="utf-8"))
    digest = checksum(source)
    if (
        info["region"] != "daejeon"
        or digest != info["outputs"]["monthly/monthly.parquet"]["sha256"]
    ):
        raise ValueError("대전 대여소 기준정보와 manifest의 해시를 확인하세요.")
    first, last = info["range"]
    if not first <= from_month <= to_month <= last:
        raise ValueError(f"적용 월은 {first}~{last} 범위에서 지정하세요.")
    if not (output / PENDING).exists() and (
        (output / "manifest.json").exists() or any(output.glob("*.parquet"))
    ):
        raise FileExistsError(
            f"기존 매핑이 있습니다. 새 출력 폴더를 지정하세요: {output}"
        )
    table = pd.read_parquet(
        source,
        columns=[
            *KEY,
            "month_end_exclusive_kst",
            "has_location",
            "excluded_from_trips",
            "latitude",
            "longitude",
        ],
    )
    report = {
        "region": "daejeon",
        "method": "sd",
        "timezone": "Asia/Seoul",
        "from_month": from_month,
        "to_month": to_month,
        "stations_sha256": digest,
        "script_sha256": checksum(Path(__file__)),
        "excluded_ids": sorted(INTERNAL),
        "point_in_time_verified": False,
        "note": "직전 월의 거래 기반 추정 좌표를 사용함. 원본의 당시 공개 시각은 미확인.",
        "earth_radius_m": EARTH_RADIUS_M,
        "radius_m": RADIUS_M,
        "limit": LIMIT,
        "default_radius_m": DEFAULT_RADIUS_M,
        "default_limit": DEFAULT_LIMIT,
        "no_history": [],
        "outputs": {},
    }
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        work = Path(tmp)
        for month in pd.period_range(from_month, to_month, freq="M"):
            if str(month) == first:
                report["no_history"].append(first)
                continue
            snapshot = table.loc[table.snapshot_month == str(month - 1)]
            if snapshot.empty:
                raise ValueError(f"{month}: 직전 월 기준정보 누락")
            frame, stats = distance_map(snapshot, month)
            path = work / f"{month}.parquet"
            frame.to_parquet(path, index=False, compression="zstd")
            report["outputs"][path.name] = {**stats, "sha256": checksum(path)}
            print(
                f"{month} 후보 {len(frame):,}건 · 기본 {stats['default_rows']:,}건",
                flush=True,
            )
        if checksum(source) != digest:
            raise ValueError("처리 중 대여소 기준정보가 변경되었습니다.")
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            False,
            lock_name=".daejeon_sd.lock",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stations", type=Path, required=True, help="station_basics 폴더"
    )
    parser.add_argument("--output", type=Path, required=True, help="새 SD 출력 폴더")
    parser.add_argument("--from-month", type=parse_month, required=True)
    parser.add_argument("--to-month", type=parse_month, required=True)
    run(**vars(parser.parse_args()))
