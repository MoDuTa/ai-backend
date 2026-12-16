"""타슈 월별 대여소 위치에서 NASA SRTMGL1 V003 고도(m)를 추출한다."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.seoul_srtm import KEYS, build_region

STATIONS = Path("processed/bike/station_basics/monthly/monthly.parquet")
STATION_META = STATIONS.parent.parent / "manifest.json"
OUTPUT = Path("processed/bike/station_elevation/srtm")
TILES = {127: "N36E127"}


def station_points(path: Path) -> pd.DataFrame:
    """기준월과 ST 번호를 보존한다. 위치가 없는 달에 다른 달의 위치를 빌리지 않는다."""
    info = json.loads((path.parent.parent / "manifest.json").read_text("utf-8"))
    source = info.get("outputs", {}).get("monthly/monthly.parquet", {})
    if info.get("region") != "daejeon" or source.get("sha256") != checksum(path):
        raise ValueError("타슈 대여소 기준판의 지역 또는 체크섬이 다릅니다.")
    points = pd.read_parquet(
        path,
        columns=[
            *KEYS,
            "month_end_exclusive_kst",
            "latitude",
            "longitude",
            "excluded_from_trips",
        ],
    )
    if (
        points.empty
        or len(points) != source.get("rows")
        or points[KEYS].isna().any().any()
        or not points.station_no.str.fullmatch(r"ST[0-9]+").all()
        or points.duplicated(KEYS).any()
    ):
        raise ValueError(
            "타슈 기준판의 행 수 또는 대여소·월 키 누락과 중복을 확인하세요."
        )

    # 해당 월의 이동 이력으로 정한 위치는 다음 달 1일 00:00 KST부터 적용한다.
    start = pd.to_datetime(points.snapshot_month, format="%Y-%m")
    cutoff = start + pd.offsets.MonthBegin(1)
    if not points.pop("month_end_exclusive_kst").eq(cutoff).all():
        raise ValueError("기준월의 마감 시각이 다음 달 시작과 일치하지 않습니다.")
    points.insert(1, "available_from", cutoff.dt.date)
    for column in ("latitude", "longitude"):
        points[column] = pd.to_numeric(points[column], errors="coerce").astype(float)
    return points


def build(region_root: Path) -> dict:
    return build_region(
        region_root,
        region="daejeon",
        stations=STATIONS,
        output=OUTPUT,
        tiles=TILES,
        load_points=station_points,
        availability="first day of next month, KST (historical release time unverified)",
        extra_inputs=(STATION_META,),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True, help="bike-ai 루트")
    report = build(parser.parse_args().drive_root / "regions/daejeon")
    print(json.dumps(report, ensure_ascii=False, indent=2))
