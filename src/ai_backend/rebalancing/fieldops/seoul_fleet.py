"""서울 독립 실험용 가상 배송 거점과 날짜별 담당표 생성. 기본 실행은 검산만 한다."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import pandas as pd

from ai_backend.features.registry import STATION_CAPACITY, STATION_SNAPSHOTS
from ai_backend.storage.inputs import input_path

from ..adapters.seoul import publication_days, select_basis
from ..engine.budget import _publish_once
from .routing_settings import RoutingSettings
from .supply import SEOUL_CENTERS

# 2024-06 기준판의 대여소 번호와 이름 일부. 실제 차량 출입구나 관할을 뜻하지 않는다.
ANCHORS = {
    "이수": ("2230", "이수역"),
    "천호": ("1009", "천호역"),
    "학여울": ("4930", "학여울역"),
    "영남": ("5858", "영등포역"),
    "개화": ("1200", "개화광역환승센터"),
    "천왕": ("1977", "천왕역"),
    "상암": ("420", "상암센터"),
    "훈련원": ("387", "훈련원공원"),
    "세종로": ("309", "광화문역"),
    "중랑": ("1473", "중랑역"),
    "도봉": ("1735", "도봉역"),
}
SOUTH = frozenset(
    [
        "강남구",
        "강동구",
        "강서구",
        "관악구",
        "구로구",
        "금천구",
        "동작구",
        "서초구",
        "송파구",
        "양천구",
        "영등포구",
    ]
)
NORTH = frozenset(
    [
        "강북구",
        "광진구",
        "노원구",
        "도봉구",
        "동대문구",
        "마포구",
        "서대문구",
        "성동구",
        "성북구",
        "용산구",
        "은평구",
        "종로구",
        "중구",
        "중랑구",
    ]
)
START = date(2025, 1, 1)
END = date(2026, 1, 1)


def _office(district):
    if district in SOUTH:
        return SEOUL_CENTERS[:6]
    if district in NORTH:
        return SEOUL_CENTERS[6:]
    raise ValueError(f"서울 자치구 확인 필요: {district}")


def _point(row):
    lat, lon = float(row.latitude), float(row.longitude)
    if not (37 < lat < 38 and 126 < lon < 128):
        raise ValueError(f"서울 대여소 좌표 확인 필요: {row.station_no}")
    return lat, lon


def _anchors(base):
    depots = {}
    for center, (key, name) in ANCHORS.items():
        if key not in base.index or name not in str(base.loc[key].station_name):
            raise ValueError(f"{center} 가상 거점의 2024-06 대여소 {key} 확인 필요")
        row = base.loc[key]
        if center not in _office(row.district):
            raise ValueError(f"{center} 가상 거점의 관리소 확인 필요")
        depots[center] = _point(row)
    return depots


def assign(points, depots):
    """자치구로 관리소를 정하고, 직선거리가 같으면 인력표 순서를 유지한다."""
    distance = RoutingSettings().straight_distance
    mapping = {}
    active = set()
    for row in points.itertuples():
        position = _point(row)
        center = min(_office(row.district), key=lambda c: distance(position, depots[c]))
        mapping[row.Index] = center
        if pd.notna(row.capacity) and row.capacity > 0 and row.capacity % 1 == 0:
            active.add(center)
    if active != set(SEOUL_CENTERS):
        raise ValueError(
            f"운영 대여소가 없는 센터: {sorted(set(SEOUL_CENTERS) - active)}"
        )
    return mapping


def build_manifest(stations, capacities):
    """현행 서울 실험 연도만 생성한다. 미래 기준판을 과거에 소급하지 않는다."""
    month, base = select_basis(stations, capacities, START)
    if month != "2024-06":
        raise ValueError("2025년 첫 유효 기준판은 2024-06이어야 합니다.")
    depots = _anchors(base)
    changes = {day for day in publication_days(stations).values() if START < day < END}
    versions = []
    for start, end in pairwise(sorted({START, *changes, END})):
        month, points = select_basis(stations, capacities, start)
        versions.append(
            {
                "valid_from": str(start),
                "valid_until": str(end - timedelta(days=1)),
                "source": f"sim-seoul-v1:anchors=2024-06;district-nearest={month}",
                "simulated": True,
                "depots": depots,
                "station_centers": assign(points, depots),
            }
        )
    return {"region": "seoul", "versions": versions}


def prepare(drive: Path, *, publish=False):
    manifest = build_manifest(
        *(
            pd.read_csv(input_path(drive, key), dtype=str)
            for key in (STATION_SNAPSHOTS, STATION_CAPACITY)
        )
    )
    payload = json.dumps(
        manifest, sort_keys=True, ensure_ascii=False, indent=2
    ).encode()
    path = drive / "config/rebalancing/seoul/historical-2025/fleet.json"
    if publish:
        if not path.resolve().is_relative_to(drive.resolve()):
            raise ValueError("Drive 밖의 차량 기준판 경로입니다.")
        path.parent.mkdir(parents=True, exist_ok=True)
        _publish_once(path, payload, label="차량 기준표")
    return manifest, hashlib.sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    manifest, digest = prepare(args.drive, publish=args.publish)
    for version in manifest["versions"]:
        counts = Counter(version["station_centers"].values())
        print(
            version["valid_from"],
            version["valid_until"],
            sum(counts.values()),
            {key: counts[key] for key in SEOUL_CENTERS},
        )
    print("게시 확인" if args.publish else "모의 검산", digest)


if __name__ == "__main__":
    main()
