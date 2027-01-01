"""Connect local OSRM caches to matching historical Seoul replay data."""

import json
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq


def latest_road_day(cache: Path) -> date | None:
    root = cache.with_name("osrm-seoul-benchmark")
    for path in sorted(root.glob("seoul-bike-????-??-??.parquet"), reverse=True):
        if path.with_name(path.stem + "-pairs.json").is_file():
            try:
                return date.fromisoformat(path.stem.removeprefix("seoul-bike-"))
            except ValueError:
                continue
    return None


def replay_roads(cache: Path, day: date, snapshot_day: date | None, stations, trips):
    root = cache.with_name("osrm-seoul-benchmark")
    base = root / f"seoul-bike-{day.isoformat()}"
    paths = base.with_suffix(".parquet")
    pairs = base.with_name(base.name + "-pairs.json")
    if not paths.is_file() or not pairs.is_file():
        return {}
    source = json.loads(pairs.read_text(encoding="utf-8"))
    if (
        source["date"] != day.isoformat()
        or snapshot_day is not None
        and source["station_snapshot"] != snapshot_day.isoformat()
    ):
        return {"road_warning": "도로망 캐시와 재생일 또는 대여소 기준판이 다릅니다."}

    size = len(stations)
    locations = {
        int(key): (i, f"{lon:.7f},{lat:.7f}")
        for i, (key, _name, lat, lon, *_rest) in enumerate(stations)
        if str(key).isascii() and str(key).isdigit()
    }
    coordinates = {key: point for key, (_, point) in locations.items()}
    permitted = {
        (row["origin"], row["destination"])
        for row in source["pairs"]
        if row["coordinates"]
        == (f"{coordinates.get(row['origin'])};{coordinates.get(row['destination'])}")
    }
    storage = pq.read_table(paths, columns=["origin", "destination", "polyline6"])
    moving = [
        origin * size + end
        for start, stop, origin, end, *leg in trips
        if stop > start
        and origin != end
        and (not leg or leg[0] not in ("walk", "detour"))
    ]
    used = set(moving)
    routes = {}
    for row in storage.to_pylist():
        origin, end = row["origin"], row["destination"]
        if (origin, end) in permitted:
            key = locations[origin][0] * size + locations[end][0]
            if key in used and row["polyline6"]:
                routes[key] = row["polyline6"]
    if not routes:
        return {"road_warning": "대여소 좌표와 일치하는 도로망 경로가 없습니다."}

    covered = sum(key in routes for key in moving)
    return {
        "road_routes": list(routes.items()),
        "road_covered": covered,
        "road_uncached": len(moving) - covered,
    }
