"""Connect local OSRM caches to matching historical Seoul replay data."""

import hashlib
import io
import json
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from ai_backend.storage.filesystem import FileStore

DEFAULT_GRAPH = "seoul-bike-20261226-a2c53a0b-osrm26.11"
DRIVE_ROADS = Path("experiments/reinforcement/seoul/road_routes")
BATCH = re.compile(r"(?:seed|routes)-([0-9a-f]{64})\.parquet")
# Each latitude/longitude pair has two terminated values. Keep the format
# check cheap here; the renderer also checks the decoded coordinates.
POLYLINE6_PAIRS = re.compile(r"(?:[_-~]{0,5}[?-^][_-~]{0,5}[?-^]){2,}")


def _is_encoded_route(value):
    return isinstance(value, str) and POLYLINE6_PAIRS.fullmatch(value) is not None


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

    size = len(stations)
    locations = {
        int(key): (i, f"{lon:.7f},{lat:.7f}")
        for i, (key, _name, lat, lon, *_rest) in enumerate(stations)
        if str(key).isascii() and str(key).isdigit()
    }
    coordinates = {key: point for key, (_, point) in locations.items()}
    try:
        if not paths.is_file() or not pairs.is_file():
            return {}
        source = json.loads(pairs.read_text(encoding="utf-8"))
        if (
            source["date"] != day.isoformat()
            or snapshot_day is not None
            and source["station_snapshot"] != snapshot_day.isoformat()
        ):
            return {
                "road_warning": "도로망 캐시와 재생일 또는 대여소 기준판이 다릅니다."
            }
        permitted = {
            (row["origin"], row["destination"])
            for row in source["pairs"]
            if row["origin"] in coordinates
            and row["destination"] in coordinates
            and row["coordinates"]
            == f"{coordinates[row['origin']]};{coordinates[row['destination']]}"
        }
        rows = pq.read_table(
            paths, columns=["origin", "destination", "polyline6"]
        ).to_pylist()
    except (OSError, ValueError, TypeError, KeyError):
        return {"road_warning": "도로망 캐시를 읽지 못해 직선 경로로 재생합니다."}
    moving = [
        origin * size + end
        for start, stop, origin, end, *leg in trips
        if stop > start
        and origin != end
        and (not leg or leg[0] not in ("walk", "detour"))
    ]
    used = set(moving)
    routes = {}
    for row in rows:
        origin, end = row["origin"], row["destination"]
        if not isinstance(origin, int) or not isinstance(end, int):
            continue
        if (origin, end) in permitted:
            key = locations[origin][0] * size + locations[end][0]
            if key in used and _is_encoded_route(row["polyline6"]):
                routes[key] = row["polyline6"]
    if not routes:
        return {
            "road_warning": "사용 가능한 도로망 경로가 없어 직선 경로로 재생합니다."
        }

    covered = sum(key in routes for key in moving)
    return {
        "road_routes": list(routes.items()),
        "road_covered": covered,
        "road_uncached": len(moving) - covered,
    }


def _moving_pairs(view):
    stations = view["stations"]
    points = [(str(key), f"{lon:.7f},{lat:.7f}") for key, _, lat, lon, *_ in stations]
    counts = Counter(
        (a, b)
        for start, stop, a, b, *leg in view["trips"]
        if stop > start and a != b and (not leg or leg[0] not in ("walk", "detour"))
    )
    return {
        a * len(stations) + b: (
            (points[a][0], points[b][0], f"{points[a][1]};{points[b][1]}"),
            count,
        )
        for (a, b), count in counts.items()
    }


def attach_cached_roads(cache: Path, drive: Path | None, views):
    """재생에 필요한 경로만 현재 도로망 판본에서 읽는다."""
    version = os.getenv("MODUTA_OSRM_REVISION", DEFAULT_GRAPH)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", version):
        return
    pairs = [_moving_pairs(view) for view in views]
    needed = {key for mapping in pairs for key, _ in mapping.values()}
    if not needed:
        return
    locations = [(cache, Path("shared_roads") / version)]
    if drive is not None:
        locations.append((drive, DRIVE_ROADS / version))
    seen = set()
    cached = {}
    for root, relative in locations:
        try:
            folder = FileStore(root).child(relative)
            entries = list(folder.glob("*.parquet"))
        except (OSError, ValueError):
            continue
        store = FileStore(folder)
        for entry in entries:
            match = BATCH.fullmatch(entry.name)
            if match is None or entry.name in seen:
                continue
            try:
                raw = store.child(entry.name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != match[1]:
                    continue
                rows = pq.read_table(
                    io.BytesIO(raw),
                    columns=["origin", "destination", "coordinates", "geometry"],
                ).to_pylist()
            except (OSError, ValueError, KeyError):
                continue
            seen.add(entry.name)
            for row in rows:
                key = row["origin"], row["destination"], row["coordinates"]
                if key in needed and _is_encoded_route(row["geometry"]):
                    cached[key] = row["geometry"]
        if needed <= cached.keys():
            break
    for view, mapping in zip(views, pairs, strict=True):
        updates = {
            index: cached[key] for index, (key, _) in mapping.items() if key in cached
        }
        if updates:
            routes = dict(view.get("road_routes", ()))
            routes.update(updates)
            covered = sum(
                count for index, (_, count) in mapping.items() if index in routes
            )
            view.update(
                road_routes=list(routes.items()),
                road_covered=covered,
                road_uncached=sum(count for _, count in mapping.values()) - covered,
            )
