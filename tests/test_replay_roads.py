import hashlib
import io
import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.simulation.road_routes import (
    DRIVE_ROADS,
    attach_cached_roads,
    latest_road_day,
    replay_roads,
)


def test_replay_roads_match_directed_station_pairs_and_coordinates(tmp_path):
    cache = tmp_path / "simulation_cache"
    root = tmp_path / "osrm-seoul-benchmark"
    root.mkdir()
    day = date(2025, 9, 24)
    snapshot = date(2025, 6, 1)
    base = root / f"seoul-bike-{day}"
    points = [
        [101, "a", 37.5, 127.0],
        ["102", "b", 37.6, 127.1],
        [103, "c", 37.7, 127.2],
    ]
    manifest = {
        "date": str(day),
        "station_snapshot": str(snapshot),
        "pairs": [
            {
                "origin": 101,
                "destination": 102,
                "coordinates": "127.0000000,37.5000000;127.1000000,37.6000000",
            },
            {
                "origin": 102,
                "destination": 101,
                "coordinates": "127.1000000,37.6000000;127.0000000,37.5000000",
            },
            {
                "origin": 102,
                "destination": 103,
                "coordinates": "127.1000000,37.6000000;127.2500000,37.7000000",
            },
        ],
    }
    base.with_name(base.name + "-pairs.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    pq.write_table(
        pa.table(
            {
                "origin": [101, 102, 102],
                "destination": [102, 101, 103],
                "polyline6": ["forward", "reverse", "relocated"],
            }
        ),
        base.with_suffix(".parquet"),
    )
    trips = [[0, 60, 0, 1], [10, 60, 1, 0], [20, 60, 1, 2], [30, 60, 2, 2]]

    assert latest_road_day(cache) == day
    assert replay_roads(cache, day, snapshot, points, trips) == {
        "road_routes": [(1, "forward"), (3, "reverse")],
        "road_covered": 2,
        "road_uncached": 1,
    }
    assert "road_warning" in replay_roads(cache, day, date(2025, 7, 1), points, trips)
    assert replay_roads(cache, date(2025, 9, 25), snapshot, points, trips) == {}


@pytest.mark.parametrize("invalid", ["json", "parquet", "schema"])
def test_broken_daily_cache_returns_straight_path_warning(tmp_path, invalid):
    cache = tmp_path / "simulation_cache"
    root = tmp_path / "osrm-seoul-benchmark"
    root.mkdir()
    day = date(2025, 9, 24)
    path = root / f"seoul-bike-{day}.parquet"
    pairs = path.with_name(f"{path.stem}-pairs.json")
    pair = {
        "origin": 1,
        "destination": 2,
        "coordinates": "127.0000000,37.5000000;127.1000000,37.6000000",
    }
    manifest = {"date": str(day), "pairs": [pair if invalid != "schema" else {}]}
    pairs.write_text(
        "{" if invalid == "json" else json.dumps(manifest), encoding="utf-8"
    )
    path.write_bytes(b"")

    result = replay_roads(
        cache,
        day,
        None,
        [[1, "a", 37.5, 127.0], [2, "b", 37.6, 127.1]],
        [[0, 60, 0, 1]],
    )

    assert "직선 경로" in result["road_warning"]
    assert "road_routes" not in result


def test_comparison_merges_existing_paths_without_writing_to_drive(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MODUTA_OSRM_REVISION", "test")
    drive = tmp_path / "drive"
    shared = drive / DRIVE_ROADS / "test"
    shared.mkdir(parents=True)
    buffer = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "origin": ["102", "101"],
                "destination": ["101", "102"],
                "coordinates": [
                    "127.1000000,37.6000000;127.0000000,37.5000000",
                    "127.0000000,37.5000000;127.2000000,37.6000000",
                ],
                "geometry": ["shared", "outdated-position"],
            }
        ),
        buffer,
    )
    raw = buffer.getvalue()
    valid = shared / f"routes-{hashlib.sha256(raw).hexdigest()}.parquet"
    valid.write_bytes(raw)
    invalid = shared / f"routes-{'0' * 64}.parquet"
    invalid.write_bytes(raw)
    stations = [[101, "a", 37.5, 127.0], [102, "b", 37.6, 127.1]]
    left = {
        "stations": stations,
        "trips": [[0, 50, 0, 1, "ride"], [10, 50, 1, 0, "rerouted"]],
        "road_routes": [(1, "existing")],
    }
    right = {"stations": stations, "trips": [[10, 50, 0, 1, "ride"]]}
    cache = tmp_path / "cache"
    attach_cached_roads(cache, drive, (left, right))
    assert dict(left["road_routes"]) == {1: "existing", 2: "shared"}
    assert left["road_covered"] == 2 and left["road_uncached"] == 0
    assert "road_routes" not in right
    assert sorted(shared.iterdir()) == sorted([valid, invalid])
    assert not cache.exists()
