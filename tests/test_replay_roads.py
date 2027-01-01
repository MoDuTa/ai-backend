import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.simulation.road_routes import latest_road_day, replay_roads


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
