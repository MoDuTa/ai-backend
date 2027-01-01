import hashlib
import io
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.simulation.road_routes import (
    DRIVE_ROADS,
    attach_cached_roads,
    latest_road_day,
    replay_roads,
)

FORWARD = "_eyofA_{mfqF_t`B?_t`B_ibE"
REVERSE = "_o|ufA_eqlqF~hbE~hbE"


@pytest.mark.parametrize(
    ("reverse", "expected_routes", "uncached"),
    [
        (REVERSE, [(1, FORWARD), (3, REVERSE)], 1),
        ("_", [(1, FORWARD)], 2),
    ],
    ids=["both-valid", "truncated-reverse"],
)
def test_replay_roads_match_directed_station_pairs_and_coordinates(
    tmp_path, reverse, expected_routes, uncached
):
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
                "polyline6": [FORWARD, reverse, FORWARD],
            }
        ),
        base.with_suffix(".parquet"),
    )
    trips = [[0, 60, 0, 1], [10, 60, 1, 0], [20, 60, 1, 2], [30, 60, 2, 2]]

    assert latest_road_day(cache) == day
    assert replay_roads(cache, day, snapshot, points, trips) == {
        "road_routes": expected_routes,
        "road_covered": len(expected_routes),
        "road_uncached": uncached,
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
                "origin": ["102", "101", "101", "102"],
                "destination": ["101", "102", "102", "103"],
                "coordinates": [
                    "127.1000000,37.6000000;127.0000000,37.5000000",
                    "127.0000000,37.5000000;127.2000000,37.6000000",
                    "127.0000000,37.5000000;127.1000000,37.6000000",
                    "127.1000000,37.6000000;127.2000000,37.7000000",
                ],
                "geometry": [REVERSE, FORWARD, "_", "??"],
            }
        ),
        buffer,
    )
    raw = buffer.getvalue()
    valid = shared / f"routes-{hashlib.sha256(raw).hexdigest()}.parquet"
    valid.write_bytes(raw)
    invalid = shared / f"routes-{'0' * 64}.parquet"
    invalid.write_bytes(raw)
    stations = [
        [101, "a", 37.5, 127.0],
        [102, "b", 37.6, 127.1],
        [103, "c", 37.7, 127.2],
    ]
    left = {
        "stations": stations,
        "trips": [[0, 50, 0, 1, "ride"], [10, 50, 1, 0, "rerouted"], [20, 80, 1, 2]],
        "road_routes": [(1, FORWARD)],
    }
    right = {"stations": stations, "trips": [[10, 50, 0, 1, "ride"]]}
    cache = tmp_path / "cache"
    attach_cached_roads(cache, drive, (left, right))
    assert dict(left["road_routes"]) == {1: FORWARD, 3: REVERSE}
    assert left["road_covered"] == 2 and left["road_uncached"] == 1
    assert "road_routes" not in right
    assert sorted(shared.iterdir()) == sorted([valid, invalid])
    assert not cache.exists()


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js renders the replay geometry test"
)
def test_browser_reuses_straight_fallback_after_a_late_invalid_route():
    renderer = Path(__file__).resolve().parents[1] / "src/ai_backend/ui/replay_roads.js"
    result = subprocess.run(
        [
            "node",
            "-e",
            r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const createRoadReplay = vm.runInNewContext(
  fs.readFileSync(process.argv[1], 'utf8') + '\ncreateRoadReplay',
  { L: { DomUtil: { create: () => ({ getContext: () => ({}) }) } }, window: {} }
);
const [forward, reverse] = JSON.parse(process.argv[2]);
const map = {
  project([lat, lon]) {
    return {
      x: lat, y: lon,
      distanceTo(other) { return Math.hypot(lat - other.x, lon - other.y); },
    };
  },
};
const locations = [[37.5, 127], [37.6, 127.1], [37.7, 127.2]];
const fallbackLabel = {textContent: ''};
const routes = [[1, forward], [5, '_'], [3, reverse], [6, '_oov}D_{mfqFAA']];
const replay = createRoadReplay(map, routes, locations, null, [], fallbackLabel);
const validShape = replay.geometry(0, 1);
assert.equal(validShape.path.length, 3);
assert.equal(validShape.cacheFailed, false);
assert.equal(replay.geometry(0, 2).cacheFailed, false);
assert.equal(fallbackLabel.textContent, '');

// This route is first requested after a valid ride has already been rendered.
const fallback = replay.geometry(1, 2);
assert.equal(fallback.cacheFailed, true);
assert.equal(fallback.path.length, 2);
assert.equal(fallback.path[0].x, locations[1][0]);
assert.equal(fallback.path[1].y, locations[2][1]);
assert.ok(replay.at(fallback, 0.5).x > locations[1][0]);
assert.strictEqual(replay.geometry(1, 2), fallback);
assert.strictEqual(replay.geometry(0, 1), validShape);
assert.ok(replay.geometry(1, 0).length > 0);

const firstTrip = [20, 60, 1, 2];
replay.noteFallback(firstTrip);
replay.noteFallback(firstTrip);
assert.equal(fallbackLabel.textContent, '재생 중 캐시 오류로 직선 대체 1건');
replay.noteFallback([80, 120, 1, 2]);
assert.match(fallbackLabel.textContent, /2건$/);

// This string is structurally valid, but its first latitude is 100 degrees.
assert.equal(replay.geometry(2, 0).cacheFailed, true);
replay.noteFallback([140, 180, 2, 0]);
assert.match(fallbackLabel.textContent, /3건$/);

const otherLabel = {textContent: ''};
const otherReplay = createRoadReplay(map, routes, locations, null, [], otherLabel);
assert.equal(otherReplay.geometry(1, 2).cacheFailed, true);
otherReplay.noteFallback(firstTrip);
assert.match(otherLabel.textContent, /1건$/);
assert.match(fallbackLabel.textContent, /3건$/);
""",
            str(renderer),
            json.dumps([FORWARD, REVERSE]),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
