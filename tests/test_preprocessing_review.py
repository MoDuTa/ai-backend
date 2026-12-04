import csv
import subprocess
import sys
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pytest

from ai_backend.features.monthly_context import load_events
from ai_backend.preprocessing import station_event_map, station_transit_map
from ai_backend.preprocessing import transit_ridership_hourly as ridership
from ai_backend.preprocessing.inventory_hourly import (
    normalize_inventory,
    read_inventory,
)
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.rental_10min import SOURCE_COLUMNS, read_chunks


@pytest.fixture
def work_dir():
    with TemporaryDirectory(prefix="moduta-") as temp:
        yield Path(temp)


def test_csv_handles_duplicate_headers_and_corrupt_station_names():
    first, *others = SOURCE_COLUMNS
    for duplicate in (first, f" {first} "):
        source = BytesIO(",".join([first, duplicate, *others]).encode())
        with pytest.raises(ValueError, match=first):
            next(read_chunks(source, 10))
    source = BytesIO(b"2024-01-01,001,\xff,07,0\n")
    rows = normalize_inventory(next(read_inventory(source, 10)))
    assert rows[["station_no", "stock_count"]].values.tolist() == [["1", 0]]


def test_publication_lock_released_after_process_termination(work_dir):
    lock = work_dir / "publish.lock"
    script = """\
import sys
from pathlib import Path
from ai_backend.preprocessing.output_lock import output_lock

with output_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    sys.stdin.read()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(FileExistsError), output_lock(lock):
            pytest.fail("다른 프로세스가 보유한 잠금을 획득했습니다.")
    finally:
        process.kill()
        process.communicate(timeout=5)
    assert lock.is_file()
    with output_lock(lock):
        pass


def test_subway_requires_nonmissing_counts_in_requested_year(work_dir):
    source = work_dir / "subway.csv"
    output = work_dir / "subway.parquet"
    header = ["날짜", "역번호", "구분", *(f"{h:02}-{h + 1:02}시" for h in range(6, 24))]
    with source.open("w", encoding="cp949", newline="") as stream:
        csv.writer(stream).writerows(
            [
                header,
                ["2023-01-01", "001", "승차", *[1] * 18],
                ["2024-01-01", "001", "승차", *[""] * 18],
            ]
        )
    with duckdb.connect() as db:
        with pytest.raises(ValueError, match="2024년 유효한"):
            ridership.normalize_subway(db, source, 2024, output)
        assert not output.exists()
        ridership.normalize_subway(db, source, 2023, output)
        assert db.read_parquet(str(output)).count("*").fetchall() == [(18,)]


def test_empty_snapshot_replaces_old_transit_and_event_links(work_dir, monkeypatch):
    first, changed = date(2024, 1, 1), date(2024, 2, 1)
    bikes = [
        station_transit_map.Snapshot(
            day,
            day,
            None,
            pd.DataFrame(
                {"station_no": ["1"], "latitude": [latitude], "longitude": [127.0]}
            ),
        )
        for day, latitude in ((first, 37.0), (changed, 38.0))
    ]
    points = pd.DataFrame(
        {
            "transit_id": ["100"],
            "transit_name": ["정류장"],
            "latitude": [37.0],
            "longitude": [127.0],
        }
    )
    monkeypatch.setattr(station_transit_map, "bike_snapshots", lambda *_: bikes)
    monkeypatch.setattr(station_event_map, "bike_snapshots", lambda *_: bikes)
    monkeypatch.setattr(
        station_transit_map,
        "transit_snapshots",
        lambda *_: {
            "bus": [station_transit_map.Snapshot(first, first, None, points)],
            "subway": [],
        },
    )
    mapping = work_dir / "map.parquet"
    transit = work_dir / "transit.parquet"
    nearby = work_dir / "nearby.parquet"
    station_transit_map.build_map(2024, mapping, work_dir, 800, False).to_parquet(
        mapping
    )
    venues = points.rename(
        columns={"transit_id": "venue_id", "transit_name": "venue_name"}
    )
    events_map = work_dir / "events_map.parquet"
    station_event_map.map_stations(mapping, venues, 2024, 800).to_parquet(events_map)
    schedule = work_dir / "events.parquet"
    aggregate_month = ridership.aggregate_nearby_month

    def replace_map_during_aggregation(db, source, pinned, *args):
        if args[0] == first:
            mapping.write_bytes(b"new revision")
        assert pinned != mapping
        aggregate_month(db, source, pinned, *args)

    monkeypatch.setattr(
        ridership, "aggregate_nearby_month", replace_map_during_aggregation
    )
    with duckdb.connect() as db:
        db.sql(
            """SELECT t::TIMESTAMP AS hour_start_kst, '100' AS transit_id,
                      'bus' AS transit_type, 1 AS boardings, 2 AS alightings
               FROM (VALUES ('2024-01-01'), ('2024-02-01')) AS days(t)"""
        ).write_parquet(str(transit))
        with pytest.raises(ValueError, match="후보 범위"):
            ridership.aggregate_nearby(db, transit, mapping, 2024, 801, 500, nearby)
        ridership.aggregate_nearby(db, transit, mapping, 2024, 300, 500, nearby)
        assert db.read_parquet(str(nearby)).project("snapshot_date").fetchall() == [
            (first,)
        ]
        db.sql(
            """SELECT t::DATE AS event_date, t AS event_id, '100' AS venue_id
               FROM (VALUES ('2024-01-01'), ('2024-02-01')) AS days(t)"""
        ).write_parquet(str(schedule))
        load_events(db, (schedule, events_map), first, date(2024, 3, 1))
        assert db.execute("SELECT day, event_count FROM event_context").fetchall() == [
            (first, 1)
        ]
    assert station_event_map.event_key(
        {"문화포털상세URL": "https://["}, "공연", "장소", first, first
    ) == station_event_map.event_key(
        {"문화포털상세URL": ""}, "공연", "장소", first, first
    )


def test_retry_republishes_both_transit_outputs_after_partial_failure(
    work_dir, monkeypatch
):
    output = work_dir / "features"
    transit = output / "transit_hourly" / "2024.parquet"
    nearby = output / "station_transit_hourly" / "2024.parquet"
    for path in (transit, nearby):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old")
    monkeypatch.setattr(
        ridership, "normalize_year", lambda *args: args[-1].write_bytes(b"new")
    )
    monkeypatch.setattr(
        ridership, "aggregate_nearby", lambda *args: args[-1].write_bytes(b"new")
    )
    publish = ridership.publish

    def fail_nearby(source, target):
        if target == nearby:
            raise OSError("interrupted")
        publish(source, target)

    args = [
        "transit",
        "--year",
        "2024",
        "--transit-root",
        str(work_dir),
        "--output-dir",
        str(output),
        "--station-map",
        str(work_dir / "map.parquet"),
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--overwrite"])
    monkeypatch.setattr(ridership, "publish", fail_nearby)
    with pytest.raises(SystemExit, match="1"):
        ridership.main()
    marker = ridership.pending_publication(output, 2024)
    assert marker.exists()
    assert transit.read_bytes() == b"new"
    assert nearby.read_bytes() == b"old"
    monkeypatch.setattr(ridership, "publish", publish)
    monkeypatch.setattr(sys, "argv", args)
    ridership.main()
    assert transit.read_bytes() == nearby.read_bytes() == b"new"
    assert not marker.exists()
