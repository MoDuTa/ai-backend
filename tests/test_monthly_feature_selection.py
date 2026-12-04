import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pytest

from ai_backend.features.build_monthly_dataset import (
    GROUP_OUTPUT_COLUMNS,
    BuildStage,
    build_monthly_dataset,
)
from ai_backend.features.dataset_catalog import (
    HOLIDAY_FILES,
    NEARBY_TRANSIT,
    RENTAL_COUNTS,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    WEATHER_FILES,
    list_datasets,
    output_profiles,
)
from ai_backend.features.monthly_inputs import TARGET_EVIDENCE_FILES, find_month_inputs
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication


def fixture_path(root: Path, name: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_rentals(root: Path, month: str) -> None:
    start = datetime.fromisoformat(f"{month}-06T07:00:00")
    duckdb.sql(
        """SELECT '1' AS station_no, t AS bucket_start_kst, 2 AS rental_count, 1 AS return_count
           FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '10 minutes') AS g(t)""",
        params=[start, start + timedelta(hours=1)],
    ).write_parquet(str(fixture_path(root, f"{RENTAL_COUNTS}/{month}.parquet")))


def write_fixture(root: Path) -> None:
    fixture_path(root, STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-04,2024-04-30,001,60,127\n",
        encoding="utf-8",
    )
    write_rentals(root, "2024-05")
    fixture_path(root, HOLIDAY_FILES.format(year=2024)).write_text(
        json.dumps(
            {
                "response": {
                    "body": {
                        "items": {
                            "item": {
                                "locdate": 20240506,
                                "isHoliday": "Y",
                                "dateName": "Holiday",
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with gzip.open(
        fixture_path(root, WEATHER_FILES.format(year=2024)), "wt", encoding="utf-8"
    ) as stream:
        stream.write(
            "observed_at_kst,nx,ny,temperature_c,precipitation_1h_mm,relative_humidity_pct,wind_speed_ms\n"
            "2024-05-06T06:00:00+09:00,60,127,8.5,0,62,1.2\n"
        )
    duckdb.sql(
        """SELECT '1' AS station_no, hour_start_kst::TIMESTAMP AS hour_start_kst,
                  transit_type, boardings, alightings
           FROM (VALUES ('2024-04-15 07:00', 'subway', 4, 10),
                        ('2024-04-22 07:00', 'subway', 8, 14),
                        ('2024-05-06 07:00', 'subway', 999, 999),
                        ('2024-05-06 07:00', 'bus', 7, 8)) t(hour_start_kst, transit_type, boardings, alightings)"""
    ).write_parquet(str(fixture_path(root, f"{NEARBY_TRANSIT}/2024.parquet")))
    event_dir = f"{STATION_EVENTS}/2024"
    duckdb.sql(
        """SELECT 'e' AS event_id, 'v' AS venue_id, DATE '2024-05-06' AS event_date
           FROM range(2)"""
    ).write_parquet(str(fixture_path(root, f"{event_dir}/event_schedule.parquet")))
    duckdb.sql(
        """SELECT DATE '2024-04-01' AS snapshot_date, '0001' AS station_no, 'v' AS venue_id"""
    ).write_parquet(
        str(fixture_path(root, f"{event_dir}/station_event_venues.parquet"))
    )


@pytest.fixture
def work_dir():
    # The Windows sandbox temp prefix is long enough that pytest's nested test names
    # can exceed the path limit while opening the annual event files.
    with TemporaryDirectory(prefix="moduta-") as temp:
        yield Path(temp)


def test_pending_transit_output_is_not_selected(work_dir: Path) -> None:
    write_fixture(work_dir)
    assert "subway" in find_month_inputs(work_dir, "2024-05").files
    marker = pending_publication((work_dir / NEARBY_TRANSIT).parent, 2024)
    marker.touch()
    assert "subway" not in find_month_inputs(work_dir, "2024-05").files


def test_selected_features_use_only_available_sources(work_dir: Path) -> None:
    drive = work_dir / "drive"
    out = work_dir / "output"
    write_fixture(drive)
    inputs = find_month_inputs(drive, "2024-05")
    assert not inputs.missing_required
    assert set(inputs.files) == {
        "stations",
        "rentals",
        "holidays",
        "weather",
        "subway",
        "events",
    }

    groups = ("events", "weather", "subway")
    stages = []
    rows, target_rows = build_monthly_dataset(
        drive, out, "2024-05", groups, progress=stages.append
    )
    assert stages == list(BuildStage)
    assert rows == 31 * 144 and target_rows > 0
    profile = "features-weather-subway-events"
    features, _ = output_profiles(out)[profile]["2024-05"]
    with duckdb.connect() as db:
        result = db.execute(
            """SELECT temperature_c, subway_avg_boardings, subway_avg_alightings, nearby_scheduled_event_count
               FROM read_parquet(?) WHERE prediction_at_kst = TIMESTAMP '2024-05-06 07:10'""",
            [str(features)],
        )
        assert result.fetchone() == (8.5, 6, 12, 1)
        columns = {
            column[0]
            for column in result.execute(
                "SELECT * FROM read_parquet(?) LIMIT 0", [str(features)]
            ).description
        }
    assert "holiday_name" not in columns and "bus_avg_boardings" not in columns
    assert columns == {
        column for key in ("stations", *groups) for column in GROUP_OUTPUT_COLUMNS[key]
    }
    manifest = json.loads(
        features.with_name("manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["feature_groups"] == ["weather", "subway", "events"]
    assert manifest["events_retrospective"]

    build_monthly_dataset(drive, out, "2024-05", ())
    assert set(output_profiles(out)) == {profile, "features-base"}
    with pytest.raises(FileExistsError):
        build_monthly_dataset(drive, out, "2024-05", tuple(reversed(groups)))
    stages.clear()
    with pytest.raises(ValueError, match="주변 버스"):
        build_monthly_dataset(drive, out, "2024-05", ("bus",), progress=stages.append)
    assert stages == [BuildStage.INPUTS]


def test_new_month_files_appear_on_rescan(work_dir: Path) -> None:
    drive, out = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    assert "rentals" in find_month_inputs(drive, "2024-06").missing_required
    write_rentals(drive, "2024-06")
    new_raw = fixture_path(drive, HOLIDAY_FILES.format(year=2025))
    new_raw.write_text("{}", encoding="utf-8")
    entries = list_datasets(drive, out)
    assert new_raw in next(entry for entry in entries if entry.name == "공휴일").files
    assert set(find_month_inputs(drive, "2024-06").files) == {
        "stations",
        "rentals",
        "holidays",
        "bus",
        "subway",
    }


def test_monthly_targets_include_only_confirmed_zero_buckets(work_dir: Path) -> None:
    drive, out = work_dir / "drive", work_dir / "out"
    fixture_path(drive, STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-04,2024-04-30,001,60,127\n",
        encoding="utf-8",
    )
    may_counts = fixture_path(drive, f"{RENTAL_COUNTS}/2024-05.parquet")
    june_counts = may_counts.with_name("2024-06.parquet")
    duckdb.sql(
        """SELECT station_no, t::TIMESTAMP AS bucket_start_kst, 1 AS rental_count, 0 AS return_count
           FROM (VALUES ('0001', '2024-05-06 07:10'), ('0001', '2024-05-06 07:30'),
                        ('2', '2024-05-06 07:10')) AS rows(station_no, t)"""
    ).write_parquet(str(may_counts))
    duckdb.sql(
        "SELECT * FROM read_parquet(?) LIMIT 0", params=[str(may_counts)]
    ).write_parquet(str(june_counts))
    operations = fixture_path(drive, TARGET_EVIDENCE_FILES[0])
    coverage = fixture_path(drive, TARGET_EVIDENCE_FILES[1])
    duckdb.sql(
        """SELECT '001' AS station_no, a::TIMESTAMP AS start_kst, b::TIMESTAMP AS end_kst
           FROM (VALUES ('2024-05-06 07:00', '2024-05-06 08:20'),
                        ('2024-05-31 23:20', '2024-06-01 00:50')) AS ranges(a,b)"""
    ).write_parquet(str(operations))
    # Adjacent evidence can cover a complete bucket. A 07:30–07:40 gap stays unknown.
    duckdb.sql(
        """SELECT a::TIMESTAMP AS start_kst, b::TIMESTAMP AS end_kst
           FROM (VALUES ('2024-05-06 07:00', '2024-05-06 07:15'),
                        ('2024-05-06 07:15', '2024-05-06 07:30'),
                        ('2024-05-06 07:40', '2024-05-06 08:20'),
                        ('2024-05-31 23:20', '2024-06-01 00:50')) AS ranges(a,b)"""
    ).write_parquet(str(coverage))

    def labels(output: Path, at: str) -> list[tuple]:
        target_path = output / "features-base/2024-05/targets.parquet"
        return duckdb.sql(
            "SELECT station_no, * EXCLUDE (station_no, prediction_at_kst) "
            "FROM read_parquet(?) WHERE prediction_at_kst = ?::TIMESTAMP",
            params=[str(target_path), at],
        ).fetchall()

    build_monthly_dataset(drive, out, "2024-05", ())
    assert labels(out, "2024-05-06 07:00") == [("1", 1, 0, None, None)]
    assert labels(out, "2024-05-06 07:40") == [("1", 0, 0, None, None)]
    assert labels(out, "2024-05-31 23:50") == [("1", 0, 0, 0, 0)]
    manifest = json.loads(
        (out / "features-base/2024-05/manifest.json").read_text(encoding="utf-8")
    )
    assert set(map(Path, TARGET_EVIDENCE_FILES)) <= set(
        map(Path, manifest["source_files"])
    )

    june_counts.unlink()
    missing_month = work_dir / "missing"
    build_monthly_dataset(drive, missing_month, "2024-05", ())
    assert labels(missing_month, "2024-05-31 23:20") == [("1", 0, 0, None, None)]

    coverage.unlink()
    missing_evidence = work_dir / "fallback"
    build_monthly_dataset(drive, missing_evidence, "2024-05", ())
    assert labels(missing_evidence, "2024-05-06 07:00") == []


def test_monthly_features_use_the_latest_available_station_snapshot(
    work_dir: Path,
) -> None:
    drive, out = work_dir / "drive", work_dir / "out"
    stations = fixture_path(drive, STATION_SNAPSHOTS)
    stations.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n"
        "2024-04,2024-04-30,001,60,127\n"
        "2024-05,2024-05-06,001,61,127\n"
        "2024-05,2024-05-07,002,61,127\n"
        "2024-03,2024-05-09,001,59,127\n"
        "2024-06,2024-05-08,001,62,127\n",
        encoding="utf-8",
    )
    write_rentals(drive, "2024-05")
    build_monthly_dataset(drive, out, "2024-05", ())
    features, _ = output_profiles(out)["features-base"]["2024-05"]
    rows = duckdb.sql(
        """SELECT prediction_at_kst::VARCHAR, station_no, nx
           FROM read_parquet(?) WHERE prediction_at_kst IN (
               TIMESTAMP '2024-05-06 07:00', TIMESTAMP '2024-05-07 23:50',
               TIMESTAMP '2024-05-08 00:00', TIMESTAMP '2024-05-10 00:00'
           ) ORDER BY prediction_at_kst, station_no""",
        params=[str(features)],
    ).fetchall()
    assert rows == [
        ("2024-05-06 07:00:00", "1", 60),
        ("2024-05-07 23:50:00", "1", 60),
        ("2024-05-08 00:00:00", "1", 61),
        ("2024-05-08 00:00:00", "2", 61),
        ("2024-05-10 00:00:00", "1", 61),
        ("2024-05-10 00:00:00", "2", 61),
    ]

    stations.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-05,2024-05-31,001,61,127\n",
        encoding="utf-8",
    )
    assert "stations" in find_month_inputs(drive, "2024-05").missing_required
