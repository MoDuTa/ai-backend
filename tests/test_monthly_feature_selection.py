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
from ai_backend.features.monthly_inputs import find_month_inputs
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
