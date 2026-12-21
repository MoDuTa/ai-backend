import asyncio
import gzip
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from openpyxl import Workbook

from ai_backend.features import build_monthly_dataset as monthly_builder
from ai_backend.features.build_monthly_dataset import (
    BuildStage,
    build_monthly_dataset,
)
from ai_backend.features.custom_features import (
    CustomFeature,
    load_custom_features,
    register_custom_feature,
)
from ai_backend.features.data_versions import checksum, dataset_checksum
from ai_backend.features.dataset_catalog import (
    feature_profile,
    list_datasets,
    output_profiles,
    preview_row,
    profile_label,
)
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.features.monthly_inputs import TARGET_EVIDENCE_FILES, find_month_inputs
from ai_backend.features.monthly_quality import read_quality
from ai_backend.features.regions import region_options
from ai_backend.features.registry import (
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
    HOLIDAY_FILES,
    ND_GROUPS,
    NEARBY_TRANSIT,
    PRECIPITATION_FILES,
    PRESSURE_FILES,
    RECENT_GROUPS,
    RECENT_USAGE,
    RENTAL_COUNTS,
    RENTAL_PROFILE_GROUPS,
    SDOT_FEATURE_FILE,
    SOURCES,
    STATION_CAPACITY,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    WEATHER_FILES,
)
from ai_backend.flows.training_pipeline import matching_sources, prepare_month
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.preprocessing.recent_usage import build_recent_usage
from ai_backend.preprocessing.rental_profile import build_profile
from ai_backend.preprocessing.sdot import (
    SDOT_PENDING,
    build_foot_traffic,
    refresh_foot_traffic,
)
from ai_backend.preprocessing.station_capacity import build_capacity, rack_count
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication
from ai_backend.ui import dashboard as dashboard_ui
from ai_backend.ui.data_workspace import column_meaning, dataset_workspace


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


def write_pressure(root: Path, year: int, rows: str) -> None:
    path = fixture_path(root, PRESSURE_FILES.format(year=year))
    duckdb.sql(f"""
        SELECT id AS station_id, t::TIMESTAMP AS observed_at_kst,
               p::DOUBLE AS sea_level_pressure_hpa, status AS pressure_status
        FROM (VALUES {rows}) AS obs(id, t, p, status)
    """).write_parquet(str(path))


def test_pressure_hourly_lag_and_year_boundary(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    write_rentals(drive, "2025-01")
    with (drive / STATION_SNAPSHOTS).open("a", encoding="utf-8") as stream:
        stream.write("2024-04,2024-04-30,002,55,122\n")
    # 말일 23시는 다음 달부터 적용된다. 대전·오류·범위 밖 자료는 선택 근거가 아니다.
    write_pressure(
        drive,
        2025,
        """(108, '2025-01-31 23:00', 1000, 'normal'),
           (133, '2025-01-01 23:00', 1001, 'normal'),
           (108, '2025-01-01 22:00', 1010, 'error'),
           (108, '2025-01-01 21:00', 1200, 'unflagged')""",
    )
    assert "pressure" not in find_month_inputs(drive, "2025-01").files
    write_pressure(
        drive,
        2024,
        """(108, '2024-12-31 22:00', 1005.1, 'normal'),
           (108, '2024-12-31 23:00', 1005.2, 'unflagged')""",
    )
    write_pressure(
        drive,
        2025,
        """(108, '2025-01-01 00:00', 1005.3, 'normal'),
           (108, '2025-01-01 01:00', NULL, 'missing'),
           (108, '2025-01-01 06:00', 1005.4, 'normal'),
           (108, '2025-01-01 07:00', 1005.5, 'unflagged'),
           (108, '2025-01-31 22:00', 1005.6, 'normal')""",
    )
    build_monthly_dataset(drive, out, "2025-01", ("pressure",))
    folder = out / "features-pressure-pa1/2025-01"
    features = folder / "features.parquet"
    rows = duckdb.sql(
        """
        SELECT prediction_at_kst, count(*), min(sea_level_pressure_hpa),
               max(sea_level_pressure_hpa)
        FROM read_parquet(?)
        WHERE strftime(prediction_at_kst, '%d %H:%M') IN
            ('01 00:00','01 00:50','01 01:00','01 02:00','01 03:00',
             '01 07:00','01 07:40','01 08:00','31 23:50')
        GROUP BY prediction_at_kst ORDER BY 1
        """,
        params=[str(features)],
    ).fetchall()
    expected = [1005.2, 1005.2, 1005.3, 1005.3, None, 1005.4, 1005.4, 1005.5, 1005.6]
    assert [row[1:] for row in rows] == [(2, v, v) for v in expected]
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert meta["pressure_release"] == {
        "station_id": 108,
        "policy": "hourly_lag",
        "fallback": "previous_hour_v1",
        "lag_minutes": 60,
    }
    assert meta["weather_fallback"]["pressure_previous_hours"] == [
        "2025-01-01T01:00:00", "2025-01-01T08:00:00"
    ]
    assert meta["weather_lag_minutes"] == 60
    request = WorkflowRequest(
        str(drive),
        str(out),
        str(work_dir / "models"),
        str(work_dir / "tracking"),
        ("2025-01",),
        "2025-02",
        "2025-02",
        ("pressure",),
        True,
        1,
    )
    matching_sources(request, "2025-01", meta)
    old = {**meta, "pressure_release": {"policy": "previous_day_last_valid"}}
    with pytest.raises(ValueError, match="해면기압 기준"):
        matching_sources(request, "2025-01", old)
    assert all(
        PRESSURE_FILES.format(year=y) in meta["source_files"] for y in (2024, 2025)
    )
    quality = read_quality(folder / "quality.json")
    assert quality["feature_rows"] == 2 * 31 * 144
    missing = quality["feature_missing"]["sea_level_pressure_hpa"]
    assert missing["count"] == 2 * (31 * 144 - 7 * 6)


def test_grid_weather_year_boundary_and_no_chained_repairs(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    write_rentals(drive, "2025-01")
    # 전년도 파일에는 직전 22시만 있다. 23시 행이 없어도 전년도 파일이 필요하다.
    header = "observed_at_kst,nx,ny,temperature_c,precipitation_1h_mm,relative_humidity_pct,wind_speed_ms\n"
    for year, data in {
        2024: "2024-12-31T22:00:00+09:00,60,127,10,0,55,1\n",
        2025: (
            "2025-01-01T00:00:00+09:00,60,127,-50,0,,\n"
            "2025-01-01T01:00:00+09:00,60,127,-1,2,42,0\n"
            "2025-01-01T02:00:00+09:00,60,127,-50,-1,101,-1\n"
            "2025-01-01T02:00:00+09:00,59,127,9,0,22,2\n"
            "2025-01-01T02:00:00+09:00,61,127,13,8,62,4\n"
            "2025-01-01T02:00:00+09:00,61,128,37,80,99,8\n"
        ),
    }.items():
        with gzip.open(fixture_path(drive, WEATHER_FILES.format(year=year)), "wt") as f:
            f.write(header + data)
    build_monthly_dataset(drive, out, "2025-01", ("weather",))
    folder = out / "features-weather-wx2" / "2025-01"
    rows = duckdb.sql("""
        SELECT temperature_c, precipitation_1h_mm, relative_humidity_pct, wind_speed_ms
        FROM read_parquet(?) WHERE prediction_at_kst < '2025-01-01 05:00'
        ORDER BY prediction_at_kst
    """, params=[str(folder / "features.parquet")]).fetchall()
    assert rows == (
        [(10, 0, 55, 1)] * 6
        + [(None, 0, None, None)] * 6
        + [(-1, 2, 42, 0)] * 6
        + [(11, 4, 42, 0)] * 6
        + [(None, None, None, None)] * 6
    )
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert WEATHER_FILES.format(year=2024) in meta["source_files"]
    report = meta["weather_fallback"]["hourly"]["weather"]
    assert report["invalid_counts"]["temperature_c"] == 2
    assert any(
        item["column"] == "temperature_c" and item["method"] == "adjacent"
        and item["source_grids"] == [[59, 127], [61, 127]]
        for item in report["fills"]
    )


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
        "recent_t4",
        "month",
        "season",
        "weekend",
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
    profile = "features-weather-subway-events-wx2"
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
    assert manifest["dataset_id"] == dataset_checksum(
        (features, features.with_name("targets.parquet"))
    )
    assert {item["path"] for item in manifest["source_versions"]} == set(
        manifest["source_files"]
    )
    assert all(len(item["sha256"]) == 64 for item in manifest["source_versions"])
    quality = read_quality(features.with_name("quality.json"))
    assert quality["dataset_id"] == manifest["dataset_id"]
    assert quality["feature_rows"] == rows
    assert quality["target_rows"] == target_rows
    assert quality["missing_feature_days"] == []
    assert "2024-05-06" not in quality["missing_target_days"]
    assert quality["target_coverage"]["target_rental_0_30"]["count"] == 4
    assert quality["feature_missing"]["temperature_c"]["count"] == rows - 12

    build_monthly_dataset(drive, out, "2024-05", ())
    assert set(output_profiles(out)) == {profile, "features-base"}
    with pytest.raises(FileExistsError):
        build_monthly_dataset(drive, out, "2024-05", tuple(reversed(groups)))
    stages.clear()
    with pytest.raises(ValueError, match="주변 버스"):
        build_monthly_dataset(drive, out, "2024-05", ("bus",), progress=stages.append)
    assert stages == [BuildStage.INPUTS]


@pytest.mark.parametrize(
    "groups", [("weather",), ("precipitation",), ("weather", "precipitation")]
)
def test_seoul_weather_fixed_grids_use_only_direct_observations(work_dir: Path, groups):
    drive, out = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    # 1번은 6일 게시된 기준판이 적용되는 7일에 동쪽 후보에서 남쪽 후보로 바뀐다.
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-30,001,60,129,37.66366577,127.01242828\n"
        "2024-04,2024-04-30,002,59,129,37.65676880,126.94200897\n"
        "2024-04,2024-04-30,003,59,127,37.55,126.94\n"
        "2024-04,2024-04-30,004,60,129,,\n"
        "2024-05,2024-05-06,001,60,129,37.64967346,127.01345062\n",
        encoding="utf-8",
    )
    with gzip.open(drive / WEATHER_FILES.format(year=2024), "wt", encoding="utf-8") as f:
        f.write(
            "observed_at_kst,nx,ny,temperature_c,precipitation_1h_mm,relative_humidity_pct,wind_speed_ms\n"
            "2024-05-06T22:00:00+09:00,60,129,0,0,,1\n"
            "2024-05-06T22:00:00+09:00,61,129,8,3,82,2\n"
            "2024-05-06T22:00:00+09:00,59,128,9,2,70,3\n"
            "2024-05-06T23:00:00+09:00,60,128,10,1,80,4\n"
            "2024-05-06T23:00:00+09:00,61,129,20,1,60,5\n"
        )
    with gzip.open(
        fixture_path(drive, PRECIPITATION_FILES.format(year=2024)), "wt", encoding="utf-8"
    ) as f:
        f.write(
            "observed_at_kst,nx,ny,precipitation_type\n"
            "2024-05-06T22:00:00+09:00,60,129,0\n"
            "2024-05-06T22:00:00+09:00,61,129,3\n"
            "2024-05-06T22:00:00+09:00,59,128,2\n"
            "2024-05-06T23:00:00+09:00,60,128,1\n"
        )
    build_monthly_dataset(drive, out, "2024-05", groups)
    folder = out / feature_profile(groups) / "2024-05"
    path = folder / "features.parquet"
    fields = [name for group in groups for name in GROUP_OUTPUT_COLUMNS[group]]
    assert set(pq.read_schema(path).names) == set(GROUP_OUTPUT_COLUMNS["stations"]) | set(fields)
    rows = duckdb.sql(
        f"""SELECT station_no, nx, ny, {", ".join(fields)} FROM read_parquet(?)
            WHERE prediction_at_kst IN ('2024-05-06 23:50','2024-05-07 00:00','2024-05-07 01:00')
            ORDER BY prediction_at_kst, station_no""",
        params=[str(path)],
    ).fetchall()
    expected = [
        ("1", 60, 129, 0, 0, 82, 1, 0),
        ("2", 59, 129, 9, 2, 70, 3, 2),
        ("3", 59, 127, 9, 2, 70, 3, 2),
        ("4", 60, 129, 0, 0, None, 1, 0),
        ("1", 60, 129, 10, 1, 80, 4, 1),
        ("1", 60, 129, 10, 1, 80, 4, 1),
    ]
    assert rows == [
        row[:3] + (row[3:7] if "weather" in groups else ())
        + (row[7:] if "precipitation" in groups else ()) for row in expected
    ]
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    mappings = meta["weather_fallback"]["stations"]
    assert [(m["weather_source_nx"], m["weather_source_ny"]) for m in mappings] == [
        (61, 129), (59, 128), (60, 128)
    ]
    assert mappings[0]["imputed_hours"] == {
        name: int(name == "relative_humidity_pct") for name in fields
    }
    assert mappings[2]["imputed_hours"] == dict.fromkeys(fields, 2)
    assert mappings[2]["previous_hours"] == dict.fromkeys(fields, 1)
    request = WorkflowRequest(
        str(drive), str(out), str(work_dir / "models"), str(work_dir / "tracking"),
        ("2024-05",), "2024-06", "2024-06", groups, True, 1,
    )
    matching_sources(request, "2024-05", meta)
    del meta["weather_fallback"]
    with pytest.raises(ValueError, match="인접 격자 기준"):
        matching_sources(request, "2024-05", meta)


def test_rental_profile_uses_only_prior_observations_and_selected_columns(
    work_dir: Path,
):
    drive, out = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    assert "commute" not in find_month_inputs(drive, "2024-05").files
    with pytest.raises(FileNotFoundError):
        build_profile(drive, "2024-05")
    april = fixture_path(drive, f"{RENTAL_COUNTS}/2024-04.parquet")
    duckdb.sql("""
        SELECT '001' station_no, t::TIMESTAMP bucket_start_kst, r rental_count, b return_count
        FROM (VALUES ('2024-04-01 07:00', 1, 4), ('2024-04-08 07:00', 3, 2),
                     ('2024-04-08 07:10', 0, 4), ('2024-04-08 09:00', 1, 8),
                     ('2024-04-08 17:00', 5, 2), ('2024-04-13 07:00', 1, 9),
                     ('2024-05-06 07:00', 90, 1)) AS v(t,r,b)
    """).write_parquet(str(april))
    profile = build_profile(drive, "2024-05")
    build_monthly_dataset(drive, out, "2024-05", RENTAL_PROFILE_GROUPS)
    features = next(out.rglob("features.parquet"))
    rows = duckdb.sql(
        """
        SELECT avg_rental_10min, avg_return_10min, commute_net_inflow
        FROM read_parquet(?) WHERE prediction_at_kst IN
            ('2024-05-04 07:00','2024-05-06 07:00','2024-05-06 07:10',
             '2024-05-06 07:20','2024-05-06 09:00','2024-05-06 17:00')
        ORDER BY prediction_at_kst""",
        params=[str(features)],
    ).fetchall()
    assert rows == [
        (1, 9, 0),
        (2, 3, 2),
        (0, 4, 2),
        (None, None, None),
        (1, 8, 0),
        (5, 2, -3),
    ]
    meta = json.loads(features.with_name("manifest.json").read_text(encoding="utf-8"))
    assert meta["rental_profile"]["basis"] == "recorded"
    assert meta["source_files"].count(profile.relative_to(drive).as_posix()) == 1
    build_monthly_dataset(drive, out, "2024-05", ("commute",))
    only = out / "features-commute/2024-05/features.parquet"
    columns = duckdb.sql("FROM read_parquet(?)", params=[str(only)]).columns
    assert "commute_net_inflow" in columns and "avg_rental_10min" not in columns
    copyfile(profile, profile.with_name("2024-06.parquet"))
    write_rentals(drive, "2024-06")
    assert "commute" not in find_month_inputs(drive, "2024-06").files
    write_rentals(drive, "2024-04")
    assert "commute" not in find_month_inputs(drive, "2024-05").files
    with pytest.raises(ValueError, match="입력 버전"):
        build_monthly_dataset(drive, out, "2024-05", ("commute",))


def test_pf_uses_only_prior_recorded_slots_and_preserves_targets(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    assert "usual_pf" not in find_month_inputs(drive, "2024-05").files
    # 5월 1일 기준 16주 시작은 1월 10일, 8주 시작은 3월 6일이다.
    for month, values in {
        "01": "('01-09 08:00', 99, 99), ('01-10 08:00', 7, 1)",
        "02": "('02-01 07:00', 99, 99)",
        "03": "('03-05 08:10', 4, 2), ('03-06 07:00', 2, 0)",
        "04": """('04-03 07:00', 4, 2), ('04-04 06:50', 0, 2), ('04-04 07:00', 2, 2),
                 ('04-04 07:10', 4, 2), ('04-05 07:00', 6, 2), ('04-06 07:00', 99, 99),
                 ('04-03 08:00', 1, 3), ('04-04 08:00', 0, 0), ('04-03 23:50', 2, 0),
                 ('05-01 08:00', 99, 99)""",
    }.items():
        path = fixture_path(drive, f"{RENTAL_COUNTS}/2024-{month}.parquet")
        duckdb.sql(f"""
            SELECT '001' station_no, ('2024-' || t)::TIMESTAMP bucket_start_kst,
                   r rental_count, b return_count FROM (VALUES {values}) AS v(t,r,b)
        """).write_parquet(str(path))
    write_rentals(drive, "2024-06")
    inputs = find_month_inputs(drive, "2024-05")
    assert [p.stem for p in inputs.files["usual_pf"]] == [
        "2024-01", "2024-02", "2024-03", "2024-04"
    ]
    keys = ("usual_pf",)
    build_monthly_dataset(drive, out, "2024-05", keys)
    folder = out / feature_profile(keys) / "2024-05"
    cols = GROUP_OUTPUT_COLUMNS["usual_pf"]
    [r, b] = cols
    rows = duckdb.sql(
        f"""SELECT {r}, {b} FROM read_parquet(?)
            WHERE prediction_at_kst IN ('2024-05-01 00:00', '2024-05-01 07:00',
                '2024-05-01 08:00', '2024-05-01 23:50', '2024-05-02 23:40',
                '2024-05-04 07:00', '2024-05-04 08:00') ORDER BY prediction_at_kst""",
        params=[str(folder / "features.parquet")],
    ).fetchall()
    assert rows[0] == (None, None)  # 23:50은 자정을 넘기지 않는다.
    assert rows[1] == pytest.approx((3, 1.6))  # 추가 4칸의 가중치는 3으로 제한
    assert rows[2:] == [(4, 2), (2, 0), (2, 0), (99, 99), (None, None)]
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    assert meta["usual_pf"]["start"] == "2024-01-10"
    assert meta["usual_pf"]["exact_start"] == "2024-03-06"
    assert meta["usual_pf"]["end_exclusive"] == "2024-05-01"
    assert meta["rental_profile"] is None
    assert set(cols) <= read_quality(folder / "quality.json")["feature_missing"].keys()
    request = WorkflowRequest(
        str(drive), str(out), str(work_dir / "models"), str(work_dir / "tracking"),
        ("2024-05",), "2024-06", "2024-06", keys, True, 1,
    )
    matching_sources(request, "2024-05", meta)
    with pytest.raises(ValueError, match="P-F"):
        matching_sources(request, "2024-05", {**meta, "usual_pf": {}})
    build_profile(drive, "2024-05")
    together = ("usual_rentals", "usual_pf", "recent_t4")
    build_monthly_dataset(drive, out, "2024-05", together)
    combined = out / feature_profile(together) / "2024-05"
    assert pq.read_table(combined / "features.parquet", columns=list(cols)).equals(
        pq.read_table(folder / "features.parquet", columns=list(cols))
    )
    assert pq.read_table(combined / "targets.parquet").equals(pq.read_table(folder / "targets.parquet"))
    assert {"avg_rental_10min", "recorded_slots_10m"} <= set(
        pq.read_schema(combined / "features.parquet").names
    )


def test_pf_short_history_and_missing_month(work_dir: Path):
    write_fixture(work_dir)
    write_rentals(work_dir, "2024-02")
    write_rentals(work_dir, "2024-04")
    inputs = find_month_inputs(work_dir, "2024-05")
    assert "usual_pf" not in inputs.files
    assert "2024-03" in inputs.custom_errors["usual_pf"]
    write_rentals(work_dir, "2024-03")
    out = work_dir / "out"
    build_monthly_dataset(work_dir, out, "2024-05", ("usual_pf",))
    meta = json.loads(next(out.rglob("manifest.json")).read_text(encoding="utf8"))
    assert meta["usual_pf"]["start"] == "2024-02-01"


def test_rental_profile_confirmed_empty_buckets(work_dir: Path):
    from ai_backend.features.registry import TARGET_EVIDENCE_FILES

    drive = work_dir / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-06")
    build_profile(drive, "2024-06")
    for i, name in enumerate(TARGET_EVIDENCE_FILES):
        station = "'1' AS station_no," if i == 0 else ""
        duckdb.sql(f"""SELECT {station} TIMESTAMP '2024-05-06 06:50' AS start_kst,
                             TIMESTAMP '2024-05-06 07:10' AS end_kst""").write_parquet(
            str(fixture_path(drive, name))
        )
    assert "commute" not in find_month_inputs(drive, "2024-06").files
    path = build_profile(drive, "2024-06", overwrite=True)
    assert "commute" in find_month_inputs(drive, "2024-06").files
    assert duckdb.sql(
        "SELECT slot_10min, avg_rental_10min FROM read_parquet(?) ORDER BY 1",
        params=[str(path)],
    ).fetchall() == [(41, 0), (42, 2)]


def write_neighbor_maps(root: Path) -> None:
    for month, day, other in (
        ("2024-04", "2024-05-01", "2"),
        ("2024-05", "2024-05-07", "3"),
    ):
        duckdb.sql(f"""
            SELECT '{month}' snapshot_month, DATE '{day}' available_from, '1' station_no,
                   id neighbor_station_no, r AS rank, d distance_m, r < 3 is_default
            FROM (VALUES ('{other}',1,51), ('4',2,120), ('5',3,1600)) AS n(id,r,d)
        """).write_parquet(
            str(
                fixture_path(
                    root, SOURCES["station_neighbors_sd"].pattern.format(month=month)
                )
            )
        )
    od = fixture_path(
        root, SOURCES["station_neighbors_od"].pattern.format(month="2024-05")
    )
    duckdb.sql("""
        SELECT '2024-05' apply_month, '2024-04' history_end, '2024-04' snapshot_month,
               DATE '2024-05-01' available_from, '1' station_no, id neighbor_station_no,
               r AS rank, r <= 10 is_default
        FROM (VALUES ('2',1), ('3',2), ('5',11)) AS n(id,r)
    """).write_parquet(str(od))
    dc = fixture_path(
        root, SOURCES["station_neighbors_dc"].pattern.format(month="2024-05")
    )
    duckdb.sql("""
        SELECT '2024-05' apply_month, '1' station_no, id neighbor_station_no,
               d AS direction, 1 AS rank, 'with_zeros' basis, h min_hours,
               820 common_hours, 0.6 correlation, h = 720 is_default
        FROM (VALUES ('2','return',720),('3','rental',720),('5','rental',24)) AS n(id,d,h)
    """).write_parquet(str(dc))
    dc.with_name("manifest.json").write_text(
        json.dumps(
            {
                "apply_month": "2024-05",
                "cutoff_exclusive_kst": "2024-05-01T00:00:00",
                "history_end": "2024-04",
                "outputs": {dc.name: checksum(dc)},
            }
        )
    )


def write_neighbor_usage_fixture(drive: Path) -> None:
    write_fixture(drive)
    write_neighbor_maps(drive)
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n"
        + "".join(
            f"{m},{d},{i},60,127\n"
            for m, d in (("2024-04", "2024-04-30"), ("2024-05", "2024-05-06"), ("2024-03", "2024-05-10"))
            for i in range(1, 6)
        )
    )
    duckdb.sql("""
        SELECT id station_no, t bucket_start_kst, r rental_count, b return_count
        FROM (VALUES ('1',90,91), ('2',0,2), ('3',4,5), ('5',50,51)) AS n(id,r,b)
        CROSS JOIN range(TIMESTAMP '2024-05-06 23:00', TIMESTAMP '2024-05-07 00:10',
                         INTERVAL '10 minutes') AS slots(t)
    """).write_parquet(str(drive / RENTAL_COUNTS / "2024-05.parquet"))


def test_neighbor_features_match_across_station_batch_boundaries(work_dir, monkeypatch):
    drive = work_dir / "drive"
    write_neighbor_usage_fixture(drive)
    build_recent_usage(drive, "2024-05")
    groups = ("sd", "od", "dc", "nd_sd", "nd_od", "nd_dc")
    outputs = []
    for size in (100, 1):
        monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", str(size))
        out = work_dir / str(size)
        build_monthly_dataset(drive, out, "2024-05", groups)
        outputs.append(out / feature_profile(groups) / "2024-05")

    # 배치가 1곳이면 기준 대여소 1과 이웃 2·3은 모두 다른 배치다.
    # 기준판이 교체되는 자정에 이웃 실적이 실제로 반영되는지도 확인한다.
    assert duckdb.sql("""
        SELECT sd_rental_sum_10m, od_return_sum_10m, dc_return_sum_10m,
               nd_sd_rental_sum_10m, nd_od_return_sum_10m, nd_dc_return_sum_10m
        FROM read_parquet(?)
        WHERE station_no='1' AND prediction_at_kst=TIMESTAMP '2024-05-07 00:00'
    """, params=[str(outputs[1] / "features.parquet")]).fetchall() == [(4, 7, 2, 4, 7, 2)]
    for name in ("features.parquet", "targets.parquet"):
        whole, split = [pq.read_table(folder / name) for folder in outputs]
        assert whole.equals(split)
    whole, split = [read_quality(folder / "quality.json") for folder in outputs]
    assert whole["neighbor_coverage"] == split["neighbor_coverage"]


def test_neighbor_usage_switches_sd_and_separates_dc(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_neighbor_usage_fixture(drive)
    keys = ("sd", "od", "dc")
    assert not set(keys).intersection(find_month_inputs(drive, "2024-05").files)
    request = WorkflowRequest(
        str(drive),
        str(out),
        str(work_dir / "models"),
        str(work_dir / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        keys,
        True,
        1,
    )
    prepare_month.fn(create_workflow(work_dir / "jobs", request), request, "2024-05")
    assert set(keys).issubset(find_month_inputs(drive, "2024-05").files)
    build_monthly_dataset(drive, out, "2024-05", keys)
    path = next(out.rglob("features.parquet"))
    columns = [name for key in keys for name in GROUP_OUTPUT_COLUMNS[key]]
    assert len(columns) == 18
    table = duckdb.sql("FROM read_parquet(?)", params=[str(path)])
    assert not any("_last_" in name for name in table.columns)
    assert table.count("*").fetchall() == [(31 * 144 * 5,)]

    def values(station, time):
        return (
            table.filter(f"station_no='{station}' AND prediction_at_kst='{time}'")
            .project(", ".join(columns))
            .fetchall()[0]
        )

    # 4번은 미관측이다. 2번의 실제 0건은 유지하고 미완성 구간만 NULL로 남긴다.
    assert values("1", "2024-05-06 23:10")[:6] == (0, None, None, 2, None, None)
    assert values("1", "2024-05-06 23:50")[:6] == (0, 0, None, 2, 6, None)
    assert values("1", "2024-05-07 00:00") == (
        4,
        12,
        24,
        5,
        15,
        30,
        4,
        12,
        24,
        7,
        21,
        42,
        4,
        12,
        24,
        2,
        6,
        12,
    )
    assert values("2", "2024-05-07 00:00") == (None,) * 18
    assert values("1", "2024-05-07 00:20") == (None,) * 18
    meta = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
    assert meta["feature_groups"] == list(keys)
    assert meta["source_files"].count(RECENT_USAGE.format(month="2024-05")) == 1
    matching_sources(request, "2024-05", meta)
    quality = read_quality(path.with_name("quality.json"))
    assert set(columns) <= quality["feature_missing"].keys()
    coverage = quality["neighbor_coverage"]
    assert coverage["sd_rental_sum_10m"] == {
        "selected_neighbor_slots": 31 * 144 * 2,
        "observed_neighbor_slots": 7,
    }
    assert coverage["od_return_sum_30m"]["observed_neighbor_slots"] == 10
    assert coverage["dc_rental_sum_60m"]["observed_neighbor_slots"] == 2
    build_monthly_dataset(drive, out, "2024-05", ("od", "rental10"))
    only = out / "features-rental10-od/2024-05/features.parquet"
    names = duckdb.sql("FROM read_parquet(?)", params=[str(only)]).columns
    assert set(names).intersection(columns) == set(GROUP_OUTPUT_COLUMNS["od"])
    assert "rental_last_10m" in names
    dc = drive / SOURCES["station_neighbors_dc"].pattern.format(month="2024-05")
    dc.with_name("manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="DC 매핑"):
        build_monthly_dataset(drive, out, "2024-05", ("dc",))


def test_stage_nd_respects_station_batch_size(monkeypatch):
    from unittest.mock import Mock

    from ai_backend.preprocessing.neighbor_usage_nd import stage_nd

    monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", "2")
    with duckdb.connect() as db:
        db.execute("""
            CREATE TEMP TABLE t4_counts AS
            SELECT id AS station_no, TIMESTAMP '2024-05-01' AS bucket_start_kst,
                   1 AS rental_count, 0 AS return_count
            FROM (VALUES ('2'), ('10'), ('1')) AS stations(id)
        """)
        tracked = Mock(wraps=db)
        stage_nd(tracked, ())
        # 문자열 순서로 두 곳씩 나누고 마지막 한 곳도 집계한다.
        ranges = [
            call.args[1] for call in tracked.execute.call_args_list
            if call.args[0].startswith("INSERT INTO nd_recent")
        ]
        assert ranges == [["1", "10"], ["2", "2"]]
        assert db.execute("""
            SELECT station_no, count(*) FROM nd_recent GROUP BY 1 ORDER BY 1
        """).fetchall() == [("1", 6), ("10", 6), ("2", 6)]


def test_nd_uses_t4_with_daily_sd_and_monthly_directional_dc(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    write_neighbor_maps(drive)
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n"
        + "".join(
            f"{m},{d},{i},60,127\n"
            for m, d in (("2024-04", "2024-04-30"), ("2024-05", "2024-05-06"))
            for i in range(1, 6)
        )
    )
    previous = fixture_path(drive, f"{RENTAL_COUNTS}/2024-04.parquet")
    duckdb.sql("""
        SELECT '002' station_no, TIMESTAMP '2024-04-30 23:10' bucket_start_kst,
               1 rental_count, 0 return_count
    """).write_parquet(str(previous))
    duckdb.sql("""
        SELECT id station_no, t::TIMESTAMP bucket_start_kst, r rental_count, b return_count
        FROM (VALUES ('2','2024-05-06 23:30',0,2), ('2','2024-05-06 23:50',0,3),
                     ('3','2024-05-06 23:40',4,0), ('4','2024-05-06 23:50',0,0),
                     ('5','2024-05-06 23:50',9,9), ('4','2024-05-07 00:00',5,1),
                     ('1','2024-05-07 00:00',11,12), ('1','2024-05-07 00:10',1,1),
                     ('1','2024-05-07 00:20',2,1)) AS v(id,t,r,b)
    """).write_parquet(str(drive / RENTAL_COUNTS / "2024-05.parquet"))
    keys = tuple(ND_GROUPS)
    inputs = find_month_inputs(drive, "2024-05")
    assert set(keys) <= inputs.files.keys()
    assert not set(ND_GROUPS.values()).intersection(inputs.files)
    request = WorkflowRequest(
        str(drive), str(out), str(work_dir / "models"), str(work_dir / "tracking"),
        ("2024-05",), "2024-06", "2024-06", keys, True, 1,
    )
    prepare_month.fn(create_workflow(work_dir / "jobs", request), request, "2024-05")
    assert not (drive / RECENT_USAGE.format(month="2024-05")).exists()
    build_monthly_dataset(drive, out, "2024-05", keys)
    folder = out / feature_profile(keys) / "2024-05"
    path = folder / "features.parquet"
    cols = [c for k in keys for c in GROUP_OUTPUT_COLUMNS[k]]
    assert len(set(cols)) == 34
    assert all(column_meaning(c, "seoul") for c in cols)
    assert pq.read_metadata(path).num_rows == 31 * 144 * 5

    def values(station, when, key):
        return duckdb.sql(
            f"""SELECT {', '.join(GROUP_OUTPUT_COLUMNS[key])} FROM read_parquet(?)
                WHERE station_no=? AND prediction_at_kst=?::TIMESTAMP""",
            params=[str(path), station, when],
        ).fetchall()[0]

    # 월초에는 전월 실적을 사용하고, 이웃이 없는 곳과 실적이 없는 곳은 전체 수로 구분한다.
    assert values("1", "2024-05-01 00:00", "nd_od") == (None, None, 1, None, None, 0, 0, 0, 1, 2)
    assert values("1", "2024-05-01 01:00", "nd_sd") == (None,) * 6 + (0, 0, 0, 2)
    assert values("2", "2024-05-01 01:00", "nd_sd") == (None,) * 6 + (0, 0, 0, 0)
    # 7일 00시부터 SD의 이웃 2가 3으로 교체된다. 00시 시작 거래는 00:10부터 사용한다.
    assert values("1", "2024-05-06 23:50", "nd_sd") == (None, 0, 0, None, 2, 2, 0, 1, 1, 2)
    assert values("1", "2024-05-07 00:00", "nd_sd") == (None, 4, 4, None, 0, 0, 0, 1, 1, 2)
    assert values("1", "2024-05-07 00:10", "nd_sd") == (5, 9, 9, 1, 1, 1, 1, 2, 2, 2)
    assert values("1", "2024-05-07 00:00", "nd_od") == (0, 4, 4, 3, 5, 5, 1, 2, 2, 2)
    assert values("1", "2024-05-07 00:00", "nd_dc") == (
        None, 4, 4, 3, 5, 5, 0, 1, 1, 1, 1, 1, 1, 1,
    )
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    assert meta["recent_usage"] is None and meta["recent_t4"] is None
    assert meta["neighbor_nd"]["previous_month_available"]
    assert meta["source_files"].count(previous.relative_to(drive).as_posix()) == 1
    matching_sources(request, "2024-05", meta)
    with pytest.raises(ValueError, match="N-D"):
        matching_sources(request, "2024-05", {**meta, "neighbor_nd": None})
    report = read_quality(folder / "quality.json")
    assert set(cols) <= report["feature_missing"].keys()
    assert report["neighbor_coverage"]["nd_od_rental_sum_10m"] == {
        "selected_neighbor_slots": 31 * 144 * 2,
        "observed_neighbor_slots": 3,
    }

    # 기존 이웃, 자기 T4, N-D가 한 파일에서 같은 매핑과 집계 원본을 공유한다.
    build_recent_usage(drive, "2024-05")
    together = ("recent_t4", "od", "nd_od")
    build_monthly_dataset(drive, out, "2024-05", together)
    combined = out / feature_profile(together) / "2024-05"
    both = combined / "features.parquet"
    assert duckdb.sql("""
        SELECT recorded_rental_last_30m, od_rental_sum_30m, nd_od_rental_sum_30m
        FROM read_parquet(?) WHERE station_no='1' AND prediction_at_kst='2024-05-07 00:10'
    """, params=[str(both)]).fetchall() == [(11, None, 4)]
    assert pq.read_table(path, columns=list(GROUP_OUTPUT_COLUMNS["nd_od"])).equals(
        pq.read_table(both, columns=list(GROUP_OUTPUT_COLUMNS["nd_od"]))
    )
    assert pq.read_table(folder / "targets.parquet").equals(pq.read_table(combined / "targets.parquet"))


def test_empty_dc_keeps_nulls_and_invalid_map_blocks_build(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    write_neighbor_maps(drive)
    build_recent_usage(drive, "2024-05")
    dc = drive / SOURCES["station_neighbors_dc"].pattern.format(month="2024-05")
    empty = duckdb.sql("FROM read_parquet(?) LIMIT 0", params=[str(dc)]).df()
    empty.to_parquet(dc, index=False)
    manifest = dc.with_name("manifest.json")
    info = json.loads(manifest.read_text())
    info["outputs"][dc.name] = checksum(dc)
    manifest.write_text(json.dumps(info))
    build_monthly_dataset(drive, out, "2024-05", ("dc",))
    quality = read_quality(next(out.rglob("quality.json")))
    assert quality["feature_rows"] == 31 * 144
    assert all(
        quality["feature_missing"][name]["pct"] == 100
        for name in GROUP_OUTPUT_COLUMNS["dc"]
    )
    build_monthly_dataset(drive, out, "2024-05", ("nd_dc",))
    nd = out / "features-nd_dc" / "2024-05"
    assert duckdb.sql("""
        SELECT count(nd_dc_return_sum_60m), max(nd_dc_rental_mapped_neighbors),
               max(nd_dc_return_active_neighbors_30m) FROM read_parquet(?)
    """, params=[str(nd / "features.parquet")]).fetchall() == [(0, 0, 0)]
    assert not json.loads((nd / "manifest.json").read_text(encoding="utf8"))["neighbor_nd"]["previous_month_available"]
    od = drive / SOURCES["station_neighbors_od"].pattern.format(month="2024-05")
    source = duckdb.sql("FROM read_parquet(?)", params=[str(od)]).df()
    for bad in (
        source.assign(history_end="2024-05"),
        source.assign(neighbor_station_no="2"),
    ):
        bad.to_parquet(od, index=False)
        with pytest.raises(ValueError, match="OD 매핑"):
            build_monthly_dataset(drive, out, "2024-05", ("od",))


def test_t4_partial_windows_preserve_recorded_zeros_and_exclude_future(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    previous = fixture_path(drive, f"{RENTAL_COUNTS}/2024-04.parquet")
    current = drive / RENTAL_COUNTS / "2024-05.parquet"
    write_rentals(drive, "2024-06")
    duckdb.sql("""
        SELECT '001' AS station_no, TIMESTAMP '2024-04-30 23:30' AS bucket_start_kst,
               3 AS rental_count, 0 AS return_count
    """).write_parquet(str(previous))
    duckdb.sql("""
        SELECT station_no, t::TIMESTAMP AS bucket_start_kst, r AS rental_count, b AS return_count
        FROM (VALUES ('1','2024-05-01 00:00',0,2), ('2','2024-05-01 00:10',7,7),
                     ('1','2024-05-01 00:20',0,0), ('1','2024-05-01 00:30',1,4),
                     ('1','2024-05-01 00:40',2,1), ('1','2024-05-01 00:50',100,10))
        AS v(station_no,t,r,b)
    """).write_parquet(str(current))
    inputs = find_month_inputs(drive, "2024-05")
    assert inputs.files["recent_t4"] == (previous, current)
    assert "rental10" not in inputs.files
    request = WorkflowRequest(
        str(drive), str(out), str(work_dir / "models"), str(work_dir / "tracking"),
        ("2024-05",), "2024-06", "2024-06", ("recent_t4",), True, 1,
    )
    prepare_month.fn(create_workflow(work_dir / "jobs", request), request, "2024-05")
    assert not (drive / RECENT_USAGE.format(month="2024-05")).exists()
    build_monthly_dataset(drive, out, "2024-05", ("recent_t4",))
    folder = out / "features-recent_t4/2024-05"
    cols = GROUP_OUTPUT_COLUMNS["recent_t4"]
    rows = duckdb.sql(
        f"SELECT {', '.join(cols)} FROM read_parquet(?) ORDER BY prediction_at_kst LIMIT 14",
        params=[str(folder / "features.parquet")],
    ).fetchall()
    empty = (None, None, 0)
    assert rows[0] == (*empty, 3, 0, 1, 3, 0, 1)
    assert rows[1] == (0, 2, 1, 0, 2, 1, 3, 2, 2)
    assert rows[3] == (*empty, 0, 2, 1, 3, 2, 2)
    assert rows[4] == (1, 4, 1, 1, 4, 1, 1, 6, 2)
    assert rows[5] == (2, 1, 1, 3, 5, 2, 3, 7, 3)
    assert rows[12] == empty * 3
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    assert meta["recent_t4"]["previous_month_available"]
    matching_sources(request, "2024-05", meta)
    assert previous.relative_to(drive).as_posix() in meta["source_files"]
    assert set(cols) <= read_quality(folder / "quality.json")["feature_missing"].keys()
    build_monthly_dataset(drive, out, "2024-05", ())
    base = out / "features-base/2024-05"
    assert pq.read_table(base / "targets.parquet").equals(pq.read_table(folder / "targets.parquet"))
    assert not set(cols).intersection(pq.read_schema(base / "features.parquet").names)


def test_t4_first_month_combines_with_strict_and_neighbor_features(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    build_recent_usage(drive, "2024-05")
    write_neighbor_maps(drive)
    keys = ("rental30", "recent_t4", "od")
    build_monthly_dataset(drive, out, "2024-05", keys)
    folder = out / feature_profile(keys) / "2024-05"
    meta = json.loads((folder / "manifest.json").read_text("utf8"))
    assert not meta["recent_t4"]["previous_month_available"]
    assert duckdb.sql("""
        SELECT rental_last_30m, recorded_rental_last_30m, recorded_slots_30m
        FROM read_parquet(?) WHERE station_no='1'
        AND prediction_at_kst IN ('2024-05-01 00:00', '2024-05-06 07:10')
        ORDER BY prediction_at_kst
    """, params=[str(folder / "features.parquet")]).fetchall() == [(None, None, 0), (None, 2, 1)]


def test_recent_usage_crosses_month_without_future_or_missing_buckets(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    previous = fixture_path(drive, f"{RENTAL_COUNTS}/2024-04.parquet")
    duckdb.sql("""
        SELECT '001' station_no, t bucket_start_kst, 1 rental_count, 2 return_count
        FROM range(TIMESTAMP '2024-04-30 23:00', TIMESTAMP '2024-05-01', INTERVAL '10 minutes') s(t)
    """).write_parquet(str(previous))
    current = drive / RENTAL_COUNTS / "2024-05.parquet"
    duckdb.sql("""
        SELECT station_no, t::TIMESTAMP bucket_start_kst, r rental_count, b return_count
        FROM (VALUES ('1','2024-05-01 00:00',7,0), ('2','2024-05-01 00:10',9,9),
                     ('1','2024-05-01 00:20',3,4), ('1','2024-05-01 00:30',1,0),
                     ('1','2024-05-01 00:40',2,1), ('1','2024-05-01 00:50',100,10))
        AS v(station_no,t,r,b)
    """).write_parquet(str(current))
    assert "rental10" not in find_month_inputs(drive, "2024-05").files
    request = WorkflowRequest(
        str(drive),
        str(out),
        str(work_dir / "models"),
        str(work_dir / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        RECENT_GROUPS,
        True,
        1,
    )
    job = create_workflow(work_dir / "jobs", request)
    prepare_month.fn(job, request, "2024-05")
    build_monthly_dataset(drive, out, "2024-05", RECENT_GROUPS)
    features = next(out.rglob("features.parquet"))
    rows = duckdb.sql(
        """
        SELECT rental_last_10m, return_last_10m, rental_last_30m, return_last_30m,
               rental_last_60m, return_last_60m FROM read_parquet(?)
        WHERE station_no='1' ORDER BY prediction_at_kst LIMIT 6
    """,
        params=[str(features)],
    ).fetchall()
    assert rows == [
        (1, 2, 3, 6, 6, 12),
        (7, 0, 9, 4, 12, 10),
        (None,) * 6,
        (3, 4, None, None, None, None),
        (1, 0, None, None, None, None),
        (2, 1, 6, 5, None, None),
    ]
    meta = json.loads(features.with_name("manifest.json").read_text(encoding="utf-8"))
    assert meta["source_files"].count(RECENT_USAGE.format(month="2024-05")) == 1
    assert meta["recent_usage"]["previous_month_available"]
    matching_sources(request, "2024-05", meta)
    build_monthly_dataset(drive, out, "2024-05", ("return30",))
    only = out / "features-return30/2024-05/features.parquet"
    cols = duckdb.sql("FROM read_parquet(?)", params=[str(only)]).columns
    assert [col for col in cols if "_last_" in col] == ["return_last_30m"]
    previous.unlink()
    with pytest.raises(ValueError, match="직전 이용량을 다시 정제"):
        build_monthly_dataset(drive, out, "2024-05", ("rental10",))


def test_recent_usage_confirmed_zeros_and_first_month(work_dir: Path):
    drive = work_dir / "drive"
    write_fixture(drive)
    path = build_recent_usage(drive, "2024-05")
    assert duckdb.sql(
        """
        SELECT rental_last_10m,rental_last_30m,rental_last_60m
        FROM read_parquet(?) ORDER BY prediction_at_kst LIMIT 1
    """,
        params=[str(path)],
    ).fetchall() == [(2, None, None)]
    for i, name in enumerate(TARGET_EVIDENCE_FILES):
        station = "'1' AS station_no," if i == 0 else ""
        duckdb.sql(f"""SELECT {station} TIMESTAMP '2024-05-06 06:10' AS start_kst,
                             TIMESTAMP '2024-05-06 07:10' AS end_kst""").write_parquet(
            str(fixture_path(drive, name))
        )
    assert "return60" not in find_month_inputs(drive, "2024-05").files
    build_recent_usage(drive, "2024-05", overwrite=True)
    assert duckdb.sql(
        """
        SELECT rental_last_10m,rental_last_30m,rental_last_60m,return_last_60m
        FROM read_parquet(?) ORDER BY prediction_at_kst DESC LIMIT 2
    """,
        params=[str(path)],
    ).fetchall() == [(2, 2, 2, 1), (0, 0, None, None)]


def test_capacity_distinguishes_zero_from_incomplete_counts() -> None:
    assert rack_count(0, 12, "LCD") == 0
    assert rack_count(15, None, "LCD,QR") is None
    assert rack_count(None, 12, "LCD") is None
    assert rack_count(10, 12, "") is None


def write_srtm(drive: Path) -> Path:
    path = fixture_path(drive, SOURCES["station_srtm"].pattern)
    duckdb.sql("""
        SELECT *, 37.5::DOUBLE AS latitude, 127.0::DOUBLE AS longitude FROM (VALUES
            ('2024-04', DATE '2024-05-01', '1', -3, 'ok'),
            ('2024-05', DATE '2024-05-05', '1', 0, 'ok'),
            ('2024-05', DATE '2024-05-05', '2', NULL, 'nodata'),
            ('2024-05', DATE '2024-05-06', '3', 99, 'ok')
        ) t(snapshot_month, available_from, station_no, elevation_m, elevation_status)
    """).write_parquet(str(path))
    return path


def test_srtm_optional_snapshot_switch_and_sharing(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    assert "srtm_elevation" not in find_month_inputs(drive, "2024-05").files
    with pytest.raises(ValueError, match="NASA SRTM"):
        build_monthly_dataset(drive, out, "2024-05", ("srtm_elevation",))
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-30,001,60,127,37.5,127.0\n"
        "2024-03,2024-05-10,001,60,127,37.5,127.0\n"
        "2024-05,2024-05-04,1,61,127,37.5,127.0\n"
        "2024-05,2024-05-04,2,61,127,37.5,127.0\n"
        "2024-05,2024-05-04,3,61,127,37.5,127.0\n",
        encoding="utf-8",
    )
    path = write_srtm(drive)
    assert find_month_inputs(drive, "2024-05").files["srtm_elevation"] == (path,)
    build_monthly_dataset(drive, out, "2024-05", ("srtm_elevation",))
    folder = out / "features-srtm_elevation/2024-05"
    rows = duckdb.sql(
        """SELECT station_no, srtm_elevation_m FROM read_parquet(?)
           WHERE prediction_at_kst IN ('2024-05-04 23:50', '2024-05-05 00:00')
           ORDER BY prediction_at_kst, station_no""",
        params=[str(folder / "features.parquet")],
    ).fetchall()
    assert rows == [("1", -3), ("1", 0), ("2", None), ("3", None)]
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert meta["feature_groups"] == ["srtm_elevation"]
    assert not meta["local_only"]
    assert {"path": SOURCES["station_srtm"].pattern, "sha256": checksum(path)} in meta["source_versions"]
    quality = read_quality(folder / "quality.json")
    assert quality["feature_missing"]["srtm_elevation_m"]["count"] == 27 * 144 * 2
    shared = publish_monthly_dataset(folder, out, drive)
    assert (shared / "features.parquet").is_file()


def test_local_only_srtm_and_corrected_coordinates(work_dir: Path):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    path = write_srtm(drive)
    path.with_name("manifest.json").write_text('{"local_only": true}', encoding="utf8")
    station = drive / STATION_SNAPSHOTS
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-30,001,60,127,37.5,127.0\n", encoding="utf8"
    )
    build_monthly_dataset(drive, out, "2024-05", ("srtm_elevation",))
    folder = out / "features-srtm_elevation/2024-05"
    assert json.loads((folder / "manifest.json").read_text("utf8"))["local_only"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_monthly_dataset(folder, out, drive)
    station.write_text(station.read_text("utf8").replace("37.5", "37.6"), encoding="utf8")
    assert "srtm_elevation" not in find_month_inputs(drive, "2024-05").files


@pytest.mark.parametrize("restriction", ["raw", "processed", "parquet", None])
def test_custom_srtm_sharing_follows_input_restrictions(work_dir: Path, restriction):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    table = write_srtm(drive)
    reports = {
        "processed": table.with_name("manifest.json"),
        "raw": fixture_path(drive, "raw/terrain/srtm/SRTMGL1.003/manifest.json"),
    }
    for label, path in reports.items():
        path.write_text(json.dumps({"local_only": restriction == label}), encoding="utf8")
    if restriction == "parquet":
        data = pq.read_table(table).replace_schema_metadata({b"local_only": b"true"})
        pq.write_table(data, table)
    recipe = CustomFeature(
        "대여소 위도",
        (table.relative_to(drive).as_posix(),),
        "station",
        ("station_no",),
        "available_from",
        ("latitude",),
        1440,
    )
    key = register_custom_feature(drive, recipe)
    build_monthly_dataset(drive, out, "2024-05", (key,))
    folder = out / f"features-{key}/2024-05"
    info = json.loads((folder / "manifest.json").read_bytes())
    assert info["local_only"] is (restriction is not None)
    for path in reports.values():
        assert {
            "path": path.relative_to(drive).as_posix(),
            "sha256": checksum(path),
        } in info["source_versions"]
    if restriction is None:
        shared = publish_monthly_dataset(folder, out, drive)
        assert (shared / "features.parquet").is_file()
    else:
        with pytest.raises(ValueError, match="로컬 전용"):
            publish_monthly_dataset(folder, out, drive)
        assert not (drive / "training_sets").exists()


def test_calendar_and_capacity_use_prediction_day_and_published_snapshot(
    work_dir: Path,
) -> None:
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,source_file\n"
        "2024-04,2024-04-30,001,60,127,old.csv\n"
        "2024-05,2024-05-04,1,61,127,new.xlsx\n"
        "2024-05,2024-05-04,2,61,127,new.xlsx\n",
        encoding="utf-8",
    )
    raw = fixture_path(drive, "raw/bike/seoul/station/old.csv")
    raw.write_text("번호,,,운영방식\n,LCD,QR,\n001,10,12,QR\n", encoding="cp949")
    book = Workbook()
    book.active.append(["번호", None, None, "운영\n방식"])
    book.active.append([None, "LCD", "QR", None])
    book.active.append([1, 10, 12, "LCD,QR"])
    book.active.append([2, None, None, "QR"])
    book.save(raw.with_name("new.xlsx"))
    assert "capacity" not in find_month_inputs(drive, "2024-05").files
    build_capacity(drive)
    groups = ("month", "season", "weekend", "capacity")
    build_monthly_dataset(drive, out, "2024-05", groups)
    features, _ = output_profiles(out)["features-month-season-weekend-capacity"][
        "2024-05"
    ]
    rows = duckdb.sql(
        """SELECT station_no, month_of_year, season, is_weekend, rack_count
           FROM read_parquet(?) WHERE prediction_at_kst IN
           ('2024-05-04 23:50', '2024-05-05 00:00', '2024-05-06 00:00')
           ORDER BY prediction_at_kst, station_no""",
        params=[str(features)],
    ).fetchall()
    assert rows == [
        ("1", 5, 1, True, 12),
        ("1", 5, 1, True, 22),
        ("2", 5, 1, True, None),
        ("1", 5, 1, False, 22),
        ("2", 5, 1, False, None),
    ]
    metadata = json.loads(
        features.with_name("manifest.json").read_text(encoding="utf-8")
    )
    assert STATION_CAPACITY in metadata["source_files"]
    assert metadata["feature_groups"] == list(groups)
    assert (
        read_quality(features.with_name("quality.json"))["feature_missing"][
            "rack_count"
        ]["count"]
        == 27 * 144
    )
    # 기준판이 갱신됐지만 거치대 표에는 이전 월만 있을 때 잘못된 값으로 대체하지 않습니다.
    capacity = drive / STATION_CAPACITY
    old = capacity.read_text(encoding="utf-8-sig").splitlines()[:2]
    capacity.write_text("\n".join(old) + "\n", encoding="utf-8")
    assert "capacity" not in find_month_inputs(drive, "2024-06").files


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
        "usual_pf",
        "recent_t4",
        "month",
        "season",
        "weekend",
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
                        ('2', '2024-05-06 07:10'), ('0001', '2024-05-07 10:00'),
                        ('0001', '2024-05-07 10:10'), ('0001', '2024-05-07 10:20'))
                AS rows(station_no, t)"""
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
    assert labels(missing_evidence, "2024-05-07 10:00") == [("1", 3, 0, None, None)]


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


def test_catalog_discovers_new_folders_and_shared_training_sets(work_dir: Path) -> None:
    drive = work_dir / "drive"
    output = work_dir / "output"
    write_fixture(drive)
    for relative in ("raw/new/2024/measures.csv", "processed/new/2024/ready.csv"):
        fixture_path(drive, relative).write_text("value\n5\n", encoding="utf-8")
    fixture_path(drive, "processed/.pending/partial.csv").touch()
    shared = drive / "training_sets"
    build_monthly_dataset(drive, shared, "2024-05", ())

    entries = list_datasets(drive, output)
    discovered = {entry.name: entry for entry in entries if not entry.registered}
    assert set(discovered) == {"raw/new", "processed/new"}
    assert preview_row(discovered["raw/new"].files[0])[1] == {"value": "5"}
    assert "new" not in find_month_inputs(drive, "2024-05").files
    assert len([entry for entry in entries if "공유 Drive" in entry.name]) == 2
    assert (
        len([entry for entry in list_datasets(drive, shared) if entry.kind == "학습"])
        == 2
    )


def test_publish_keeps_existing_version_and_waits_for_quality_file(
    work_dir: Path,
) -> None:
    drive, output = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    build_monthly_dataset(drive, output, "2024-05", ())
    folder = output / "features-base" / "2024-05"
    shared = publish_monthly_dataset(folder, output, drive)
    assert shared == drive / "training_sets" / "features-base" / "2024-05"
    assert publish_monthly_dataset(folder, output, drive) == shared
    assert publish_monthly_dataset(shared, drive / "training_sets", drive) == shared
    quality = (shared / "quality.json").read_bytes()
    (shared / "quality.json").unlink()
    assert not output_profiles(drive / "training_sets", shared=True)
    (shared / "quality.json").write_bytes(quality)

    manifest = folder / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(
        json.dumps({**metadata, "code": {"commit": "other"}}), encoding="utf-8"
    )
    with pytest.raises(FileExistsError, match="같은 월·피처 조합"):
        publish_monthly_dataset(folder, output, drive)
    assert (
        json.loads((shared / "manifest.json").read_text(encoding="utf-8")) == metadata
    )


def test_dashboard_shares_new_and_legacy_datasets_for_another_pc(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive, output = work_dir / "drive", work_dir / "creator"
    write_fixture(drive)
    write_rentals(drive, "2024-04")
    build_profile(drive, "2024-05")
    build_recent_usage(drive, "2024-05")
    write_neighbor_maps(drive)
    write_pressure(drive, 2024, "(108, '2024-05-05 23:00', 1007, 'normal')")
    write_srtm(drive)
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-30,001,60,127,37.5,127.0\n", encoding="utf8"
    )
    fixture_path(drive, STATION_CAPACITY).write_text(
        "snapshot_month,portal_modified_date,station_no,rack_count\n"
        "2024-04,2024-04-30,1,15\n",
        encoding="utf-8",
    )
    write_rentals(drive, "2024-06")
    with gzip.open(
        drive / WEATHER_FILES.format(year=2024), "at", encoding="utf-8"
    ) as stream:
        stream.write("2024-06-06T06:00:00+09:00,60,127,15.0,0,62,1.2\n")
    build_monthly_dataset(drive, output, "2024-06", ("holidays", "weather"))
    legacy = output / "features-holidays-weather-wx2" / "2024-06"
    manifest = legacy / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    del metadata["quality_file"]
    del metadata["dataset_id"]
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    (legacy / "quality.json").unlink()

    def creator() -> None:
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, output, region, lambda _: None, lambda *_: None)

    async def check_creator() -> None:
        async with user_simulation(creator) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=30)
            [month] = user.find(kind=ui.select, content="생성할 월").elements
            with user:
                month.set_value("2024-05")
            await user.should_see(kind=ui.checkbox, content="거치대 수", retries=30)
            await user.should_see("생성 후 품질 검사에서 결측률을 확인하세요.")
            options = {box.text: box for box in user.find(kind=ui.checkbox).elements}
            assert [label for label in options if "고도" in label] == [
                FEATURE_LABELS["srtm_elevation"]
            ]
            for label in (
                "월",
                "계절",
                "주말 여부",
                "거치대 수",
                FEATURE_LABELS["srtm_elevation"],
                "평소 대여량",
                "평소 반납량",
                FEATURE_LABELS["usual_pf"],
                "출퇴근 순유입량",
                "직전 10분 대여량",
                "직전 10분 반납량",
                "직전 30분 대여량",
                "직전 30분 반납량",
                "직전 60분 대여량",
                "직전 60분 반납량",
                FEATURE_LABELS["recent_t4"],
                FEATURE_LABELS["pressure"],
                *(FEATURE_LABELS[key] for key in ND_GROUPS),
                *(FEATURE_LABELS[key] for key in ("sd", "od", "dc")),
            ):
                box = options[label]
                assert box.enabled and not box.value
                with user:
                    box.set_value(True)
                    box.set_value(False)
            [build] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            for _ in range(30):
                if build.enabled:
                    break
                await asyncio.sleep(0.1)
            assert build.enabled
            user.find(kind=ui.button, content="월별 데이터셋 생성").click()
            await user.should_see("Drive 공유 완료", retries=60)
            for _ in range(60):
                if options["월"].is_deleted and month.enabled:
                    break
                await asyncio.sleep(0.1)
            [current] = user.find(kind=ui.checkbox, content="거치대 수").elements
            assert current is not options["거치대 수"] and current.enabled
            user.find(kind=ui.button, content="2024-06 학습 피처").click()
            await user.should_see("Drive에 공유", retries=30)
            user.find(kind=ui.button, content="Drive에 공유").click()
            await user.should_see(
                "2024-06 학습 피처 · 공휴일 + 격자 날씨 실황 · 기상 보완 v2 · 공유 Drive", retries=30
            )

    asyncio.run(check_creator())
    shared = drive / "training_sets"
    assert (shared / "features-holidays-weather-wx2" / "2024-05" / "quality.json").is_file()
    assert not (
        shared / "features-holidays-weather-wx2" / "2024-06" / "quality.json"
    ).exists()
    trained_from = []

    def train(dataset_dir, models_dir, selection, **kwargs):
        trained_from.append((dataset_dir, selection.training))

    monkeypatch.setattr(dashboard_ui, "train_model_c", train)

    def teammate() -> None:
        dashboard_ui.dashboard(
            drive, work_dir / "teammate", work_dir / "models", work_dir / "jobs"
        )

    async def check_teammate() -> None:
        async with user_simulation(teammate) as user:
            await user.open("/")
            [choice] = user.find(marker="training-horizon").elements
            with user:
                choice.set_value(60)
            [tabs] = user.find(kind=ui.tabs).elements
            with user:
                tabs.set_value("training")
            await user.should_see(kind=ui.select, content="학습셋 위치", retries=50)
            [location] = user.find(kind=ui.select, content="학습셋 위치").elements
            assert location.value == str(shared)
            user.find(kind=ui.checkbox, content="2024-05").click()
            with user:
                for label in ("검증 시작 월", "검증 종료 월"):
                    [field] = user.find(kind=ui.select, content=label).elements
                    field.set_value("2024-06")
            user.find(kind=ui.button, content="학습 시작").click()
            for _ in range(30):
                if trained_from:
                    break
                await asyncio.sleep(0.1)

    asyncio.run(check_teammate())
    assert trained_from == [(shared, ("2024-05",))]


def test_explicit_drive_switch_from_local_elevation(work_dir: Path) -> None:
    drive, local = work_dir / "drive", work_dir / "local"
    write_fixture(drive)
    build_monthly_dataset(drive, local, "2024-05", ())
    publish_monthly_dataset(local / "features-base/2024-05", local, drive)
    (local / "features-base").rename(local / "features-elevation")
    shared = drive / "training_sets"

    def page():
        dashboard_ui.dashboard(drive, local, work_dir / "models", work_dir / "jobs")

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [choice] = user.find(marker="training-horizon").elements
            with user:
                choice.set_value(60)
            [tabs] = user.find(kind=ui.tabs).elements
            with user:
                tabs.set_value("training")
            await user.should_see(kind=ui.select, content="학습셋 위치", retries=50)
            [field] = user.find(kind=ui.select, content="학습셋 위치").elements
            assert field.value == str(local)
            with user:
                field.set_value(str(shared))
            [updated] = user.find(kind=ui.select, content="학습셋 위치").elements
            assert updated.value == str(shared)

    asyncio.run(check())


def test_registered_features_use_only_available_observations(work_dir: Path) -> None:
    drive, output = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    stations = ("raw/visitors/may.csv", "raw/visitors/more.csv")
    for path, rows in zip(
        stations,
        (
            "001,2024-05-05T22:05:00Z,0,120\n",
            "01,2024-05-06 07:33,9,180\n",
        ),
        strict=True,
    ):
        fixture_path(drive, path).write_text(
            "대여소,공개시각,방문 수,체류 길이\n" + rows, encoding="utf-8"
        )
    grid = "processed/extra/grid.parquet"
    duckdb.sql(
        "SELECT 60 AS x, 127 AS y, TIMESTAMP '2024-05-06 07:00' AS ts, 25 AS scalar"
    ).write_parquet(str(fixture_path(drive, grid)))
    recipes = (
        CustomFeature(
            "주변 방문자",
            stations,
            "station",
            ("대여소",),
            "공개시각",
            ("방문 수", "체류 길이"),
            15,
        ),
        CustomFeature("격자 수치", (grid,), "grid", ("x", "y"), "ts", ("scalar",), 60),
    )
    groups = tuple(register_custom_feature(drive, feature) for feature in recipes)
    assert register_custom_feature(drive, recipes[0]) == groups[0]
    assert load_custom_features(drive) == {feature.key: feature for feature in recipes}
    assert set(groups) <= find_month_inputs(drive, "2024-05").files.keys()
    assert groups[0] in find_month_inputs(drive, "2024-06").custom_errors
    build_monthly_dataset(drive, output, "2024-05", (*groups, "weather"))
    [(profile, months)] = output_profiles(output).items()
    assert profile.startswith("features-weather-custom_")
    features, _ = months["2024-05"]
    fields = ", ".join(
        f'"{name}"' for feature in recipes for name in feature.output_columns
    )
    with duckdb.connect() as db:
        result = db.execute(
            f"""
            SELECT {fields} FROM read_parquet(?)
            WHERE prediction_at_kst BETWEEN '2024-05-06 07:00' AND '2024-05-06 07:40'
            ORDER BY prediction_at_kst
            """,
            [str(features)],
        ).fetchall()
    assert result == [
        (None, None, 25.0),
        (0.0, 120.0, 25.0),
        (0.0, 120.0, 25.0),
        (None, None, 25.0),
        (9.0, 180.0, 25.0),
    ]
    manifest = json.loads(
        features.with_name("manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["custom_features"][groups[0]]["values"] == ["방문 수", "체류 길이"]
    assert (
        recipes[0].definition(drive).relative_to(drive).as_posix()
        in manifest["source_files"]
    )
    assert set(stations) <= set(manifest["source_files"])
    assert any(
        "주변 방문자" in entry.name
        for entry in list_datasets(drive, output)
        if entry.kind == "학습"
    )


def test_registered_features_reject_ambiguous_station_times(work_dir: Path) -> None:
    drive, output = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    relative = "processed/other/example.csv"
    fixture_path(drive, relative).write_text(
        "station_no,available_at_kst,value\n001,2024-05-06 07:00,1\n1,2024-05-06 07:00,2\n",
        encoding="utf-8",
    )
    feature = CustomFeature(
        "중복 관측",
        (relative,),
        "station",
        ("station_no",),
        "available_at_kst",
        ("value",),
        60,
    )
    key = register_custom_feature(drive, feature)
    with pytest.raises(ValueError, match="같은 키·사용 가능 시각"):
        build_monthly_dataset(drive, output, "2024-05", (key,))
    (drive / relative).write_text(
        "station_no,available_at_kst,value\n99999,2024-05-06 07:00,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="학습셋에 연결되는 값이 없습니다"):
        build_monthly_dataset(drive, output, "2024-05", (key,))
    assert not output_profiles(output)


def test_regional_catalog_keeps_sources_and_recipe_names_separate(
    work_dir: Path,
) -> None:
    drive, output = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    make_source = "station_no,available_at_kst,value\n001,2024-05-06 07:00,3\n"
    seoul = "raw/sample/seoul.csv"
    daejeon = "regions/daejeon/processed/station.csv"
    sejong = "regions/sejong/nationwide/values.csv"
    for name in (
        seoul,
        daejeon,
        sejong,
        "raw/bike/nationwide/daily_usage/daejeon/2024/05/legacy.csv",
    ):
        fixture_path(drive, name).write_text(make_source, encoding="utf-8")
    raw = fixture_path(
        drive, "regions/daejeon/nationwide/daily_usage/2024/05/page_0001.json.gz"
    )
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "header": {"resultCode": "00"},
                "body": {"item": [{"station": "A", "trips": 3}]},
            },
            stream,
        )
    recipes = {}
    for region, name in (("seoul", seoul), ("daejeon", daejeon)):
        recipe = CustomFeature(
            "지역 이용량",
            (name,),
            "station",
            ("station_no",),
            "available_at_kst",
            ("value",),
            60,
            region,
        )
        recipes[region] = register_custom_feature(drive, recipe)
    with pytest.raises(ValueError, match="선택한 지역"):
        register_custom_feature(
            drive,
            CustomFeature(
                "다른 지역",
                (sejong,),
                "station",
                ("station_no",),
                "available_at_kst",
                ("value",),
                60,
                "daejeon",
            ),
        )
    build_monthly_dataset(drive, output, "2024-05", (recipes["seoul"],))
    assert region_options(drive) == {"seoul": "서울", "daejeon": "대전"}
    assert set(load_custom_features(drive)) == {recipes["seoul"]}
    assert set(load_custom_features(drive, region="daejeon")) == {recipes["daejeon"]}
    assert recipes["daejeon"] not in find_month_inputs(drive, "2024-05").files
    seoul_paths = {
        path for entry in list_datasets(drive, output) for path in entry.files
    }
    assert drive / seoul in seoul_paths
    assert not any("daejeon" in path.parts for path in seoul_paths)
    entries = list_datasets(drive, output, region="daejeon")
    assert {entry.kind for entry in entries} == {"원본", "정제"}
    assert {path for entry in entries for path in entry.files} == {
        drive / daejeon,
        raw,
        drive / HOLIDAY_FILES.format(year=2024),
    }
    assert next(entry for entry in entries if raw in entry.files).registered
    assert preview_row(raw)[1] == {"station": "A", "trips": 3}


def test_region_options_ignore_other_drive_folders(tmp_path: Path) -> None:
    assert region_options(None) == {"seoul": "서울"}
    regions = tmp_path / "regions"
    (regions / "changwon").mkdir(parents=True)
    (regions / "new_city").mkdir()
    assert region_options(tmp_path) == {"seoul": "서울"}
    (regions / "daejeon").mkdir()
    assert region_options(tmp_path) == {"seoul": "서울", "daejeon": "대전"}


def test_month_quality_rejects_duplicate_feature_keys(work_dir: Path) -> None:
    write_fixture(work_dir)
    station = work_dir / STATION_SNAPSHOTS
    content = station.read_text(encoding="utf-8")
    station.write_text(content + content.splitlines()[1] + "\n", encoding="utf-8")
    out = work_dir / "out"
    with pytest.raises(ValueError, match="중복 대여소·시각 키"):
        build_monthly_dataset(work_dir, out, "2024-05", ())
    assert not output_profiles(out)


def write_sdot_fixture(drive: Path) -> tuple[Path, Path, Path]:
    write_rentals(drive, "2024-05")
    fixture_path(drive, STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-29,001,60,127,37.55,126.95\n"
        "2024-04,2024-04-29,002,60,127,37.58,126.95\n",
        encoding="utf-8",
    )
    locations = fixture_path(
        drive, "raw/population/seoul/sdot/sensor_locations/locations_240401.xlsx"
    )
    workbook = Workbook()
    workbook.active.append(["방문자 센서코드", "위도", "경도"])
    workbook.active.append([3001, 37.55, 126.95])
    workbook.save(locations)
    workbook.close()
    raw = "raw/population/seoul/sdot/foot_traffic/2024"
    header = "시리얼,측정시간,방문자수,등록일\n"
    observed = fixture_path(drive, f"{raw}/S-DoT_WALK_2024.04.10-04.16.csv")
    observed.write_text(
        header
        + "00003001,2024-04-15_07:01:00,0,2024-04-15 07:45:00\n"
        + "00003001,2024-04-15 07:05:00,99,2024-05-01 00:00:00\n",
        encoding="cp949",
    )
    fixture_path(drive, f"{raw}/S-DoT_WALK_2024.04.22-04.28.csv").write_text(
        header + "00003001,2024-04-22 07:01:00,99,2024-04-22 08:00:00\n",
        encoding="cp949",
    )
    processed = (drive / SDOT_FEATURE_FILE.format(month="2024-05")).parent.parent
    return processed, locations, observed


def test_sdot_uses_prior_published_data_and_keeps_observed_zero(work_dir: Path) -> None:
    drive = work_dir / "drive"
    processed, locations, observed = write_sdot_fixture(drive)
    with pytest.raises(ValueError, match="위치 기준판"):
        build_foot_traffic(drive, "2024-04", processed)
    assert "population_sdot" not in find_month_inputs(drive, "2024-05").files
    month = build_foot_traffic(drive, "2024-05", processed)
    with pytest.raises(FileExistsError):
        build_foot_traffic(drive, "2024-05", processed)
    inputs = find_month_inputs(drive, "2024-05")
    assert inputs.files["population_sdot"] == (
        month / "features.parquet",
        month / "manifest.json",
    )
    entries = list_datasets(drive, work_dir / "out")
    source = next(
        item for item in entries if item.name == SOURCES["sdot_measurements"].name
    )
    assert source.period == "2024-04-10 ~ 2024-04-28"
    assert preview_row(locations)[1]["방문자 센서코드"] == 3001
    out = work_dir / "out"
    build_monthly_dataset(drive, out, "2024-05", ("population_sdot",))
    features, _ = output_profiles(out)["features-population_sdot"]["2024-05"]
    with duckdb.connect() as db:
        result = db.execute(
            """
            SELECT station_no, sdot_avg_visitors, sdot_observation_count
            FROM read_parquet(?)
            WHERE prediction_at_kst = TIMESTAMP '2024-05-06 07:00'
            ORDER BY station_no
            """,
            [str(features)],
        ).fetchall()
    assert result == [("1", 0.0, 1), ("2", None, None)]

    request = WorkflowRequest(
        str(drive),
        str(out),
        str(work_dir / "models"),
        str(work_dir / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        ("population_sdot",),
        True,
        1,
    )
    job = create_workflow(work_dir / "jobs", request)
    prior = json.loads((features.parent / "manifest.json").read_text(encoding="utf-8"))
    marker = month / SDOT_PENDING
    marker.touch()
    assert "population_sdot" not in find_month_inputs(drive, "2024-05").files
    (month / "features.parquet").unlink()
    prepare_month.fn(job, request, "2024-05")
    assert job.read()["steps"]["prepare:2024-05"]["status"] == "completed"
    assert not marker.exists()
    prepare_month.fn(job, request, "2024-05")
    assert job.read()["steps"]["prepare:2024-05"]["status"] == "reused"
    matching_sources(request, "2024-05", prior)

    observed.write_text(
        "시리얼,측정시간,방문자수,등록일\n"
        "00003001,2024-04-15 07:01:00,12,2024-04-15 07:45:00\n",
        encoding="cp949",
    )
    prepare_month.fn(job, request, "2024-05")
    assert job.read()["steps"]["prepare:2024-05"]["status"] == "completed"
    with pytest.raises(ValueError, match="기존 학습셋의 입력 버전"):
        matching_sources(request, "2024-05", prior)
    build_monthly_dataset(
        drive, work_dir / "regenerated", "2024-05", ("population_sdot",)
    )
    [regenerated, _] = output_profiles(work_dir / "regenerated")[
        "features-population_sdot"
    ]["2024-05"]
    assert duckdb.sql(
        "SELECT max(sdot_avg_visitors) FROM read_parquet(?)", params=[str(regenerated)]
    ).fetchall() == [(12.0,)]


def test_sdot_recovers_incomplete_location_metadata(work_dir: Path) -> None:
    drive = work_dir / "drive"
    processed, locations, _ = write_sdot_fixture(drive)
    internal = locations.with_name("explicit_locations.xlsx")
    copyfile(locations, internal)
    published = date(2024, 4, 2)
    month = build_foot_traffic(
        drive, "2024-05", processed, locations=internal, published=published
    )
    manifest = month / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert metadata["locations_override"] == internal.relative_to(drive).as_posix()
    assert not refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=True)
    del metadata["location_publication_date"]
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    assert refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=True)
    recovered = json.loads(manifest.read_text(encoding="utf-8"))
    assert recovered["location_publication_date"] == "2024-04-01"
    assert "locations_override" not in recovered

    external = work_dir / "external_locations.xlsx"
    copyfile(locations, external)
    build_foot_traffic(
        drive,
        "2024-05",
        processed,
        locations=external,
        published=published,
        refresh=True,
    )
    assert not refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=True)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    del metadata["location_publication_date"]
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(
        ValueError, match="--locations-file.*--locations-published.*--refresh"
    ):
        refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=True)


@pytest.mark.parametrize("pending", [True, False])
def test_sdot_rechecks_publication_after_discovering_inputs(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch, pending: bool
) -> None:
    drive = work_dir / "drive"
    processed, _, _ = write_sdot_fixture(drive)
    month = build_foot_traffic(drive, "2024-05", processed)
    find_inputs = monthly_builder.find_month_inputs

    def change_after_discovery(*args, **kwargs):
        inputs = find_inputs(*args, **kwargs)
        if pending:
            (month / SDOT_PENDING).touch()
        else:
            features, _ = inputs.files["population_sdot"]
            replacement = month / "replacement.parquet"
            duckdb.sql(
                "SELECT * REPLACE (sdot_avg_visitors + 1 AS sdot_avg_visitors) FROM read_parquet(?)",
                params=[str(features)],
            ).write_parquet(str(replacement))
            replacement.replace(features)
        return inputs

    monkeypatch.setattr(monthly_builder, "find_month_inputs", change_after_discovery)
    stages = []
    out = work_dir / "out"
    with pytest.raises(ValueError, match="S-DoT 갱신" if pending else "S-DoT.*체크섬"):
        build_monthly_dataset(
            drive, out, "2024-05", ("population_sdot",), progress=stages.append
        )
    assert stages == [BuildStage.INPUTS]
    assert not output_profiles(out)


def test_dem_excluded_from_new_datasets_and_legacy_outputs_stay_local(work_dir: Path):
    from ai_backend.training.study_sharing import publish_study

    drive, output = work_dir / "drive", work_dir / "local" / "training_sets"
    write_fixture(drive)
    assert "elevation" not in FEATURE_LABELS
    assert "elevation" not in find_month_inputs(drive, "2024-05").files
    with pytest.raises(ValueError, match="elevation"):
        build_monthly_dataset(drive, output, "2024-05", ("elevation",))
    request = WorkflowRequest(
        str(drive),
        str(output),
        str(work_dir / "models"),
        str(work_dir / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        ("elevation",),
        False,
    )
    with pytest.raises(ValueError, match="학습 피처"):
        create_workflow(work_dir / "jobs", request)
    build_monthly_dataset(drive, output, "2024-05", ("month",))
    new = output / "features-month" / "2024-05"
    assert "elevation_m" not in pq.read_schema(new / "features.parquet").names
    assert "dem/" not in (new / "manifest.json").read_text(encoding="utf8")

    # 고도 선택을 없앤 뒤에도 기존 산출물의 표시와 공유 차단은 유지한다.
    folder = output / "features-elevation" / "2024-05"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text('{"month":"2024-05","local_only":true}')
    assert "고도" in profile_label(folder.parent.name)
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_monthly_dataset(folder, output, drive)
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_study(drive, {"profile": folder.parent.name})
    assert not (drive / "training_sets").exists()


@pytest.mark.parametrize("estimated", [False, True])
def test_long_feature_profile_round_trip(tmp_path, estimated):
    from ai_backend.drive.job_schema import Training
    from ai_backend.features.dataset_catalog import profile_groups

    groups = tuple(FEATURE_LABELS)
    profile = feature_profile(groups, include_estimated_zeros=estimated)
    assert profile.startswith("features-set_") and len(profile.encode()) <= 255
    assert profile.endswith("-estimated_zero_v2") == estimated
    assert feature_profile(("month",)) == "features-month"
    request = WorkflowRequest(
        "drive", "datasets", "models", "tracking", ("2025-01",), "2025-02",
        "2025-02", tuple(reversed(groups)), False, include_estimated_zeros=estimated,
    )
    assert request.profile == profile
    assert feature_profile(groups + ("custom_0123456789abcdef",), include_estimated_zeros=estimated) != profile
    Training(
        algorithm="lightgbm", profile=profile,
        training_months=("2025-01",), validation_months=("2025-02",),
    )
    folder = tmp_path / profile / "2025-01"
    folder.mkdir(parents=True)
    for filename in ("features.parquet", "targets.parquet"):
        (folder / filename).touch()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"month": folder.name, "feature_groups": groups}))
    months = output_profiles(tmp_path, shared=True)[profile]
    assert profile_groups(profile, months) == groups
    assert FEATURE_LABELS["month"] in profile_label(profile, months=months)
    manifest.write_text('{"feature_groups":["month"]}')
    assert not profile_groups(profile, months)
    assert "피처 조합" in profile_label(profile, months=months)


def test_weather_workflow_publishes_beside_legacy_month(work_dir):
    from ai_backend.flows.training_pipeline import (
        generate_month,
        share_month,
        verify_month,
    )

    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    month = "2024-05"
    request = WorkflowRequest(
        str(drive), str(out), str(work_dir / "models"), str(work_dir / "tracking"),
        (month,), "2024-06", "2024-06", ("weather",), False,
    )
    job = create_workflow(work_dir / "jobs", request)
    shared = drive / "training_sets"
    for root in (out, shared):
        old = root / "features-weather" / month
        old.mkdir(parents=True)
        (old / "manifest.json").write_text('{"policy":"old"}')

    assert request.profile == "features-weather-wx2"
    assert feature_profile(("precipitation", "pressure")) == "features-precipitation-pressure-wx2-pa1"
    assert profile_label(request.profile) != profile_label("features-weather")
    for _ in range(2):
        generate_month.fn(job, request, month)
        dataset_id = verify_month.fn(job, request, month)
        share_month.fn(job, request, month, dataset_id)
    for root in (out, shared):
        assert (root / "features-weather" / month / "manifest.json").read_text() == '{"policy":"old"}'
        current = root / request.profile / month / "manifest.json"
        assert json.loads(current.read_text(encoding="utf8"))["dataset_id"] == dataset_id


@pytest.mark.parametrize("has_precipitation", [False, True])
def test_default_cli_keeps_legacy_month_out_of_new_weather_profile(
    work_dir, monkeypatch, has_precipitation
):
    import sys

    from ai_backend.features.registry import DEFAULT_FEATURES

    drive, out = work_dir / "drive", work_dir / "output"
    write_fixture(drive)
    old = out / "2024-04"
    old.mkdir(parents=True)
    for name in ("features.parquet", "targets.parquet"):
        (old / name).write_bytes(b"old")
    if has_precipitation:
        with gzip.open(
            fixture_path(drive, PRECIPITATION_FILES.format(year=2024)), "wt", encoding="utf-8"
        ) as stream:
            stream.write("observed_at_kst,nx,ny,precipitation_type\n2024-05-06T06:00:00+09:00,60,127,0\n")
    monkeypatch.setattr(sys, "argv", [
        "build_monthly_dataset", "--drive-root", str(drive),
        "--output-dir", str(out), "--month", "2024-05",
    ])
    monthly_builder.main()
    profile = feature_profile(DEFAULT_FEATURES)
    assert profile.endswith("-wx2")
    profiles = output_profiles(out)
    assert set(profiles["legacy"]) == {"2024-04"}
    assert (old / "features.parquet").read_bytes() == b"old"
    features, _ = profiles[profile]["2024-05"]
    meta = json.loads(features.with_name("manifest.json").read_text(encoding="utf-8"))
    assert meta["feature_groups"] == list(DEFAULT_FEATURES)
    assert meta["missing_optional_groups"] == ([] if has_precipitation else ["precipitation"])
    assert meta["weather_fallback"]["policy"] == "seoul_hourly_repair_v2"
    assert profile != feature_profile(("holidays", "weather"))



def test_seoul_monthly_batches_keep_order_values_and_progress(work_dir, monkeypatch):
    drive = work_dir / "drive"
    write_fixture(drive)
    # 번호는 숫자가 아닌 정규화된 문자열 순서다. 기준판이 바뀌어도 같은
    # 번호의 월 전체가 한 번만 처리되고 미적용 기준판은 분모에서 빠진다.
    with (drive / STATION_SNAPSHOTS).open("a", encoding="utf-8") as stream:
        stream.write(
            "2024-04,2024-04-30,010,60,127\n"
            "2024-04,2024-04-30,002,60,127\n"
            "2024-05,2024-05-15,001,61,127\n"
            "2024-05,2024-05-15,010,60,127\n"
            "2024-05,2024-05-15,002,60,127\n"
            "2024-06,2024-06-01,009,61,127\n"
        )
    groups = ("month", "season", "weekend", "holidays", "weather")
    profile = feature_profile(groups)
    events = []
    outputs = []
    for size in (100, 2):
        monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", str(size))
        monkeypatch.setenv("MODUTA_DUCKDB_MEMORY_LIMIT", "256MB")
        monkeypatch.setenv("MODUTA_DUCKDB_THREADS", "1")
        output = work_dir / str(size)
        events.clear()
        rows, _ = build_monthly_dataset(
            drive,
            output,
            "2024-05",
            groups,
            progress=events.append,
            batch_progress=events.append,
        )
        assert rows == 3 * 31 * 144
        outputs.append(output / profile / "2024-05")

    progress = events[
        events.index(BuildStage.FEATURES) + 1 : events.index(BuildStage.TARGETS)
    ]
    assert [(e.completed, e.total) for e in progress] == [(0, 3), (2, 3), (3, 3)]
    assert progress[1].fraction == pytest.approx(2 / 3)
    assert "2/2 배치 완료" in progress[-1].label
    assert events[events.index(BuildStage.QUALITY) - 1].fraction == 1
    for name in ("features.parquet", "targets.parquet"):
        expected, actual = [pq.read_table(folder / name) for folder in outputs]
        assert expected.equals(actual)
    features = pq.read_table(outputs[1] / "features.parquet")
    assert features["station_no"].to_pylist()[:: 31 * 144] == ["1", "10", "2"]
    assert features["nx"][15 * 144 - 1].as_py() == 60
    assert features["nx"][15 * 144].as_py() == 61
    reports = [read_quality(folder / "quality.json") for folder in outputs]
    for report in reports:
        report.pop("dataset_id")
    assert reports[0] == reports[1]


def test_seoul_batch_failure_never_publishes_partial_month(work_dir, monkeypatch):
    write_fixture(work_dir)
    monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", "1")
    output = work_dir / "output"

    def stop(event):
        if event.completed:
            raise OSError("배치 쓰기 중단")

    with pytest.raises(OSError, match="배치 쓰기 중단"):
        build_monthly_dataset(work_dir, output, "2024-05", (), batch_progress=stop)
    assert not (output / feature_profile(()) / "2024-05").exists()
    assert build_monthly_dataset(work_dir, output, "2024-05", ())[0] == 31 * 144


def test_monthly_duckdb_config_and_invalid_settings(monkeypatch):
    from ai_backend.duckdb_config import monthly_config, station_batch_size

    monkeypatch.setenv("MODUTA_DUCKDB_MEMORY_LIMIT", "256MB")
    monkeypatch.setenv("MODUTA_DUCKDB_THREADS", "1")
    monkeypatch.delenv("MODUTA_STATION_BATCH_SIZE", raising=False)
    assert station_batch_size() == 100
    with duckdb.connect(config=monthly_config()) as db:
        assert db.execute(
            "SELECT current_setting('threads'), current_setting('preserve_insertion_order')"
        ).fetchone() == (1, False)
    for bad in ("0", "-1", "3.5", "abc"):
        monkeypatch.setenv("MODUTA_DUCKDB_THREADS", bad)
        monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", bad)
        with pytest.raises(ValueError, match="MODUTA_DUCKDB_THREADS"):
            monthly_config()
        with pytest.raises(ValueError, match="MODUTA_STATION_BATCH_SIZE"):
            station_batch_size()


def test_input_checks_use_separate_scratch_directories(work_dir, monkeypatch):
    scratch = work_dir / "임시 폴더"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    drive = work_dir / "drive"
    source = "processed/weather/sample.csv"
    fixture_path(drive, source).write_text(
        "available_at,rain\n2024-05-01 00:00:00,1\n", encoding="utf-8"
    )
    recipe = CustomFeature("강수", (source,), "common", (), "available_at", ("rain",), 60)
    connect = duckdb.connect
    folders = []

    def record_connection(*args, **kwargs):
        db = connect(*args, **kwargs)
        path = Path(db.execute("SELECT current_setting('temp_directory')").fetchone()[0])
        assert path.is_dir() and path.parent == scratch.resolve()
        folders.append(path)
        return db

    monkeypatch.setattr(duckdb, "connect", record_connection)
    find_month_inputs(drive, "2024-05")
    assert len(folders) == 1
    register_custom_feature(drive, recipe)  # 공통 열 확인 후 유효값 검사
    assert len(set(folders)) == 3
    assert not any(scratch.iterdir())


def test_input_query_error_cleans_only_its_own_scratch(work_dir, monkeypatch):
    from ai_backend.duckdb_config import monthly_input_connection

    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(work_dir))
    with monthly_input_connection() as outer:
        active = Path(outer.execute("SELECT current_setting('temp_directory')").fetchone()[0])
        with pytest.raises(duckdb.CatalogException), monthly_input_connection() as inner:
            inner.execute("SELECT * FROM missing_table")
        assert list(work_dir.iterdir()) == [active]
        assert outer.execute("SELECT 1").fetchone() == (1,)
    assert not any(work_dir.iterdir())


@pytest.mark.parametrize("completed", [0, 100])
def test_monthly_dashboard_reports_last_batch_on_failure(work_dir, monkeypatch, completed):
    from ai_backend.features.station_batches import BatchProgress

    drive = work_dir / "drive"
    write_fixture(drive)

    def fail(*args, progress, batch_progress, **kwargs):
        progress(BuildStage.FEATURES)
        batch_progress(BatchProgress(completed, 205, 100))
        raise duckdb.OutOfMemoryException("투입 메모리 부족")

    monkeypatch.setattr("ai_backend.flows.monthly_pipeline.build_monthly_dataset", fail)

    def creator():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(
            drive, work_dir / "out", region, lambda _: None, lambda *_: None
        )

    async def check_failure():
        async with user_simulation(creator) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=30)
            [month] = user.find(kind=ui.select, content="생성할 월").elements
            with user:
                month.set_value("2024-05")
            await user.should_see(kind=ui.checkbox, content="월", retries=30)
            [button] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            for _ in range(30):
                if button.enabled:
                    break
                await asyncio.sleep(0.1)
            user.find(kind=ui.button, content="월별 데이터셋 생성").click()
            await user.should_see("피처 생성 실패", retries=30)
            await user.should_see(f"대여소 {completed}/205곳")
            [failed] = [
                bar for bar in user.find(kind=ui.linear_progress).elements
                if bar.props.get("color") == "negative"
            ]
            assert failed.value == pytest.approx(completed / 205 if completed else 1.0)
            assert "indeterminate" not in failed.props
            await user.should_see("투입 메모리 부족")
            assert button.enabled

    asyncio.run(check_failure())


def test_sdot_reuses_moved_station_snapshot(work_dir: Path) -> None:
    drive = work_dir / "drive"
    processed, _, _ = write_sdot_fixture(drive)
    folder = build_foot_traffic(drive, "2024-05", processed)
    manifest = folder / "manifest.json"
    original = manifest.read_bytes()
    target = drive / "regions/seoul/processed/bike"
    target.parent.mkdir(parents=True)
    (drive / "processed/bike/seoul").rename(target)
    assert not refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=False)
    assert manifest.read_bytes() == original
    snapshot = target / Path(STATION_SNAPSHOTS).relative_to("processed/bike/seoul")
    with snapshot.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="원본이 바뀌었습니다"):
        refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=False)


@pytest.mark.parametrize("prepare_missing", [True, False])
def test_sdot_follows_moved_internal_override(work_dir: Path, prepare_missing: bool):
    drive = work_dir / "drive"
    processed, locations, _ = write_sdot_fixture(drive)
    explicit = locations.with_name("manual.xlsx")
    copyfile(locations, explicit)
    folder = build_foot_traffic(
        drive, "2024-05", processed, locations=explicit, published=date(2024, 4, 2)
    )
    manifest = folder / "manifest.json"
    original = manifest.read_bytes()
    old = drive / "raw/population/seoul"
    target = drive / "regions/seoul/raw/population"
    target.parent.mkdir(parents=True)
    old.rename(target)
    assert not refresh_foot_traffic(
        drive, "2024-05", processed, prepare_missing=prepare_missing
    )
    assert manifest.read_bytes() == original
    # 일반 위치 기준판이 남아 있어도 직접 지정한 파일의 변경을 감지해야 한다.
    (target / explicit.relative_to(old)).write_bytes(b"changed")
    with pytest.raises(ValueError, match="원본이 바뀌었습니다"):
        refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=False)


@pytest.mark.parametrize("private", [False, True])
def test_seoul_regional_srtm_uses_legacy_source_keys(work_dir: Path, private):
    drive, out = work_dir / "drive", work_dir / "out"
    write_fixture(drive)
    table = write_srtm(drive)
    table.with_name("manifest.json").write_text(json.dumps({"local_only": private}), "utf8")
    (drive / STATION_SNAPSHOTS).write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny,latitude,longitude\n"
        "2024-04,2024-04-30,001,60,127,37.5,127.0\n", encoding="utf8"
    )
    target = drive / "regions/seoul/processed/bike"
    target.parent.mkdir(parents=True)
    (drive / "processed/bike/seoul").rename(target)
    build_monthly_dataset(drive, out, "2024-05", ("srtm_elevation",))
    folder = out / "features-srtm_elevation/2024-05"
    report = json.loads((folder / "manifest.json").read_bytes())
    key = SOURCES["station_srtm"].pattern
    assert report["source_locations"][key].startswith("regions/seoul/processed/bike/")
    assert key in report["source_files"]
    assert key in {entry["path"] for entry in report["source_versions"]}
    assert report["local_only"] is private
    if private:
        with pytest.raises(ValueError, match="로컬 전용"):
            publish_monthly_dataset(folder, out, drive)
    else:
        assert publish_monthly_dataset(folder, out, drive).is_dir()


def test_malformed_profile_sources_only_disable_profile_features(work_dir: Path):
    drive = work_dir / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-04")
    profile = build_profile(drive, "2024-05")
    assert "commute" in find_month_inputs(drive, "2024-05").files
    table = pq.read_table(profile)
    metadata = dict(table.schema.metadata or {})
    info = json.loads(metadata[b"rental_profile"])
    metadata[b"rental_profile"] = json.dumps({**info, "sources": []}).encode()
    pq.write_table(table.replace_schema_metadata(metadata), profile)

    inputs = find_month_inputs(drive, "2024-05")
    assert "commute" in inputs.custom_errors and "commute" not in inputs.files
    assert "holidays" in inputs.files


def test_sdot_regional_build_keeps_legacy_keys_for_rollback(work_dir: Path):
    drive = work_dir / "drive"
    processed, locations, observed = write_sdot_fixture(drive)
    explicit = locations.with_name("manual.xlsx")
    copyfile(locations, explicit)
    old = drive / "raw/population/seoul"
    regional = drive / "regions/seoul/raw/population"
    stations = drive / "processed/bike/seoul"
    moved_stations = drive / "regions/seoul/processed/bike"
    regional.parent.mkdir(parents=True)
    moved_stations.parent.mkdir(parents=True)
    old.rename(regional)
    stations.rename(moved_stations)
    override = regional / explicit.relative_to(old)
    folder = build_foot_traffic(
        drive, "2024-05", processed, locations=override, published=date(2024, 4, 2)
    )
    manifest = folder / "manifest.json"
    original = manifest.read_bytes()
    meta = json.loads(original)
    key = explicit.relative_to(drive).as_posix()
    assert meta["locations_override"] == key
    assert meta["source_locations"][key] == override.relative_to(drive).as_posix()
    assert {key, observed.relative_to(drive).as_posix(), STATION_SNAPSHOTS} <= set(meta["sources"])
    assert not refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=False)

    regional.rename(old)
    moved_stations.rename(stations)
    assert drive / meta["locations_override"] == explicit
    assert meta["source_checksums"] == {name: checksum(drive / name) for name in meta["sources"]}
    assert not refresh_foot_traffic(drive, "2024-05", processed, prepare_missing=False)
    assert manifest.read_bytes() == original
