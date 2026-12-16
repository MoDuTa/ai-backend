import asyncio
import gzip
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import duckdb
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
from ai_backend.features.data_versions import dataset_checksum
from ai_backend.features.dataset_catalog import (
    list_datasets,
    output_profiles,
    preview_row,
)
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.features.monthly_inputs import TARGET_EVIDENCE_FILES, find_month_inputs
from ai_backend.features.monthly_quality import read_quality
from ai_backend.features.regions import region_options
from ai_backend.features.registry import (
    GROUP_OUTPUT_COLUMNS,
    HOLIDAY_FILES,
    NEARBY_TRANSIT,
    RENTAL_COUNTS,
    SDOT_FEATURE_FILE,
    SOURCES,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    WEATHER_FILES,
)
from ai_backend.flows.training_pipeline import matching_sources, prepare_month
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.preprocessing.sdot import (
    SDOT_PENDING,
    build_foot_traffic,
    refresh_foot_traffic,
)
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication
from ai_backend.ui import dashboard as dashboard_ui
from ai_backend.ui.data_workspace import dataset_workspace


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
    assert quality["feature_missing"]["temperature_c"]["count"] == rows - 6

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
    write_rentals(drive, "2024-06")
    with gzip.open(
        drive / WEATHER_FILES.format(year=2024), "at", encoding="utf-8"
    ) as stream:
        stream.write("2024-06-06T06:00:00+09:00,60,127,15.0,0,62,1.2\n")
    build_monthly_dataset(drive, output, "2024-06", ("holidays", "weather"))
    legacy = output / "features-holidays-weather" / "2024-06"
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
            await user.should_see("대여소·기상 격자 기준판", retries=30)
            [build] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            for _ in range(30):
                if build.enabled:
                    break
                await asyncio.sleep(0.1)
            assert build.enabled
            user.find(kind=ui.button, content="월별 데이터셋 생성").click()
            await user.should_see("Drive 공유 완료", retries=60)
            user.find(kind=ui.button, content="2024-06 학습 피처").click()
            await user.should_see("Drive에 공유", retries=30)
            user.find(kind=ui.button, content="Drive에 공유").click()
            await user.should_see(
                "2024-06 학습 피처 · 공휴일 + 격자 날씨 실황 · 공유 Drive", retries=30
            )

    asyncio.run(check_creator())
    shared = drive / "training_sets"
    assert (shared / "features-holidays-weather" / "2024-05" / "quality.json").is_file()
    assert not (
        shared / "features-holidays-weather" / "2024-06" / "quality.json"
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
            [tabs] = user.find(kind=ui.tabs).elements
            with user:
                tabs.set_value("training")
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
    assert {path for entry in entries for path in entry.files} == {drive / daejeon, raw}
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
