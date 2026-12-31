import gzip
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pyarrow.parquet as pq
import pytest

from ai_backend import local_job
from ai_backend.collection.sources import KST
from ai_backend.features import realtime_holdout as rt
from ai_backend.preprocessing import daily_drive as remote
from ai_backend.preprocessing import realtime_daily as daily
from ai_backend.training import realtime_inventory as inventory

DAY = date(2025, 1, 1)
MIDNIGHT = datetime(2025, 1, 1, tzinfo=KST)


def snapshot(root, key, received, response):
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": 1,
        "pages": [{"collected_at": received.isoformat(), "response": response}],
    }
    path.write_bytes(gzip.compress(json.dumps(data).encode()))


def test_rentals_cross_year_dedupe_and_no_unknown_zeros(tmp_path):
    hour = MIDNIGHT - timedelta(hours=1)
    row = {
        "bike_id": "a",
        "rent_at": (MIDNIGHT - timedelta(minutes=1)).isoformat(),
        "rent_station_no": "3",
        "return_at": None,
        "return_station_no": None,
    }
    resp = {"rental_hour": hour.isoformat(), "total": 1, "rows": [row]}
    for slot in ("2024-12-31/2350", "2025-01-01/0010", "2025-01-01/backfill"):
        if slot.startswith("2025"):
            row.update(
                return_at=(MIDNIGHT + timedelta(minutes=7)).isoformat(),
                return_station_no="2",
            )
        snapshot(
            tmp_path,
            f"seoul/rental_history/{slot}/20241231_23.json.gz",
            MIDNIGHT + timedelta(minutes=10),
            resp,
        )
    target = tmp_path / "flow.parquet"
    report = daily.rental_day(tmp_path, DAY, target)
    assert report["returns"] == 1 and report["rentals"] == 0
    assert pq.read_table(target).to_pylist() == [
        {
            "station_no": "2",
            "bucket_start_kst": MIDNIGHT,
            "rental_count": None,
            "return_count": 1,
        }
    ]
    report = daily.rental_day(tmp_path, DAY - daily.DAY, target)
    assert (report["rentals"], report["returns"]) == (1, 0)


def test_daily_both_regions_midnight_and_repeat(tmp_path, monkeypatch):
    monkeypatch.setattr(local_job, "_lock_folder", lambda: tmp_path)
    holidays = tmp_path / "holiday.json"
    holidays.write_text("{}")

    def sites(db, *_):
        db.execute("""CREATE TEMP TABLE sites AS SELECT '1' AS station_no,
        '2024-11' AS snapshot_month, 60 AS nx, 127 AS ny,
        20 AS rack_count,'S1' AS model_station_id, 16 AS srtm_elevation_m""")
        return "2024-11", 1

    monkeypatch.setattr(rt, "_stations", sites)
    monkeypatch.setattr(
        rt,
        "_inputs",
        lambda *_: {"holidays": holidays, "pressure": tmp_path / "missing.parquet"},
    )
    monkeypatch.setattr(
        rt,
        "verify_sources",
        lambda files, region: {k: rt.checksum(v) for k, v in files.items()},
    )

    def load(folder, source):
        city = "daejeon" if "daejeon" in folder.parts else "seoul"
        return SimpleNamespace(
            region=city,
            manifest={},
            profile="features-unified2-example",
            training_features=(),
            columns=(
                "station_no",
                "temperature_c",
                "sea_level_pressure_hpa",
                "avg_rental_10min",
            ),
            version=folder.name,
            training_months=("2024-01",),
            validation_months=("2024-02",),
            tuning_validation_months=(),
        )

    monkeypatch.setattr(daily, "read_model_run", load)
    monkeypatch.setattr(
        inventory, "evaluate_realtime", lambda *_: pytest.fail("자동 채점 금지")
    )
    raw = tmp_path / "raw"
    for region, resp in {
        "seoul": {
            "rentBikeStatus": {
                "row": [
                    {
                        "stationName": "1. site",
                        "stationId": "01",
                        "parkingBikeTotCnt": 4,
                    }
                ]
            }
        },
        "daejeon": {"results": [{"id": "1", "name": "site", "parking_count": 5}]},
    }.items():
        for slot, offset in (
            ("2024-12-31/2350", -7),
            ("2025-01-01/0020", 23),
            ("2025-01-01/2350", 1433),
        ):
            snapshot(
                raw,
                f"{region}/inventory/{slot}.json.gz",
                MIDNIGHT + timedelta(minutes=offset),
                resp,
            )
    row = {
        "baseDate": "20241231",
        "baseTime": "2300",
        "nx": 60,
        "ny": 127,
        "category": "T1H",
        "obsrValue": "-1",
    }
    snapshot(
        raw,
        "weather/observation/2024-12-31/2300/60_127.json.gz",
        MIDNIGHT + timedelta(minutes=6),
        {"response": {"body": {"items": {"item": [row]}}}},
    )
    first = daily.prepare_day(raw, tmp_path, tmp_path / "one", DAY)
    assert first == daily.prepare_day(raw, tmp_path, tmp_path / "two", DAY)
    assert not list((tmp_path / "one").rglob("metrics*"))
    for region, item in first["regions"].items():
        assert (item["rows"], item["slots"], item["missing_slots"]) == (144, 2, 142)
        assert item["null_counts"] == {
            "station_no": 0,
            "temperature_c": 139,
            "sea_level_pressure_hpa": 144,
            "avg_rental_10min": 144,
        }
        stock = rt.list_sets(tmp_path / "one", region)[item["stock"]]
        model = load(tmp_path / daily.MODELS[region], None)
        paths = rt.limited_choices(tmp_path / "one", model, stock)
        assert len(paths) == 1
        data = pq.read_table(next(iter(paths)))
        assert data.column("temperature_c").to_pylist()[:2] == [None, -1]
        with pytest.raises(ValueError, match="조합"):
            path = Path(next(iter(paths)))
            info = json.loads(path.with_name("manifest.json").read_text())
            model.columns = model.columns[::-1]
            rt.check_limited_features(model, path, "2025-01", info)
    with pytest.raises(ValueError, match="빈 출력"):
        daily.prepare_day(raw, tmp_path, tmp_path / "one", DAY)


def test_day_selection_and_download_filters():
    with pytest.raises(ValueError):
        daily.completed_day("2999-01-01")
    for bad in ("../models/test", "models/../run-123", daily.MODELS["daejeon"]):
        with pytest.raises(ValueError):
            daily.model_folder("seoul", bad)
    patterns = remote.source_patterns(DAY)
    assert "seoul/inventory/2024-12-31/2350.json.gz" in patterns
    assert "seoul/rental_history/2025-01-02/*/20250101_??.json.gz" in patterns
    assert "weather/observation/2024-12-31/2300/*.json.gz" in patterns
    assert not any("forecast" in p for p in patterns)


@pytest.mark.parametrize("base", ["raw", "common"])
def test_remote_calendar_candidates(tmp_path, base):
    patterns = remote.reference_patterns(tmp_path, DAY, daily.MODELS)
    key = f"{base}/calendar/holiday/2025.json"
    assert key in patterns
    holiday = tmp_path / key
    holiday.parent.mkdir(parents=True)
    holiday.write_text("{}")
    for city in daily.MODELS:
        assert rt._inputs(tmp_path, city, DAY.year)["holidays"] == holiday


@pytest.mark.parametrize(
    "bike, terrain, weather, calendar, both",
    [
        ("processed/bike/seoul", "raw/terrain", "processed/weather", "raw", False),
        (
            "regions/seoul/processed/bike",
            "regions/seoul/raw/terrain",
            "regions/seoul/processed/weather",
            "common",
            False,
        ),
        (
            "regions/seoul/processed/bike",
            "raw/terrain",
            "processed/weather",
            "common",
            False,
        ),
        (
            "processed/bike/seoul",
            "regions/seoul/raw/terrain",
            "regions/seoul/processed/weather",
            "raw",
            False,
        ),
        ("processed/bike/seoul", "raw/terrain", "processed/weather", "raw", True),
    ],
)
def test_daily_reference_layout(monkeypatch, bike, terrain, weather, calendar, both):
    """모델은 그대로 두고 기준 자료만 옮겨도 수신과 피처 생성 경로가 일치한다."""
    candidates = {
        "processed/bike/seoul",
        "regions/seoul/processed/bike",
        "raw/terrain",
        "regions/seoul/raw/terrain",
        "processed/weather",
        "regions/seoul/processed/weather",
    }
    present = candidates if both else {bike, terrain, weather}
    paths = {
        "stations": f"{bike}/station/station_weather_grid_snapshots.csv",
        "capacity": f"{bike}/station/station_capacity_snapshots.csv",
        "height": f"{bike}/station_elevation/srtm/station_elevation.parquet",
        "height_info": f"{bike}/station_elevation/srtm/manifest.json",
        "raw_info": f"{terrain}/srtm/SRTMGL1.003/manifest.json",
        "pressure": f"{weather}/sea_level_pressure_hourly/2025.parquet",
        "holidays": f"{calendar}/calendar/holiday/2025.json",
    }

    def run(self, command, *args, capture=False):
        if command == "lsf":
            assert capture
            assert all(f"+ /{name}/" in args for name in candidates)
            return SimpleNamespace(stdout="".join(f"{name}/\n" for name in present))
        assert command == "copy"
        patterns = set(args[3::2])
        assert f"/{terrain}/srtm/SRTMGL1.003/*.hgt.zip" in patterns
        assert (
            "/regions/daejeon/processed/bike/station_basics/monthly/monthly.parquet"
            in patterns
        )
        for name in candidates - {bike, terrain, weather}:
            assert not any(p.startswith(f"/{name}/") for p in patterns)
        for key in [
            *paths.values(),
            *(f"{folder}/manifest.json" for folder in daily.MODELS.values()),
        ]:
            assert f"/{key}" in patterns
            file = args[1] / key
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()

    def prepare(raw, reference, output, day, models):
        files = rt._inputs(reference, "seoul", day.year)
        assert files == {key: reference / name for key, name in paths.items()}
        assert all(path.is_file() for path in files.values())
        return {
            "regions": {},
            "weather": {"missing_hours": []},
            "seoul_history": {"missing_rental_hours": []},
        }

    monkeypatch.setattr(remote.Drive, "run", run)
    monkeypatch.setattr(remote, "prepare_day", prepare)
    remote.run_daily(
        Mock(), remote.Drive(Path("config"), "team"), DAY, daily.MODELS, dry_run=True
    )


@pytest.mark.parametrize(
    "listing, expected",
    [
        ("", "evaluation/seoul"),
        ("regions/seoul/processed/\n", "regions/seoul/evaluation"),
        ("regions/seoul/evaluation/\n", "regions/seoul/evaluation"),
        ("regions/seoul/evaluation/\nevaluation/seoul/\n", "evaluation/seoul"),
    ],
)
def test_publish_uses_remote_evaluation_layout(
    tmp_path, monkeypatch, listing, expected
):
    team = remote.Drive(tmp_path / "config", "team")
    monkeypatch.setattr(
        remote.Drive, "run", Mock(return_value=SimpleNamespace(stdout=listing))
    )
    publish = Mock()
    monkeypatch.setattr(remote.Drive, "publish", publish)
    files = [
        "realtime-inventory-v1/rt-1/inventory.parquet",
        "realtime-features-v1/rf-1/2025-01/features.parquet",
        "realtime-features-v1/rf-1/2025-01/manifest.json",
        "realtime-inventory-v1/rt-1/manifest.json",
    ]
    for root in ("evaluation/seoul", "regions/daejeon/evaluation"):
        for name in files:
            path = tmp_path / root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    remote.publish_day(Mock(), team, tmp_path)
    assert {path for call in publish.call_args_list for path in call.args[1]} == {
        tmp_path / root / name
        for root in (expected, "regions/daejeon/evaluation")
        for name in files
    }


@pytest.mark.parametrize("fail_features", [True, False])
def test_publication_exposes_stock_only_after_features(tmp_path, fail_features):
    raw, team = Mock(), Mock()
    team.seoul_evaluation.return_value = Path("evaluation/seoul")
    daily_dir = tmp_path / "processed/daily/2025-01-01/version"
    root = tmp_path / "evaluation/seoul"
    stock = root / "realtime-inventory-v1/rt-1"
    features = root / "realtime-features-v1/rf-1/2025-01"
    daily_data = [
        daily_dir / "observation_hourly.parquet",
        daily_dir / "seoul_rental_10min.parquet",
    ]
    evaluation_data = [stock / "inventory.parquet", features / "features.parquet"]
    feature_info = features / "manifest.json"
    stock_info = stock / "manifest.json"
    quality = daily_dir / "quality.json"
    for path in [*daily_data, *evaluation_data, feature_info, stock_info, quality]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    # 두 저장소의 호출을 하나의 시간순 기록으로 비교한다.
    uploads = Mock()
    uploads.attach_mock(raw.publish, "raw")
    uploads.attach_mock(team.publish, "team")
    expected = [
        call.raw(tmp_path, daily_data),
        call.team(tmp_path, evaluation_data),
        call.team(tmp_path, [feature_info]),
    ]
    if fail_features:
        team.publish.side_effect = [None, OSError("upload")]
        with pytest.raises(OSError, match="upload"):
            remote.publish_day(raw, team, tmp_path)
    else:
        remote.publish_day(raw, team, tmp_path)
        expected.extend(
            [call.team(tmp_path, [stock_info]), call.raw(tmp_path, [quality])]
        )
    assert uploads.mock_calls == expected
