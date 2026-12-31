import gzip
import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zipfile import ZipFile

import duckdb
import pytest

from ai_backend.collection.sources import KST
from ai_backend.features import realtime_holdout as rt


@pytest.fixture
def single_site(monkeypatch):
    def sites(db, *_):
        db.execute("""CREATE TEMP TABLE sites AS SELECT 'S1' AS station_no,
            '2026-10' AS snapshot_month, 60 AS nx, 127 AS ny,
            20 AS rack_count,'D1' AS model_station_id, 16 AS srtm_elevation_m""")
        return "2026-10", 1

    monkeypatch.setattr(rt, "_stations", sites)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_limited_rows_use_only_received_weather_and_keep_missing_flows(
    tmp_path, single_site, region
):
    holidays = tmp_path / "holiday.json"
    holidays.write_text("{}")
    pressure = tmp_path / "pressure.parquet"
    features = tmp_path / "features.parquet"
    day = date(2026, 12, 10)
    base = datetime(2026, 12, 10, 7, tzinfo=KST)
    rows = [
        {
            "nx": 60,
            "ny": 127,
            "base_datetime": base,
            "collected_at": base + timedelta(minutes=lag),
            "category": key,
            "value": value,
        }
        for key, lag, value in (
            ("T1H", 70, "-2"),
            ("RN1", 35, "0"),
            ("REH", 45, "60"),
            ("REH", 45, "70"),
            ("PTY", 42, "4"),
            ("WSD", 45, "-999"),
        )
    ]
    model = SimpleNamespace(
        region=region,
        columns=(
            "station_no",
            "temperature_c",
            "precipitation_1h_mm",
            "relative_humidity_pct",
            "precipitation_type",
            "wind_speed_ms",
            "pf_avg_rental_10min",
            "sea_level_pressure_hpa",
        ),
    )
    with duckdb.connect() as db:
        db.sql("""SELECT 108 AS station_id, TIMESTAMP '2026-12-10 07:00' AS observed_at_kst,
                  1005 AS sea_level_pressure_hpa, 'normal' AS pressure_status""").write_parquet(
            str(pressure)
        )
        info = rt.write_inputs(
            db,
            model,
            day,
            day + timedelta(days=1),
            {"holidays": holidays, "pressure": str(pressure)},
            rows,
            features,
        )
        assert info["rows"] == 144
        assert info["unavailable_columns"] == ["pf_avg_rental_10min"]
        assert info["null_counts"]["pf_avg_rental_10min"] == 144
        assert info["null_counts"]["temperature_c"] == 139
        assert info["null_counts"]["sea_level_pressure_hpa"] == (
            138 if region == "seoul" else 144
        )
        result = db.execute(
            """SELECT temperature_c, precipitation_1h_mm,
                  relative_humidity_pct, precipitation_type, wind_speed_ms
                  FROM read_parquet(?) WHERE hour(prediction_at_kst)=8
                  ORDER BY prediction_at_kst LIMIT 2""",
            [str(features)],
        ).fetchall()
        assert result == [(None, 0, None, None, None), (-2, 0, None, None, None)]


def test_recovered_weather_is_visible_only_between_receipt_and_conflict(
    tmp_path, single_site
):
    day = date(2026, 12, 10)
    base = datetime(2026, 12, 10, 7, tzinfo=KST)
    archives = []
    # 07:52에는 기온을 알 수 없다. 08:20에 수신한 22도는 08:40부터 상충한다.
    for lag, values in [
        (52, {"T1H": "", "RN1": "0", "PTY": "4", "WSD": "-999", "REH": "60"}),
        (65, {"T1H": "invalid", "REH": "60"}),
        (80, {"T1H": "22", "RN1": "0", "PTY": "1", "WSD": "3"}),
        (90, {"T1H": "22.0", "WSD": "NaN"}),
        (100, {"T1H": "21", "REH": "65"}),
    ]:
        items = [
            {
                "nx": 60,
                "ny": 127,
                "baseDate": "20261210",
                "baseTime": "0700",
                "category": k,
                "obsrValue": v,
            }
            for k, v in values.items()
        ]
        page = {
            "collected_at": (base + timedelta(minutes=lag)).isoformat(),
            "response": {"response": {"body": {"items": {"item": items}}}},
        }
        data = json.dumps({"schema_version": 1, "pages": [page]}).encode()
        archive = tmp_path / f"{lag}.zip"
        with ZipFile(archive, "w") as z:
            z.writestr(
                "observation/2026-12-10/0700/60_127.json.gz", gzip.compress(data)
            )
        archives.append(archive)

    holidays = tmp_path / "holiday.json"
    holidays.write_text("{}")
    features = tmp_path / "features.parquet"
    model = SimpleNamespace(
        region="seoul", columns=tuple(name for name, _, _ in rt.WEATHER.values())
    )
    with duckdb.connect() as db:
        # 다운로드 순서는 수신 순서와 다를 수 있다.
        rt.write_inputs(
            db,
            model,
            day,
            day + timedelta(days=1),
            {"holidays": holidays},
            rt.weather_rows(reversed(archives)),
            features,
        )
        assert db.execute("SELECT temperature_c_received FROM weather").fetchone() == (
            datetime(2026, 12, 10, 8, 20),
        )
        rows = db.execute(
            """
            SELECT temperature_c, precipitation_1h_mm, precipitation_type,
                   wind_speed_ms, relative_humidity_pct
            FROM read_parquet(?) WHERE hour(prediction_at_kst)=8
            ORDER BY prediction_at_kst
        """,
            [str(features)],
        ).fetchall()
        assert rows == [
            (None, 0, None, None, 60),  # 08:00
            (None, 0, None, None, 60),
            (22, 0, 1, 3, 60),  # 08:20
            (22, 0, 1, 3, 60),
            (None, 0, 1, 3, None),  # 08:40
            (None, 0, 1, 3, None),
        ]


@pytest.mark.parametrize("groups", [None, [], ["weather", "weekend"]])
def test_limited_selection_matches_stock_region_and_model(tmp_path, groups):
    model = SimpleNamespace(
        region="seoul",
        profile="test",
        columns=("station_no",),
        manifest={},
        training_features=groups,
    )
    meta = {"id": "rt-1", "start": "2026-12-10", "end": "2026-12-13"}
    info = {
        "start": meta["start"],
        "end": meta["end"],
        "rows": 1,
        "null_counts": {"station_no": 0},
        "station_snapshot": "2026-06",
        "schema": rt.SCHEMA,
        "set": "rt-1",
        "region": model.region,
        "month": "2026-12",
        "profile": "test",
        "feature_columns": list(model.columns),
        "unavailable_columns": [],
        "evaluation_kind": "limited_retrospective",
    }
    if groups is not None:
        info["feature_groups"] = groups
    info["id"] = rt.feature_id(info)
    root = rt.feature_root(tmp_path, model.region) / info["id"] / "2026-12"
    root.mkdir(parents=True)
    path = root / "features.parquet"
    path.touch()
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(info))
    assert rt.limited_choices(tmp_path, model, meta)[str(path)].startswith("제한 평가")
    # 명세와 ID를 그대로 두고 모델의 피처 묶음만 바꿔 두 경로의 판정을 대조한다.
    model.training_features = ("weather",)
    assert not rt.limited_choices(tmp_path, model, meta)
    with pytest.raises(ValueError, match="피처 조합"):
        rt.check_limited_features(model, path, info["month"], info)
    model.training_features = groups
    assert not rt.limited_choices(tmp_path, model, {**meta, "id": "rt-2"})
    model.columns = ("station_no", "rack_count")
    assert not rt.limited_choices(tmp_path, model, meta)
    model.columns = ("station_no",)
    for k, v in (
        ("region", "daejeon"),
        ("set", "rt-2"),
        ("profile", "other"),
        ("feature_columns", ["rack_count"]),
        ("month", "2026-11"),
        ("evaluation_kind", "other"),
    ):
        manifest.write_text(json.dumps({**info, k: v}))
        assert not rt.limited_choices(tmp_path, model, meta)
