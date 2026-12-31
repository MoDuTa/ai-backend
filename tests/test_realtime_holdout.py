import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import duckdb
import pytest

from ai_backend.collection.sources import KST
from ai_backend.features import realtime_holdout as rt


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_limited_rows_use_only_received_weather_and_keep_missing_flows(
    tmp_path, monkeypatch, region
):
    def sites(db, *_):
        db.execute("""CREATE TEMP TABLE sites AS SELECT 'S1' AS station_no,
            '2026-10' AS snapshot_month, 60 AS nx, 127 AS ny,
            20 AS rack_count,'D1' AS model_station_id, 16 AS srtm_elevation_m""")
        return "2026-10", 1

    monkeypatch.setattr(rt, "_stations", sites)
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


def test_limited_selection_matches_stock_region_and_model(tmp_path):
    model = SimpleNamespace(
        region="seoul", profile="test", columns=("station_no",), manifest={}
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
    info["id"] = rt.feature_id(info)
    root = rt.feature_root(tmp_path, model.region) / info["id"] / "2026-12"
    root.mkdir(parents=True)
    path = root / "features.parquet"
    path.touch()
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(info))
    assert rt.limited_choices(tmp_path, model, meta)[str(path)].startswith("제한 평가")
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
