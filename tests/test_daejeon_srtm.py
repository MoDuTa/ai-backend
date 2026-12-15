import json
from datetime import date
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import _source_entry, preview_row
from ai_backend.features.registry import CATALOG_SOURCES
from ai_backend.preprocessing import daejeon_srtm as tashu
from ai_backend.preprocessing import seoul_srtm as srtm


def save_stations(root, stations):
    path = root / tashu.STATIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    stations.to_parquet(path, index=False)
    info = {
        "region": "daejeon",
        "outputs": {
            "monthly/monthly.parquet": {
                "sha256": checksum(path),
                "rows": len(stations),
            }
        },
    }
    (root / tashu.STATION_META).write_text(json.dumps(info), encoding="utf8")


def test_half_step_uses_southern_sample():
    # ST0250의 실제 위도는 북쪽 경계로부터 정확히 2533.5칸 떨어져 있다.
    points = pd.DataFrame({"latitude": [36.29625, 36.2962501], "longitude": 127.340678})
    grid = np.broadcast_to(np.arange(3601, dtype="int16")[:, None], (3601, 3601))
    result = srtm.extract(points, {127: grid}, tiles=tashu.TILES)
    assert result.elevation_m.tolist() == [2534, 2533]


def test_daejeon_srtm(tmp_path, monkeypatch):
    monkeypatch.setattr(srtm, "SIDE", 3)
    root = tmp_path / "regions/daejeon"
    raw = root / srtm.RAW
    raw.mkdir(parents=True)
    grid = np.array([[99, 80, 81], [0, -32768, 4], [8, 7, 6]], dtype=">i2")
    with ZipFile(raw / "N36E127.SRTMGL1.hgt.zip", "w") as archive:
        archive.writestr("N36E127.hgt", grid.tobytes())
    stations = pd.DataFrame(
        {
            "snapshot_month": "2024-12",
            "month_end_exclusive_kst": pd.Timestamp("2025-01-01"),
            "station_no": [f"ST{i:04d}" for i in range(6)],
            "latitude": [36.99, 36.5, 36.5, 36.0, None, 37.0],
            "longitude": [127.1, 127.0, 127.5, 127.9, None, 127.2],
            "excluded_from_trips": [True] + [False] * 5,
        }
    )
    save_stations(root, stations)
    report = tashu.build(root)
    assert report == tashu.build(root)
    assert report["region"] == "daejeon" and report["nulls"] == 3
    registered = CATALOG_SOURCES["daejeon"]
    [tile] = _source_entry(tmp_path, "daejeon_srtm_raw", registered["daejeon_srtm_raw"], "daejeon").files
    assert preview_row(tile)[1] == {
        "latitude": 37,
        "longitude": 127,
        "source_tile": "N36E127",
        "elevation_m": 99,
    }
    [out] = _source_entry(tmp_path, "daejeon_station_srtm", registered["daejeon_station_srtm"], "daejeon").files
    df = pd.read_parquet(out)
    assert df.station_no.tolist() == stations.station_no.tolist()
    assert df.excluded_from_trips.tolist() == stations.excluded_from_trips.tolist()
    assert df.available_from.eq(date(2025, 1, 1)).all()
    assert df.elevation_m.dropna().tolist() == [99, 0, 6]
    assert df.elevation_status.tolist() == ["ok"] * 2 + [
        "nodata",
        "ok",
        "invalid_coordinate",
        "outside_coverage",
    ]
    save_stations(
        root, stations.assign(month_end_exclusive_kst=pd.Timestamp("2024-12-01"))
    )
    with pytest.raises(ValueError, match="마감"):
        tashu.build(root)
    save_stations(root, stations.assign(station_no="ST0001"))
    with pytest.raises(ValueError, match="중복"):
        tashu.build(root)
    (root / tashu.STATIONS).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="체크섬"):
        tashu.build(root)
