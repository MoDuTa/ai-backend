from datetime import date
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from ai_backend.features.dataset_catalog import _source_entry, preview_row
from ai_backend.features.registry import SOURCES
from ai_backend.preprocessing import seoul_srtm as srtm


def test_seoul_srtm(tmp_path, monkeypatch):
    # 축소 격자로 북서쪽 원점, 최근접 표본, 동서 경계와 결측 처리를 확인한다.
    monkeypatch.setattr(srtm, "SIDE", 3)
    raw = tmp_path / srtm.RAW
    raw.mkdir(parents=True)
    for tile, center in [("N37E126", -3), ("N37E127", -32768)]:
        grid = np.array([[12, 14, 15], [0, center, 0], [7, 8, 9]], dtype=">i2")
        with ZipFile(raw / f"{tile}.SRTMGL1.hgt.zip", "w", ZIP_DEFLATED) as archive:
            archive.writestr(f"{tile}.hgt", grid.tobytes())
    path = tmp_path / srtm.STATIONS
    path.parent.mkdir(parents=True)
    path.write_text(
        "snapshot_month,portal_modified_date,station_no,latitude,longitude\n"
        "2024-06,2024-07-01,001,37.49,126.6\n"
        "2024-06,2024-07-02,002,37.5,127\n"
        "2024-06,2024-07-02,003,37.5,127.5\n"
        "2024-06,2024-07-02,004,36,126.5\n"
        "2024-06,2024-07-02,005,,126.5\n"
        "2024-12,2024-11-05,001,37.99,126.51\n",
        encoding="utf-8",
    )
    report = srtm.build(tmp_path)
    assert report["nulls"] == 3
    assert srtm.build(tmp_path) == report
    df = pd.read_parquet(tmp_path / srtm.OUTPUT / "station_elevation.parquet")
    assert df.station_no.tolist() == ["1", "2", "3", "4", "5", "1"]
    assert df.available_from.tolist() == [date(2024, 7, 3)] * 5 + [date(2024, 12, 1)]
    assert df.elevation_m.dropna().tolist() == [-3, 0, 14]
    assert df.source_tile.iloc[1] == "N37E127"
    assert df.elevation_status.tolist() == [
        "ok",
        "ok",
        "nodata",
        "outside_coverage",
        "invalid_coordinate",
        "ok",
    ]
    originals = _source_entry(tmp_path, "seoul_srtm_raw", SOURCES["seoul_srtm_raw"])
    assert len(originals.files) == 2
    assert preview_row(originals.files[0])[1]["elevation_m"] == 12
    derived = _source_entry(tmp_path, "station_srtm", SOURCES["station_srtm"])
    assert len(derived.files) == 1
    assert preview_row(derived.files[0])[1]["elevation_m"] == -3
    # 기준판과 고도 결과를 함께 옮겨도 기존 보고서는 그대로 보관한다.
    moved = tmp_path / "regions/seoul/processed/bike"
    moved.parent.mkdir(parents=True)
    (tmp_path / "processed/bike/seoul").rename(moved)
    path = moved / srtm.STATIONS.relative_to("processed/bike/seoul")
    folder = moved / srtm.OUTPUT.relative_to("processed/bike/seoul")
    manifest = folder / "manifest.json"
    original = manifest.read_bytes()
    assert srtm.build(tmp_path)["sha256"] == report["sha256"]
    assert manifest.read_bytes() == original
    terrain = tmp_path / "regions/seoul/raw/terrain"
    terrain.parent.mkdir()
    (tmp_path / "raw/terrain").rename(terrain)
    assert srtm.build(tmp_path)["sha256"] == report["sha256"]
    assert manifest.read_bytes() == original
    manifest.write_bytes(original.replace(b"station_elevation.parquet", b"other.parquet"))
    with pytest.raises(FileExistsError):
        srtm.build(tmp_path)
    manifest.write_bytes(original)
    # 공백 한 줄은 결과 표가 동일해도 기준판 해시가 달라진다.
    with path.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(FileExistsError):
        srtm.build(tmp_path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("2024-06,2024-07-01,1,37.49,126.6\n")
    with pytest.raises(ValueError, match="중복"):
        srtm.build(tmp_path)
