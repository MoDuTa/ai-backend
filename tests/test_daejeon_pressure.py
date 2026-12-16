from datetime import date

import pandas as pd
import pytest

from ai_backend.features.dataset_catalog import list_datasets, preview_row
from ai_backend.preprocessing import asos_pressure
from ai_backend.preprocessing.daejeon_pressure import run


def write_csv(folder, suffix, body):
    path = folder / "2024" / f"OBS_ASOS_TIM_{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "지점,지점명,일시,해면기압(hPa),해면기압 QC플래그\n" + body, encoding="cp949"
    )


def test_seoul_pressure_station_and_catalog(tmp_path):
    raw = tmp_path / "raw/weather/asos/sea_level_pressure"
    out = tmp_path / "processed/weather/sea_level_pressure_hourly"
    write_csv(raw, "seoul", "108,서울,2024-02-29 16:00,1013.4,\n")
    report = asos_pressure.run(raw, out, region="seoul")
    assert report["station_id"] == 108
    assert report["region"] == "seoul"
    assert pd.read_parquet(out / "2024.parquet").station_id.tolist() == [108]
    entries = [
        entry
        for entry in list_datasets(tmp_path, tmp_path / "out", region="seoul")
        if entry.files
    ]
    assert len(entries) == 2
    assert all(e.registered and e.period == "2024-02-29 ~ 2024-02-29" for e in entries)
    write_csv(raw, "daejeon", "133,대전,2024-02-29 17:00,1012,\n")
    with pytest.raises(ValueError, match="서울 108번"):
        asos_pressure.run(raw, out, region="seoul")


def test_pressure_qc_and_catalog(tmp_path):
    region = tmp_path / "regions/daejeon"
    raw = region / "raw/weather/asos/sea_level_pressure"
    out = region / "processed/weather/sea_level_pressure_hourly"
    write_csv(
        raw,
        "first",
        """133,대전,2024-02-29 16:00,1000,
133,대전,2024-02-29 17:00,1001,0
133,대전,2024-02-29 18:00,1002,1
133,대전,2024-02-29 19:00,,9
133,대전,2024-02-29 20:00,1004,7
133,대전,2024-02-29 21:00,-999,
133,대전,2024-02-29 22:00,,0
""",
    )
    write_csv(raw, "second", "133,대전,2024-02-29 16:00,1000,\n")
    report = run(raw, out, date(2024, 2, 29))
    assert report["duplicates_removed"] == 1
    assert report["absent_hours_kst"] == ["2024-02-29 23:00:00"]
    frame = pd.read_parquet(out / "2024.parquet")
    assert frame.pressure_status.tolist() == [
        "unflagged",
        "normal",
        "error",
        "missing",
        "unknown_qc",
        "invalid_value",
        "invalid_value",
    ]
    assert frame.sea_level_pressure_hpa.dropna().tolist() == [1000, 1001]
    assert pd.isna(frame.sea_level_pressure_qc.iloc[0])
    assert frame.sea_level_pressure_qc.iloc[1] == "0"
    entries = [
        entry
        for entry in list_datasets(tmp_path, tmp_path / "out", region="daejeon")
        if entry.files
    ]
    assert len(entries) == 2
    assert all(e.registered and e.period == "2024-02-29 ~ 2024-02-29" for e in entries)
    assert all(preview_row(e.files[0])[1] for e in entries)


@pytest.mark.parametrize(
    "row",
    [
        "133,대전,2024-02-29 16:00,1001,",
        "133,대전,2024-02-29 16:00,1000,9",
        "133,대전,2024-02-29 16:10,1000,",
        "108,서울,2024-02-29 17:00,1000,",
    ],
)
def test_reject_conflicts_and_invalid_keys(tmp_path, row):
    write_csv(tmp_path, "a", "133,대전,2024-02-29 16:00,1000,\n" + row + "\n")
    with pytest.raises(ValueError):
        run(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
