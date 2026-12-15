from datetime import datetime
from zipfile import ZipFile

import pandas as pd
import pytest

from ai_backend.preprocessing.daejeon_weather import run

HEADER = "format: day(UTC),hour(UTC),value,day(KST),hour(KST) location:67_99 Start : 20241201\n"


def example(tmp_path, extra=""):
    folder = tmp_path / "raw" / "2024"
    folder.mkdir(parents=True)
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("nx,ny,weather_nx,weather_ny\n67,99,67,99\n66,99,67,99\n")
    with ZipFile(folder / "sample.zip", "w") as archive:
        for element, value in zip(
            ("기온", "강수", "습도", "풍속", "강수형태"), (-1, 0, 70, 2, 0), strict=True
        ):
            missing = -50 if element == "기온" else -1
            rows = (
                f"31,2300,{value},32,0800\nStart : 20250101\n1,0000,{missing},1,0900\n"
            )
            archive.writestr(
                f"산성동_{element}_202412_202501.csv",
                HEADER + rows + (extra if element == "기온" else ""),
            )
    return (
        folder.parent,
        mapping,
        tmp_path / "out",
        datetime(2024, 12, 31, 23),
        datetime(2025, 1, 1, 1),
    )


def test_month_rollover_proxy_and_sentinels(tmp_path):
    args = example(tmp_path, HEADER + "31,2300,-1,32,0800\n")
    report = run(*args)
    assert report["duplicates"] == 1
    data = pd.read_parquet(args[2] / "2025.parquet")
    assert len(data) == 4 and data.is_proxy.sum() == 2
    assert data.weather_nx.eq(67).all()
    first = data[data.observed_at_kst == datetime(2025, 1, 1, 8)]
    assert len(first) == 2 and first.temperature_c.eq(-1).all()
    assert first.precipitation_1h_mm.eq(0).all()
    assert first.precipitation_type.eq(0).all()
    nine = data[data.observed_at_kst == datetime(2025, 1, 1, 9)]
    assert sorted(nine.is_proxy.tolist()) == [False, True]
    assert nine[list(report["source_nulls"])].isna().all().all()
    with pytest.raises(FileExistsError):
        run(*args)


@pytest.mark.parametrize(
    ("extra", "error"), [("31,2300,1,32,0800", "충돌"), ("31,2300,-1,31,0800", "KST")]
)
def test_bad_source_not_published(tmp_path, extra, error):
    args = example(tmp_path, HEADER + extra)
    with pytest.raises(ValueError, match=error):
        run(*args)
    assert not args[2].exists()


@pytest.mark.parametrize("mapping_changed", [True, False])
def test_weather_inputs_replaced_before_publish(tmp_path, monkeypatch, mapping_changed):
    args = example(tmp_path)
    write = pd.DataFrame.to_parquet

    def replace_after_read(frame, *a, **kw):
        write(frame, *a, **kw)
        source = args[1] if mapping_changed else args[0] / "2024/sample.zip"
        source.write_bytes(b"changed")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", replace_after_read)
    with pytest.raises(ValueError, match="매핑이 변경"):
        run(*args)
    assert not args[2].exists()


def test_incomplete_hours(tmp_path):
    args = example(tmp_path)
    with pytest.raises(ValueError, match="누락"):
        run(*args[:-1], datetime(2025, 1, 1, 2))
