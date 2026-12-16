import json
from zipfile import ZipFile

import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import daejeon_od, tashu_10min


def write_input(tmp_path, months):
    """월별 ZIP 멤버와 실제 10분 집계 manifest를 함께 준비한다."""
    folder = tmp_path / "raw"
    folder.mkdir()
    with ZipFile(folder / "타슈_20251231.zip", "w") as archive:
        for month, trips in months.items():
            year, mm = month.split("-")
            rows = ["대여일시,대여_대여소ID,반납일시,반납_대여소ID", *trips]
            archive.writestr(f"{year[2:]}년{mm}월.csv", "\n".join(rows).encode("cp949"))
    counts = tmp_path / "rental_10min"
    tashu_10min.run(folder, counts)
    return folder, counts


def test_od_cutoff_direction_duration_and_exclusions(tmp_path):
    folder, counts = write_input(
        tmp_path,
        {
            "2024-12": [
                "2024-12-02 10:00,ST0010,2024-12-02 10:01,ST0020",
                "2024-12-02 10:00,ST0020,2024-12-02 10:04,ST0010",
                "2024-12-02 10:00,ST0010,2024-12-02 10:10,ST0010",
                "2024-12-02 10:00,ST0000,2024-12-02 10:10,ST0010",
                "2024-12-02 10:00,ST0010,2024-12-02 10:10,ST1418",
                "2024-12-02 10:00,ST0010,2024-12-02 09:59,ST0020",
                "2024-12-31 23:47,ST0010,2025-01-01 00:00,ST0020",
            ],
            "2025-01": ["2025-01-02 11:00,ST0030,2025-01-02 11:01,ST0010"],
            "2025-02": ["2025-02-02 11:00,ST0010,2025-02-02 11:01,ST0040"],
        },
    )
    out = tmp_path / "od"
    report = daejeon_od.run(folder, counts, out, "2024-12", "2025-02")
    assert report["no_history"] == ["2024-12"]
    assert not (out / "2024-12.parquet").exists()
    assert report["inputs"]["2024-12"]["invalid"] == 1
    assert report["outputs"]["2025-01.parquet"]["pending_trips"] == 1
    jan = pd.read_parquet(out / "2025-01.parquet")
    assert jan.station_no.tolist() == ["ST0010", "ST0020"]
    assert jan.total_count.tolist() == [2, 2]
    assert jan.median_duration_min.tolist() == [2.5, 2.5]
    feb = pd.read_parquet(out / "2025-02.parquet")
    assert set(feb.station_no) == {"ST0010", "ST0020", "ST0030"}
    ab = feb.loc[feb.station_no == "ST0010"].iloc[0]
    assert (ab.neighbor_station_no, ab.outbound_count, ab.inbound_count) == (
        "ST0020",
        2,
        1,
    )
    assert ab.median_duration_min == 4
    assert ab.movement_ratio == 0.75
    assert (
        checksum(out / "2025-02.parquet")
        == report["outputs"]["2025-02.parquet"]["sha256"]
    )
    with pytest.raises(FileExistsError):
        daejeon_od.run(folder, counts, out, "2025-02", "2025-02")


def test_od_rolling_ties_and_untruncated_denominator(tmp_path):
    months = {
        str(m): [f"{m}-01 09:00,ST0010,{m}-01 09:05,ST0010"]
        for m in pd.period_range("2024-01", "2025-02", freq="M")
    }
    months["2024-01"].append("2024-01-31 23:59,ST0010,2024-02-01 00:01,ST0099")
    months["2024-02"].extend(
        f"2024-02-01 09:00,ST0010,2024-02-01 09:05,ST00{i}" for i in range(41, 19, -1)
    )
    folder, counts = write_input(tmp_path, months)
    out = tmp_path / "od"
    daejeon_od.run(folder, counts, out, "2025-02", "2025-02")
    frame = pd.read_parquet(out / "2025-02.parquet")
    assert "ST0099" not in set(frame.station_no)
    edges = frame.loc[frame.station_no == "ST0010"]
    assert edges.neighbor_station_no.tolist() == [f"ST00{i}" for i in range(20, 40)]
    assert edges.is_default.tolist() == [True] * 10 + [False] * 10
    assert edges.station_total.eq(22).all()
    assert edges.movement_ratio.eq(1 / 22).all()
    assert edges.outbound_count.dtype.kind == edges.inbound_count.dtype.kind == "i"
    assert edges.history_start.eq("2024-02").all()
    assert edges.history_end.eq("2025-01").all()


def test_od_reject_changed_archive(tmp_path):
    folder, counts = write_input(
        tmp_path,
        {
            "2024-12": ["2024-12-01 01:00,ST0010,2024-12-01 01:05,ST0011"],
            "2025-01": ["2025-01-01 01:00,ST0010,2025-01-01 01:05,ST0011"],
        },
    )
    manifest = counts / "manifest.json"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    info["archive_sha256"]["타슈_20251231.zip"] = "wrong"
    manifest.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="해시"):
        daejeon_od.run(folder, counts, tmp_path / "od", "2025-01", "2025-01")
    assert not (tmp_path / "od").exists()
