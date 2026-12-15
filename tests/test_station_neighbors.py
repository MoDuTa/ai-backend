from datetime import date
from zipfile import ZipFile

import duckdb
import pandas as pd
import pytest

from ai_backend.preprocessing.station_neighbors import (
    build_sd,
    history_windows,
    sd_neighbors,
)
from ai_backend.preprocessing.station_od import od_neighbors, prepare_trips
from ai_backend.preprocessing.station_transit_map import Snapshot


def stations(month="2021-12", available="2022-01-01"):
    points = pd.DataFrame(
        {
            "station_no": ["1", "10", "2", "3", "4"],
            "latitude": [37.5, 37.5, 37.5, 37.512, 37.53],
            "longitude": [127.0] * 5,
        }
    )
    return Snapshot(
        date.fromisoformat(month + "-01"), date.fromisoformat(available), None, points
    )


def test_sd_cutoff_ties_self_and_publication(tmp_path):
    initial = stations()
    frame = sd_neighbors(initial, 2000, 20)
    first = frame[frame.station_no == "1"]
    assert first.neighbor_station_no.tolist() == ["2", "10", "3"]
    assert first.is_default.tolist() == [True, True, False]
    assert first["rank"].tolist() == [1, 2, 3]
    assert first.distance_m.tolist() == pytest.approx([0, 0, 1334.34], abs=0.1)
    results = build_sd(
        [initial, stations("2022-01", "2022-02-10"), stations("2022-02", "2022-03-01")],
        date(2022, 2, 1),
        date(2022, 2, 28),
        tmp_path,
        2000,
        20,
    )
    assert list(results["outputs"]) == ["2021-12.parquet", "2022-01.parquet"]


def test_rolling_window_skips_current_month():
    months = history_windows("2022-01", "2025-12", "2022-01", 12)
    assert months["2022-01"] == []
    assert months["2022-02"] == ["2022-01"]
    assert len(months["2025-12"]) == 12
    assert months["2025-12"][0] == "2024-12"
    assert months["2025-12"][-1] == "2025-11"


def test_od_changed_source_cannot_poison_retry(tmp_path, monkeypatch):
    from ai_backend.preprocessing import station_od

    archive = tmp_path / "trips.zip"
    cache = tmp_path / "cache"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "서울_2201.csv",
            (
                "대여일시,대여 대여소번호,대여소명,반납일시,반납대여소번호\n"
                "2022-01-01 07:00:00,1,역,2022-01-01 07:10:00,2\n"
            ).encode("cp949"),
        )
    original = archive.read_bytes()
    streams = station_od.csv_streams

    def replace_before_read(paths, **kwargs):
        assert paths[0] != archive
        archive.write_bytes(b"changed")
        yield from streams(paths, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(station_od, "csv_streams", replace_before_read)
        with pytest.raises(ValueError, match="원본 변경"):
            prepare_trips([archive], {"2022-01"}, cache)
    assert not list(cache.rglob("*.parquet"))
    archive.write_bytes(original)
    target, info = prepare_trips([archive], {"2022-01"}, cache)["2022-01"]
    assert target.parent.parent.name == "trips-v2"
    assert info["trips"] == 1 and info["sha256"] == station_od.checksum(archive)


def test_od_direction_denominator_and_late_return(tmp_path):
    archive = tmp_path / "trips.zip"
    body = """대여일시,대여 대여소번호,대여소명,반납일시,반납대여소번호
2022-01-01 07:00:00,00001,"서울,역",2022-01-01 07:10:00,00002
2022-01-02 07:00:00,2,역,2022-01-02 07:20:00,1
2022-01-03 07:00:00,1,역,2022-01-03 07:01:00,3
2022-01-31 23:59:00,1,역,2022-02-01 00:00:00,2
2022-01-01 07:00:00,1,역,2022-01-01 07:30:00,1
2022-01-01 07:00:00,1,역,2022-01-01 07:30:00,999
2022-01-01 07:00:00,2,역,2022-01-01 06:00:00,1
"""
    with ZipFile(archive, "w") as z:
        z.writestr("서울_2201.csv", body.encode("cp949"))
    prepared = prepare_trips([archive], {"2022-01"}, tmp_path / "cache")
    paths = [prepared["2022-01"][0]]
    with duckdb.connect() as db:
        feb = od_neighbors(db, paths, stations(), date(2022, 2, 1), 1)
        mar = od_neighbors(db, paths, stations(), date(2022, 3, 1), 1)
    first = feb[feb.station_no == "1"].iloc[0]
    assert first.neighbor_station_no == "2"
    assert first.outbound_count == first.inbound_count == 1
    assert first.movement_ratio == pytest.approx(2 / 3)
    assert first.median_duration_min == 15
    next_month = mar[mar.station_no == "1"].iloc[0]
    assert next_month.total_count == 3 and next_month.median_duration_min == 10
    assert next_month.outbound_count == 2
    with pytest.raises(ValueError, match="누락"):
        prepare_trips([archive], {"2022-01", "2022-02"}, tmp_path / "cache")
