import gzip
import json

import pandas as pd
import pytest

from ai_backend.preprocessing.daejeon_stations import monthly, official


def inputs():
    coords = pd.DataFrame(
        [
            ("2024-12", "ST0007", 36.34, 127.38, 67, 100, "서구"),
            ("2025-02", "ST0007", 36.36, 127.41, 68, 100, "유상구"),
            ("2025-02", "ST0001", 36.34, 127.38, 67, 100, "유성구"),
        ],
        columns=[
            "snapshot_month",
            "station_no",
            "latitude",
            "longitude",
            "nx",
            "ny",
            "district",
        ],
    )
    events = pd.DataFrame(
        [
            ("2024-12", "ST0007", 1, 1, 0, 1),
            ("2025-02", "ST0002", 1, 1, 1, 0),
            ("2025-02", "ST0007", 1, 1, 1, 0),
        ],
        columns=[
            "snapshot_month",
            "station_no",
            "observed_buckets",
            "observed_days",
            "monthly_rentals",
            "monthly_returns",
        ],
    )
    grids = pd.DataFrame(
        [(67, 100, 67, 100), (68, 100, 67, 100)],
        columns=["nx", "ny", "weather_nx", "weather_ny"],
    )
    return coords, events, grids


def test_changed_activity_is_not_published(tmp_path, monkeypatch):
    from ai_backend.preprocessing import daejeon_stations as stations

    coords, events, grids = inputs()
    locations, mapping, city, output = (
        tmp_path / p for p in ("coords", "grid", "city", "out")
    )
    coords.assign(station_name="역").to_csv(locations, index=False)
    grids.to_csv(mapping, index=False)
    city.touch()
    month = tmp_path / "2024-12.parquet"
    month.write_bytes(b"before")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "range": ["2024-12", "2024-12"],
                "outputs": {"2024-12": {"sha256": stations.checksum(month)}},
                "citywide_no_rentals_12h_kst_half_open": [],
            }
        ),
        encoding="utf8",
    )

    def changed(*args):
        month.write_bytes(b"after")
        return events

    monkeypatch.setattr(stations, "activity", changed)
    monkeypatch.setattr(stations, "official", lambda *_: coords)
    with pytest.raises(ValueError, match="월별 실적이 변경"):
        stations.run(locations, mapping, tmp_path, city, tmp_path, output)
    assert not list(output.rglob("*.parquet"))


def test_previous_location_and_missing_evidence():
    frame = monthly(*inputs())
    a, b = frame[frame.station_no == "ST0007"].to_dict("records")
    assert pd.isna(a["grid_changed"]) and a["monthly_rentals"] == 0
    assert a["month_end_exclusive_kst"] == pd.Timestamp("2025-01-01")
    assert b["previous_location_month"] == "2024-12" and b["grid_changed"]
    assert b["distance_from_previous_m"] > 1000 and b["weather_nx"] == 67
    assert pd.isna(b["district"]) and b["district_raw"] == "유상구"
    missing = frame.loc[~frame.has_location].iloc[0]
    assert missing.station_no == "ST0002" and pd.isna(missing.nx) and missing.has_events
    excluded = frame.loc[frame.excluded_from_trips].iloc[0]
    assert not excluded.has_events and pd.isna(excluded.monthly_returns)
    assert frame.rack_count.isna().all()


def test_duplicate_and_missing_grid():
    coords, events, grids = inputs()
    with pytest.raises(ValueError, match="중복"):
        monthly(pd.concat([coords, coords]), events, grids)
    with pytest.raises(ValueError, match="매핑"):
        monthly(coords, events, grids.head(1))


def test_official_sources_are_separate_and_complete(tmp_path):
    city = tmp_path / "station_20260624.csv"
    city.write_text(
        "번호,대여소명,소재지,행정동,주소\nST0007,이전 이름,서구,둔산동,주소\n",
        encoding="cp949",
    )
    item = {
        "rntstnId": "ST0007",
        "rntstnNm": "새 이름",
        "lcgvmnInstCd": "3000000000",
        "lat": "36.34",
        "lot": "127.38",
        "lotnoAddr": "지번",
        "bcyclDataCrtrYmd": "20261128",
        "operBgngHrCn": "000000",
        "operEndHrCn": "235959",
        "rntstnOperDayoffDayCn": "연중무휴",
    }
    for total in (1, 2):
        with gzip.open(tmp_path / "page_0001.json.gz", "wt", encoding="utf8") as f:
            json.dump(
                {
                    "header": {"resultCode": "K0"},
                    "body": {"totalCount": total, "pageNo": 1, "item": [item]},
                },
                f,
            )
        if total == 1:
            data = official(city, tmp_path)
            assert data.station_name.tolist() == ["이전 이름", "새 이름"]
            assert pd.isna(data.iloc[0].latitude) and data.rack_count.isna().all()
        else:
            with pytest.raises(ValueError, match="건수"):
                official(city, tmp_path)
