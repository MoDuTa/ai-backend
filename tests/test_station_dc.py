import json
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from ai_backend.features.dataset_catalog import list_datasets, preview_row
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
)
from ai_backend.preprocessing.station_dc import (
    build_dc,
    compare,
    correlations,
    prior_city_hours,
)


def test_unobserved_weeks_do_not_lower_city_threshold(tmp_path):
    start = datetime(2024, 1, 31)
    path = tmp_path / "2024-01.parquet"
    pd.DataFrame([
        (start - timedelta(days=days) + timedelta(minutes=10 * slot), n, n)
        for days, n in [(0, 1), (7, 20)] for slot in range(6)
    ], columns=["bucket_start_kst", "rental_count", "return_count"]).to_parquet(path)
    with duckdb.connect() as db:
        assert not prior_city_hours(db, [path], start, start + timedelta(days=1))[0]


def test_pairwise_hours_exclude_missing_and_constant_stations():
    values = np.array([[1, 2, 9, 5], [2, 4, 0, 10], [3, 3, 3, 3]])
    mask = np.ones_like(values, dtype=float)
    mask[1, 2] = 0
    result = correlations(values, mask, mask @ mask.T)
    assert result[0, 1] == pytest.approx(1.0)
    assert np.isnan(result[2]).all()
    assert np.isnan(result.diagonal()).all()


def test_threshold_is_inclusive_and_top_ten_are_deterministic():
    ids = np.arange(1, 13).astype(str)
    rental = np.tile(np.arange(72), (12, 1))
    observed = np.ones_like(rental, dtype=bool)
    observed[:, 24:] = False
    _, links = compare(ids, rental, rental * 0, observed, np.ones_like(observed))
    assert set(links.direction) == {"rental"}
    assert set(links[links.basis == "observed"].min_hours) == {24}
    assert set(links[links.basis == "with_zeros"].min_hours) == {24, 72}
    first = links.query(
        "station_no == '1' and basis == 'with_zeros' and min_hours == 72"
    )
    assert first.neighbor_station_no.tolist() == ids[1:11].tolist()
    assert first.common_hours.eq(72).all()
    assert not (links.station_no == links.neighbor_station_no).any()


def test_default_720_common_hours_and_direction_specific_zero_ratios():
    # 둘의 공통 시간은 첫 720시간뿐입니다. 마지막 한 칸의 큰 값은 제외합니다.
    ids = np.array(["1", "2", "3"])
    valid = np.ones((3, 721), dtype=bool)
    valid[1, -1] = False
    valid[2, -2:] = False
    rentals = np.zeros(valid.shape, dtype=int)
    rentals[:, :120] = 2
    rentals[0, 120:125] = 1
    rentals[1, 125:130] = 1
    rentals[0, -1] = 200
    returns = np.zeros_like(rentals)
    returns[:, :240] = 1
    summary, links = compare(
        ids, rentals, returns, np.zeros_like(valid), valid, default_only=True
    )
    assert summary.is_default.all() and links.is_default.all()
    assert set(links.station_no) == {"1", "2"}
    assert len(links) == 4
    assert links.common_hours.eq(720).all()
    by_direction = links[links.station_no == "1"].set_index("direction")
    rental = by_direction.loc["rental"]
    assert rental.station_active_hours == 125
    assert rental.neighbor_active_hours == 125
    assert rental.both_active_hours == 120
    assert rental.either_active_hours == 130
    assert rental.both_zero_hours == 590
    assert rental.both_zero_ratio == pytest.approx(590 / 720)
    assert by_direction.loc["return"].both_zero_ratio == pytest.approx(480 / 720)


def test_dc_does_not_read_next_month_or_use_boundary_observations(tmp_path):
    station = tmp_path / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n"
        "2024-01,2023-12-31,1,60,127\n2024-01,2023-12-31,2,60,127\n"
        "2024-02,2024-02-01,3,60,127\n",
        encoding="utf8",
    )
    trips = tmp_path / RENTAL_COUNTS
    stocks = tmp_path / INVENTORY_COUNTS
    trips.mkdir(parents=True)
    stocks.mkdir(parents=True)
    cutoff = datetime(2024, 2, 1)
    hour = timedelta(hours=1)
    step = timedelta(minutes=10)
    # 1번의 21시와 23시는 양쪽에 거래가 있지만 23시의 종료 재고는 마감 시각입니다.
    # 2번은 서울 전체의 수집 상태를 확인할 수 있도록 거래를 채웁니다.
    rows = [("2", cutoff - i * step, 1, 1) for i in range(1, 19)]
    # 추정 0건을 허용하려면 비교할 과거 동일 요일·시간대 실적이 필요합니다.
    rows.extend(("2", cutoff - timedelta(weeks=1) - i * step, 1, 1) for i in range(1, 19))
    rows.extend(("1", cutoff - i * step, 1, 1) for i in (18, 13, 6, 1))
    pd.DataFrame(
        rows, columns=["station_no", "bucket_start_kst", "rental_count", "return_count"]
    ).to_parquet(trips / "2024-01.parquet")
    pd.DataFrame(
        [("1", cutoff - i * hour, 0) for i in (3, 2, 1, 0)],
        columns=["station_no", "observed_at_kst", "stock_count"],
    ).to_parquet(stocks / "2024-01.parquet")
    for directory in (trips, stocks):
        (directory / "2024-02.parquet").write_bytes(b"must not be read")
    out = tmp_path / "processed/bike/seoul/mappings/dc"
    build_dc(tmp_path, out, "2024-02")
    folder = out / "2024-02"
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    assert manifest["default_min_hours"] == 720
    assert manifest["default_basis"] == "with_zeros"
    assert manifest["thresholds"] == [720]
    neighbors = pq.read_schema(folder / "neighbors.parquet")
    for key in ("station_no", "neighbor_station_no"):
        assert neighbors.field(key).type == neighbors.field("apply_month").type
    entries = [
        entry
        for entry in list_datasets(tmp_path, tmp_path / "training_sets")
        if any(path.parent == folder for path in entry.files)
    ]
    assert len(entries) == 3
    assert all(
        entry.registered and entry.period == "2024-02-01 ~ 2024-02-29"
        for entry in entries
    )
    assert {entry.files[0].name for entry in entries} == {
        "hourly.parquet",
        "neighbors.parquet",
        "comparison.csv",
    }
    assert preview_row(folder / "neighbors.parquet")[1] == {}
    assert not any("2024-02.parquet" in key for key in manifest["sources"])
    hours = pd.read_parquet(folder / "hourly.parquet")
    assert set(hours.station_no) == {"1", "2"}
    one = hours[hours.station_no == "1"].set_index("hour_start_kst")
    assert one.loc[cutoff - 3 * hour, "estimated_zero_slots"] == 4
    assert one.loc[cutoff - 3 * hour, "rental_count"] == 2
    assert one.loc[cutoff - 2 * hour, "rental_count"] == 0
    assert pd.isna(one.loc[cutoff - hour, "rental_count"])
    assert one.loc[cutoff - hour, "unknown_slots"] == 4
    with pytest.raises(FileExistsError):
        build_dc(tmp_path, out, "2024-02")
