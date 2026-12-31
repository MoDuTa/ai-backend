"""서울 정각 관측과 당일 출발 운행의 품질 진단 경계를 검사한다."""

from datetime import date

import pandas as pd
import pytest

from ai_backend.rebalancing.evaluation.seoul_quality import (
    measure,
    stock_summary,
    trip_summary,
)
from ai_backend.simulation.seoul import DAY, EPOCH


def test_stock_ratios_keep_zero_and_exclude_missing_or_invalid_capacity():
    capacity = pd.Series({"1": 10, "2": 0, "3": 20})
    hourly = pd.DataFrame({"1": [0, 10, 15, 20, 40], "2": [22] * 5, "4": [30] * 5})
    row, stations = stock_summary(capacity, hourly)
    assert row["valid"] == 5 and row["zero"] == 1
    assert row["missing_stocks"] == 5 and row["missing_midnight"] == 1
    assert row["invalid_capacity"] == 1
    assert row["over_100"] == 3 and row["over_150"] == 2
    assert row["at_least_200"] == 2 and row["at_least_400"] == 1
    assert row["ever_over_100"] == 1 and row["max_pct"] == 400
    assert pd.isna(stations.loc["3", "max_pct"])
    with pytest.raises(ValueError, match="정각 관측"):
        stock_summary(capacity, hourly[["4"]])


def test_same_station_short_ride_is_only_flagged_and_cross_midnight_belongs_to_start():
    trips = pd.DataFrame(
        [
            (-1, 10, 1, 1),
            (0, 119, 1, 1),
            (0, 120, 1, 1),
            (0, 299, 1, 2),
            (0, 300, 2, 2),
            (0, 119, 1, 2),
            (DAY - 1, DAY + 9, 1, 1),
            (DAY, DAY + 1, 2, 2),
            (1, 0, 1, 2),
            (0, 1, 0, 2),
            (0, 1, 1, 99),
        ],
        columns=["start", "end", "origin", "destination"],
    )
    row = trip_summary(EPOCH, trips, pd.Index(["1", "2"]))
    assert row == {
        "starts": 9,
        "invalid": 2,
        "unmapped": 1,
        "local": 6,
        "same_station": 4,
        "same_under_2m": 2,
        "same_2m_or_longer": 2,
        "other_under_2m": 1,
        "under_5m": 5,
        "without_suspects": 4,
        "suspect_bike_seconds": 129,
    }


@pytest.mark.parametrize("day", [date(2025, 1, 9), date(2025, 9, 4), date(2025, 11, 1)])
def test_non_training_days_refused_before_read(tmp_path, day):
    with pytest.raises(ValueError, match="학습"):
        measure(tmp_path, tmp_path, day)
