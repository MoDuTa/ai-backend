from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ai_backend.features.registry import STATION_SNAPSHOTS
from ai_backend.simulation.policies import compare
from ai_backend.simulation.return_policy import load_policy
from ai_backend.simulation.seoul import HISTORY, INVENTORY, daily_trips, replay


def closest_candidate_policy():
    return lambda observation: observation.candidates[0].station_no


def invalid_policy():
    return lambda observation: -1


@pytest.mark.parametrize(
    ("trips", "initial", "at_nine", "missed"),
    [
        pytest.param(
            [
                ("07:50:00", 1, "08:10:30", 2),
                ("08:10:30", 2, "08:30:00", 1),
            ],
            [1, 0],
            [1, 0],
            0,
            id="return-and-rerent-same-bike",
        ),
        pytest.param(
            [("08:10:30", 2, "08:10:30", 1)],
            [1, 0],
            [1, 0],
            1,
            id="instant-trip-from-empty-station",
        ),
        pytest.param(
            [("08:10:30", 1, "08:10:30", 2)],
            [1, 0],
            [0, 1],
            0,
            id="instant-trip-with-available-bike",
        ),
    ],
)
def test_same_second_returns_and_departures(tmp_path, trips, initial, at_nine, missed):
    day = date(2022, 1, 5)
    station = tmp_path / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,station_name,latitude,longitude\n"
        "2021-11,2021-12-01,001,A,37.5,127.0\n"
        "2021-11,2021-12-01,002,B,37.5005,127.0\n",
        encoding="utf-8",
    )
    history = tmp_path / HISTORY / "2022" / "서울_2201.csv"
    history.parent.mkdir(parents=True)
    history.write_text(
        "대여일시,대여 대여소번호,반납일시,반납 대여소번호,자전거번호\n"
        + "".join(
            f"{day} {depart},{origin},{day} {arrive},{destination},BIKE-1\n"
            for depart, origin, arrive, destination in trips
        ),
        encoding="utf-8",
    )
    inventory = tmp_path / INVENTORY / "2022-01.parquet"
    inventory.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["1", "2", "1", "2"],
            "stock_count": initial + at_nine,
            "observed_at_kst": pd.to_datetime(
                [f"{day} 00:00"] * 2 + [f"{day} 09:00"] * 2
            ),
        }
    ).to_parquet(inventory)

    result = compare(tmp_path, day, day, tmp_path / "cache", 500, 1, 300)
    assert result["baseline"]["missed"] == result["fixed"]["missed"] == missed
    assert result["samples"] == 2
    assert result["mae"] == 0


@pytest.mark.parametrize(
    ("offer_limit", "daily_budget", "first_day_offers"),
    [
        pytest.param(3, 1500, 2, id="both-returns-eligible"),
        pytest.param(1, 1500, 1, id="offer-limit"),
        pytest.param(3, 500, 1, id="reserved-budget"),
    ],
)
def test_daily_incentive_limits_reset_at_midnight(
    tmp_path, offer_limit, daily_budget, first_day_offers
):
    first, last = date(2022, 1, 5), date(2022, 1, 6)
    station = tmp_path / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,station_name,latitude,longitude\n"
        "2021-11,2021-12-01,001,A,37.5,127.0\n"
        "2021-11,2021-12-01,002,B,37.5005,127.0\n",
        encoding="utf-8",
    )
    inventory = tmp_path / INVENTORY / "2022-01.parquet"
    inventory.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["1", "2"],
            "stock_count": [22, 0],
            "observed_at_kst": pd.Timestamp(first),
        }
    ).to_parquet(inventory)
    history = tmp_path / HISTORY / "2022" / "서울_2201.csv"
    history.parent.mkdir(parents=True)
    history.write_text(
        "대여일시,대여 대여소번호,반납일시,반납 대여소번호\n"
        "2022-01-05 23:50:00,001,2022-01-05 23:59:55,001\n"
        "2022-01-05 23:51:00,001,2022-01-05 23:59:59,001\n"
        "2022-01-06 00:00:00,001,2022-01-06 00:00:05,001\n",
        encoding="utf-8",
    )

    result = compare(
        tmp_path,
        first,
        last,
        tmp_path / "cache",
        reward=500,
        acceptance=1,
        radius_m=300,
        offer_limit=offer_limit,
        daily_budget=daily_budget,
    )
    moves = result["traces"]["fixed"].diversions.values()
    offered_at = sorted(pd.Timestamp(move.offered_at, unit="s") for move in moves)
    expected = [pd.Timestamp("2022-01-05 23:59:55")]
    if first_day_offers == 2:
        expected.append(pd.Timestamp("2022-01-05 23:59:59"))
    expected.append(pd.Timestamp("2022-01-06 00:00:05"))
    assert offered_at == expected
    assert result["offers"]["fixed"] == len(expected)
    # All detours arrive after midnight. The offer uses the budget of its
    # original day even though the points are paid on the following arrival.
    assert [row["fixed"]["points"] for row in result["days"]] == [
        0,
        500 * len(expected),
    ]


def test_policy_replay_uses_compared_inputs_and_only_processed_events(tmp_path):
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    day = date(2022, 1, 5)
    station = drive / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station_text = (
        "snapshot_month,portal_modified_date,station_no,station_name,latitude,longitude\n"
        "2021-11,2021-12-01,001,A,37.5,127\n"
        "2021-11,2021-12-01,002,B,37.6,127\n"
        "2021-11,2021-12-01,003,C,37.7,127\n"
    )
    station.write_text(station_text, encoding="utf-8")
    history = drive / HISTORY / "2022" / "서울_2201.csv"
    history.parent.mkdir(parents=True)
    header = "대여일시,대여 대여소번호,반납일시,반납 대여소번호\n"
    pairs = [(2, 3), (2, 1), (1, 2), (9, 1), (1, 9), (1, 1)]
    rows = [
        f"2022-01-05 {hour:02d}:00,{a},2022-01-05 {hour:02d}:10,{b}\n"
        for hour, (a, b) in enumerate(pairs, 1)
    ]
    history.write_text(header + "".join(rows), encoding="utf-8")
    inventory = drive / INVENTORY / "2022-01.parquet"
    inventory.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["1"],
            "stock_count": [2],
            "observed_at_kst": [pd.Timestamp(day)],
        }
    ).to_parquet(inventory)
    traces = compare(drive, day, day, cache, 500, 1, 300)["traces"]
    historical = replay(drive, day, cache)
    assert historical["mapped_trips"] == 4
    assert historical["trips"][0] == [3600, 4200, 1, 2]
    expected = [
        [7200, 7800, 1, 0, "return_only"],  # External inflow, known origin.
        [10800, 11400, 0, 1, "departure_only"],
        [15000, 15000, 0, 0, "return_only"],  # Unknown origin: station event only.
        [18000, 18000, 0, 0, "departure_only"],
        [21600, 22200, 0, 0],
    ]
    # Drive updates can replace row IDs, coordinates and station names together.
    history.write_text(header + "".join(reversed(rows)) + rows[0], encoding="utf-8")
    station.write_text(
        station_text.replace("A,37.5", "이전한 A,37.51"), encoding="utf-8"
    )
    for trace in traces.values():
        result = replay(drive, day, cache, trace)
        assert result["trips"] == expected
        assert result["stations"][0] == [1, "A", 37.5, 127]
    actual = replay(drive, day, cache)
    assert actual["mapped_trips"] == 5
    assert actual["stations"][0] == [1, "이전한 A", 37.51, 127]
    traces["baseline"].inputs.months["2022-01"].unlink()
    with pytest.raises(ValueError, match="정책 비교를 다시 실행"):
        replay(drive, day, cache, traces["baseline"])


@pytest.mark.parametrize("with_bike_column", [True, False])
def test_year_boundary_keeps_single_source_trips_and_rental_month_ids(
    tmp_path, with_bike_column
):
    drive, cache = tmp_path / "drive", tmp_path / "cache"
    # Identical times and stations can describe several real rides. One copy of A
    # overlaps; the other A and B are December-only, and C and D are January-only.
    header = "대여일시,대여 대여소번호,반납일시,반납 대여소번호"

    def row(start, end, bike):
        base = f"{start},001,{end},002"
        return base + (f",{bike}" if with_bike_column else "")

    start, end = "2022-12-31 23:55:00", "2023-01-01 00:05:00"
    dec = [row(start, end, bike) for bike in ("A", "A", "B")]
    jan = [row(start, end, bike) for bike in ("A", "C")]
    jan.append(row("2022-12-31 23:58:00", end, "D"))
    jan.append(row("2023-01-01 10:00:00", "2023-01-01 11:00:00", "E"))
    for year, suffix, rows in [(2022, "2212", dec), (2023, "2301", jan)]:
        folder = drive / HISTORY / str(year)
        folder.mkdir(parents=True)
        (folder / f"서울_{suffix}.csv").write_text(
            "\n".join([header + (",자전거번호" if with_bike_column else ""), *rows]),
            encoding="utf-8",
        )
    dec_trips = daily_trips(drive, date(2022, 12, 31), cache)
    jan_trips = daily_trips(drive, date(2023, 1, 1), cache)
    dec_base, jan_base = 202212 << 32, 202301 << 32
    expected = {dec_base, dec_base + 1, dec_base + 2, jan_base + 2}
    if with_bike_column:
        expected.add(jan_base + 1)
    assert set(dec_trips.id) == expected
    assert set(jan_trips.id) == expected | {jan_base + 3}
    assert dec_trips.id.is_unique and jan_trips.id.is_unique


def test_cross_month_replay_and_fixed_reward(tmp_path: Path):
    drive = tmp_path / "drive"
    cache = tmp_path / "cache"
    station = drive / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,station_name,latitude,longitude\n"
        "2021-11,2021-12-01,001,A,37.5,127.0\n"
        "2021-11,2021-12-01,002,B,37.5005,127.0\n"
        "2021-11,2021-12-01,003,C,37.6,127.1\n"
        "2022-01,2022-02-01,001,이전한 A,37.7,127.1\n",
        encoding="utf-8",
    )
    history = drive / HISTORY / "2022"
    history.mkdir(parents=True)
    header = "대여일시,대여 대여소번호,반납일시,반납 대여소번호\n"
    (history / "서울_2201.csv").write_text(
        header + "2022-01-31 23:58:00,003,2022-01-31 23:59:59,001\n"
        "2022-01-31 23:59:30,003,2022-02-01 00:10:00,003\n",
        encoding="cp949",
    )
    (history / "서울_2202.csv").write_text(
        header + "2022-01-31 23:59:30,003,2022-02-01 00:10:00,003\n"
        "2022-02-01 00:15:00,002,2022-02-01 01:00:00,003\n",
        encoding="utf-8",
    )
    inventory = drive / INVENTORY
    inventory.mkdir(parents=True)
    for month, day, values in (
        ("2022-01", "2022-01-31", [15, 0, 3]),
        ("2022-02", "2022-02-01", [16, 0, 1]),
    ):
        observations = pd.DataFrame(
            {
                "station_no": ["1", "2", "3"],
                "stock_count": values,
                "observed_at_kst": pd.Timestamp(day),
            }
        )
        if month == "2022-02":
            # After the carryover arrives, baseline stock at station 3 is 2, not 3.
            later = observations.assign(
                stock_count=[16, 0, 2], observed_at_kst=pd.Timestamp("2022-02-01 02:00")
            )
            observations = pd.concat([observations, later], ignore_index=True)
        observations.to_parquet(inventory / f"{month}.parquet")

    jan, feb = date(2022, 1, 31), date(2022, 2, 1)
    data = replay(drive, feb, cache)
    assert data["snapshot_month"] == "2021-11"
    assert data["snapshot_published_on"] == "2021-12-01"
    assert data["stations"][0] == [1, "A", 37.5, 127.0]
    assert len(data["trips"]) == 2
    assert data["trips"][0][:2] == [-30, 600]
    result = compare(drive, jan, feb, cache, 500, 1, 300)
    assert list(result["traces"]) == ["baseline", "fixed"]
    assert [row["fixed"]["points"] for row in result["days"]] == [0, 500]
    assert result["baseline"]["missed"] == 1
    assert result["fixed"]["missed"] == 0
    assert result["mae"] == 0 and result["samples"] == 6
    control = compare(drive, jan, feb, cache, 500, 0, 300)
    assert control["baseline"] == control["fixed"]
    with pytest.raises(ValueError, match="00:00"):
        compare(drive, date(2022, 1, 30), jan, cache, 500, 1, 300)

    study = compare(
        drive,
        jan,
        feb,
        cache,
        500,
        1,
        300,
        rl_factory=f"{__name__}:closest_candidate_policy",
        offer_limit=1,
        daily_budget=500,
    )
    assert study["rl"] == study["fixed"]
    assert study["offers"] == {"baseline": 0, "fixed": 1, "rl": 1}
    rl_trace = study["traces"]["rl"]
    decision_day = replay(drive, jan, cache, rl_trace, jan)
    assert [r["decision"] for r in decision_day["offers"]] == ["수락"]
    assert decision_day["offers"][0]["target"] == "B (2)"
    assert any(row[1:] == [86399, 2, 0, "through"] for row in decision_day["trips"])
    next_day = replay(drive, feb, cache, rl_trace, jan)
    assert any(
        row[0] == -1 and row[1] > 0 and row[2:] == [0, 1, "detour"]
        for row in next_day["trips"]
    )
    no_incentive = replay(drive, feb, cache, study["traces"]["baseline"], jan)
    assert not any(leg[2] == 1 for leg in no_incentive["trips"])
    assert (
        replay(drive, jan, cache, control["traces"]["fixed"], jan)["offers"][0][
            "decision"
        ]
        == "거절"
    )
    for limits in ({"offer_limit": 0}, {"daily_budget": 499}):
        limited = compare(drive, jan, feb, cache, 500, 1, 300, **limits)
        assert limited["offers"]["fixed"] == 0
        assert limited["fixed"] == limited["baseline"]
    with pytest.raises(ValueError, match="후보에 없는"):
        compare(
            drive, jan, feb, cache, 500, 1, 300, rl_factory=f"{__name__}:invalid_policy"
        )
    with pytest.raises(ValueError, match="불러올 수 없습니다"):
        load_policy("no.such.module:load")
