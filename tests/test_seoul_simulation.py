from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ai_backend.features.registry import STATION_SNAPSHOTS
from ai_backend.simulation.policies import compare
from ai_backend.simulation.return_policy import load_policy
from ai_backend.simulation.seoul import HISTORY, INVENTORY, replay


def closest_candidate_policy():
    return lambda observation: observation.candidates[0].station_no


def invalid_policy():
    return lambda observation: -1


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
        header + "2022-02-01 00:15:00,002,2022-02-01 01:00:00,003\n", encoding="utf-8"
    )
    inventory = drive / INVENTORY
    inventory.mkdir(parents=True)
    for month, day, values in (
        ("2022-01", "2022-01-31", [15, 0, 3]),
        ("2022-02", "2022-02-01", [16, 0, 1]),
    ):
        pd.DataFrame(
            {
                "station_no": ["1", "2", "3"],
                "stock_count": values,
                "observed_at_kst": pd.Timestamp(day),
            }
        ).to_parquet(inventory / f"{month}.parquet")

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
    assert result["mae"] == 0 and result["samples"] == 3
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
