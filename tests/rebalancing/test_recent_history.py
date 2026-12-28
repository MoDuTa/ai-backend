"""자정 직전 실적과 첫 회차부터 교체되는 모의 운행의 경계."""

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from ai_backend.rebalancing.adapters import daejeon, seoul
from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.observations import (
    encode_observation,
)
from ai_backend.rebalancing.predictors import FixedDemandPredictor

DAY = date(2025, 1, 1)
START = datetime(2025, 1, 1)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_previous_year_sparse_counts_and_estimates(tmp_path, region, monkeypatch):
    # 23:10은 빠지고 00:00은 새 에피소드에 속한다. 23:20은 사후 추정이다.
    frame = pd.DataFrame(
        {
            "station_no": "1",
            "bucket_start_kst": [
                START - timedelta(minutes=i) for i in (60, 40, 30, 20, 10, 0)
            ],
            "rental_count": [0, 0, None, 4, 0, 90],
            "return_count": [0, 0, 1, 0, 2, 90],
            "usage_status": [
                "observed",
                "estimated_zero",
                "observed",
                "observed",
                "observed",
                "observed",
            ],
        }
    )
    if region == "seoul":
        folder = tmp_path / "processed/bike/seoul/rental_10min"
        folder.mkdir(parents=True)
        load = lambda: seoul._recent_hour(tmp_path, START)
        assert load().missing_months == ["2024-12"]
        frame.to_parquet(folder / "2024-12.parquet")
    else:
        publication = {"outputs": {}}

        def load():
            return daejeon._previous_hour(tmp_path, DAY, publication)

        assert load().missing_months == ["2024-12"]
        publication["outputs"]["2024-12"] = {}

        def counts(root, day, **kwargs):
            assert day == date(2024, 12, 31)
            return frame

        monkeypatch.setattr(daejeon.daejeon, "monthly_counts", counts)
    hour = load()
    assert hour.history("1") == (
        Usage(0, 0),
        Usage(),
        Usage(),
        Usage(None, 1),
        Usage(4, 0),
        Usage(0, 2),
    )
    assert hour.summary(["1"]) == {
        "missing_months": [],
        "slots": {
            "absent": 1,
            "observed_zero": 1,
            "incomplete": 1,
            "estimated_zero": 1,
            "observed": 2,
        },
    }
    with pytest.raises(ValueError, match="중복"):
        hour.add(frame.iloc[[0]], str)


def test_midnight_carry_and_new_departure_do_not_replay_previous_rental():
    start = START.replace(tzinfo=seoul.KST)
    s = StationState(
        "1",
        "c",
        10,
        0,
        True,
        usage_history=(Usage(),) * 5 + (Usage(1, None),),
        pending_pickup=0,
        pending_delivery=0,
    )
    city = NetworkSnapshot(start, (s,), (CenterState("c", 0, 0, 0, 0),))
    zero = Demand(0, 0)
    engine = SimulationEngine(
        city,
        [Trip("new", start, start + timedelta(minutes=11), "1", "1")],
        carry_in=[Trip("carry", start - timedelta(minutes=2), start, "1", "1")],
        predictor=FixedDemandPredictor(StationForecast(zero, zero, zero)),
        operating_ranges=lambda s: {"1": InventoryRange(1, 5, 8)},
    )
    for step in range(7):
        obs = encode_observation(engine.observe())
        assert obs.active.tolist() == [True]
        if step in (0, 1, 3, 6):
            expected = {
                0: ([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]),
                1: ([1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]),
                3: ([0, 0, 1, 2, 0, 0], [1, 1, 1, 1, 0, 0]),
                6: ([0, 0, 0, 0, 1, 2], [1, 1, 1, 1, 1, 1]),
            }[step]
            assert obs.recent_counts[0].tolist() == expected[0]
            assert obs.recent_valid[0].tolist() == expected[1]
            assert obs.window_valid[0].tolist() == [
                all(expected[1][i : i + 2]) for i in (0, 2, 4)
            ]
        assert engine.balance.total == 1
        if step < 6:
            engine.step()
