"""서울 마일리지 실험은 실자료나 평가일에 의존하지 않는다."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.engine.events import Trip
from ai_backend.rebalancing.engine.mileage import MileageLedger, MileageState, _bucket
from ai_backend.rebalancing.engine.seoul_mileage import SeoulMileage
from ai_backend.rebalancing.evaluation.seoul_mileage import summarize_riders

AT = datetime(2025, 9, 20, tzinfo=timezone(timedelta(hours=9)))


def test_durations_and_overlapping_assignments():
    trips = [
        Trip(
            str(i),
            AT + timedelta(seconds=start),
            AT + timedelta(seconds=start + length),
            "1",
            "1" if i == 0 else "2",
        )
        for i, (start, length) in enumerate(
            [(0, 7201), (60, 299), (90, 300), (7201, 3600), (10801, 7200)]
        )
    ]
    row = summarize_riders(trips, 101, 1)
    assert row == summarize_riders(reversed(trips), 101, 1)
    assert row == {
        "seed": 101,
        "pool_size": 1,
        "frequent": False,
        "trips": 5,
        "unique_riders": 1,
        "repeat_riders": 1,
        "overlapping_trips": 2,
        "same_station": 1,
        "under_5": 1,
        "through_60": 2,
        "through_120": 1,
        "over_120": 1,
    }


def test_seoul_distribution_is_reproducible_and_separate():
    ordinary = SeoulMileage()
    heavy = SeoulMileage(100000, True)
    assert ordinary.rider(7, "ride") == f"sim-{_bucket('7/seoul/rider/ride', 50000)}"
    head = sum(int(heavy.rider(7, str(i))[4:]) < 20000 for i in range(5000))
    assert 2300 < head < 2700
    book = MileageLedger(AT, ["ride"], seoul=heavy, seed=7)
    restored = MileageState.from_dict(json.loads(json.dumps(book.snapshot().to_dict())))
    assert (
        MileageLedger(
            AT, ["ride"], seoul=heavy, opening=restored, seed=7
        ).input_digest()
        == book.input_digest()
    )
    with pytest.raises(ValueError, match="복원"):
        MileageLedger(AT, ["ride"], seoul=ordinary, opening=restored, seed=7)
    with pytest.raises(ValueError, match="서울"):
        MileageLedger(AT, [], seoul=heavy, region="other")
