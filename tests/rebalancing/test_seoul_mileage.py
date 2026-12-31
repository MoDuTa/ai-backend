"""서울 마일리지 실험은 실자료나 평가일에 의존하지 않는다."""

from datetime import datetime, timedelta, timezone

from ai_backend.rebalancing.engine.events import Trip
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
