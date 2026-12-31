"""서울 마일리지 실험은 실자료나 평가일에 의존하지 않는다."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.engine.events import Trip
from ai_backend.rebalancing.engine.mileage import (
    MileageLedger,
    MileageLimits,
    MileageState,
    TrainingLimits,
    _bucket,
)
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


@pytest.mark.parametrize("history", ["U2", "U3"])
def test_pool_wide_ledger_and_carry(history):
    config = SeoulMileage(history=history)
    kw = {"limits": MileageLimits(city_monthly=4781326), "seoul": config, "seed": 101}
    book = MileageLedger(AT, ["t"], **kw)
    initial = book.snapshot()
    assert initial.city_spent == sum(initial.monthly.values()) == 3028100
    assert book.assumptions["opening_rounding_points"] == 73
    assert all(0 < v <= 6000 and v % 100 == 0 for v in initial.monthly.values())
    assert initial.monthly == MileageLedger(AT, [], **kw).snapshot().monthly
    if history == "U3":
        assert (
            sum(v for r, v in initial.monthly.items() if int(r[4:]) < 10000) == 1514000
        )
    book.advance(AT + timedelta(days=1))
    saved = MileageState.from_dict(json.loads(json.dumps(book.snapshot().to_dict())))
    restored = MileageLedger(saved.at, ["t2"], opening=saved, **kw)
    assert restored.assumptions["history"] == "U4"
    assert restored.snapshot().monthly == initial.monthly
    assert restored.budget == book.budget
    assert not MileageLedger(AT.replace(day=1), ["t"], **kw).snapshot().monthly
    with pytest.raises(ValueError, match="배분"):
        MileageLedger(
            AT,
            [],
            limits=kw["limits"],
            seoul=SeoulMileage(pool_size=5, history=history),
        )


def test_u0_training_and_legacy_comparison():
    limits = TrainingLimits(region="seoul", month="2025-09")
    book = MileageLedger(AT, ["a"], seoul=SeoulMileage(), limits=limits)
    assert book.budget is None and not book.snapshot().monthly
    legacy = MileageLedger(AT, ["a"], limits=limits)
    assert (
        legacy.snapshot().monthly
        == MileageLedger(AT, ["a"], seoul=SeoulMileage(history="U1"), limits=limits)
        .snapshot()
        .monthly
    )
    with pytest.raises(ValueError, match="배정액"):
        MileageLedger(AT, [], seoul=SeoulMileage(history="U2"), limits=limits)


def test_calibration_seoul_only_rounds_opening_to_100():
    from ai_backend.rebalancing.evaluation.calibrate import budget_evidence

    data = {
        "limit": 4781326,
        "opening_remaining": 1753226,
        "closing_remaining": 100,
        "offer_unavailable_at": None,
        "exhausted_at": None,
    }
    assert (
        budget_evidence(AT.date(), data, seoul_u2=True)["opening_mode"]
        == "elapsed_days_100"
    )
    with pytest.raises(ValueError):
        budget_evidence(AT.date(), data)
