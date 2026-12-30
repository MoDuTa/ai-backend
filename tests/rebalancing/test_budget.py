"""A04의 예산 근거, 배정 경계, 전국표와 지역별 게시 검증."""

from datetime import datetime, timedelta, timezone
from fractions import Fraction

import pytest

from ai_backend.rebalancing.engine import budget
from ai_backend.rebalancing.engine.budget import (
    allocate_month,
    load_plan,
    resume_plan,
    save_plan,
)

JAN = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=9)))
STATIONS = {"seoul": 2700, "daejeon": 300}


def plan(month="2025-01", counts=STATIONS, **kwargs):
    return allocate_month(
        month, counts, source="simulated EV-PRD-01 001", as_of=JAN, **kwargs
    )


def test_first_new_and_existing_regions():
    first = plan()
    assert first.national_limit == 7_000_000
    assert first.basis == "stations"
    assert first.amount("unknown") is None
    assert first.amount("seoul") == 6_300_000
    assert first.amount("daejeon") == 700_000
    # 대전이 이전 달 수동 배정만 받았다면 일부 기간 기록을 사용하지 않는다.
    joined = plan(
        "2025-02",
        paid_ytd=7_000_000,
        previous_allocations=["seoul"],
        previous_potential={"seoul": 5_400_000, "daejeon": 17},
    )
    assert joined.amount("daejeon") == 700_000
    assert joined.allocations[0].estimated
    assert joined.allocations[0].weight_numerator == 600_000
    following = plan(
        "2025-03",
        paid_ytd=14_000_000,
        previous_allocations=STATIONS,
        previous_potential={"seoul": 80, "daejeon": 20},
    )
    assert following.amount("seoul") == 5_670_000
    assert following.amount("daejeon") == 1_330_000
    assert not any(row.estimated for row in following.allocations)


def test_estimate_weighted_by_station_count_with_fractional_points():
    counts = {"a": 2, "b": 1, "c": 1}
    march = plan(
        "2025-03",
        counts,
        previous_allocations=counts,
        previous_potential={"a": 3, "b": 2},
    )
    c = march.allocations[2]
    assert c.estimated and c.previously_allocated
    assert Fraction(c.weight_numerator, c.weight_denominator) == Fraction(5, 3)
    assert c.amount == 2_100_000
    assert march.amount("a") == 3_822_000


def test_zero_is_not_missing_and_station_fallback():
    args = {"previous_allocations": STATIONS}
    zero = plan("2025-02", previous_potential={"seoul": 1, "daejeon": 0}, **args)
    missing = plan("2025-02", previous_potential={"seoul": 1}, **args)
    assert zero.amount("daejeon") == 76_363
    assert missing.amount("daejeon") == 763_636
    assert not zero.allocations[0].estimated and missing.allocations[0].estimated
    for potentials in ({}, {"seoul": 0}, {"seoul": 0, "daejeon": 0}):
        assert (
            plan("2025-02", previous_potential=potentials, **args).basis == "stations"
        )
    assert (
        plan(
            "2025-02",
            {"x": 0, "y": 9},
            previous_allocations=["x"],
            previous_potential={"x": 1},
        ).basis
        == "stations"
    )


def test_annual_rollover_manual_changes_and_truncation():
    closed = plan("2025-12", paid_ytd=84_000_000)
    assert closed.amount("seoul") == closed.amount("daejeon") == 0
    recovered = plan(
        "2025-12",
        paid_ytd=84_000_000,
        expired_ytd=101,
        adjustments={"seoul": -5, "daejeon": 5},
    )
    assert recovered.national_limit == 101
    assert recovered.amount("seoul") == 85 and recovered.amount("daejeon") == 15
    assert plan("2026-01").national_limit == 7_000_000
    assert plan("2025-02", paid_ytd=1).national_limit == 7_636_363
    with pytest.raises(ValueError, match="회계연도"):
        plan("2026-01", paid_ytd=1)
    with pytest.raises(ValueError, match="한도"):
        plan(adjustments={"daejeon": 1})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"counts": {}},
        {"counts": {"x": 0}},
        {"counts": {"x": True}},
        {"annual_budget": None},
        {"annual_budget": -1},
        {"previous_potential": {"x": -1}},
        {"previous_allocations": ["seoul", " daejeon"]},
        {"previous_potential": {"seoul": 80, "daejeon ": 20}},
        {"expired_ytd": 2},
        {"month": "2025/01"},
        {"adjustments": {"seoul": -9_000_000}},
        {"adjustments": {"unlisted": 1}},
    ],
)
def test_malformed_budget_is_not_zero(kwargs):
    with pytest.raises(ValueError):
        plan(**kwargs)


def test_future_input_and_dates():
    for as_of in (JAN + timedelta(seconds=1), JAN.replace(tzinfo=None)):
        with pytest.raises(ValueError):
            allocate_month("2025-01", STATIONS, as_of=as_of, source="simulated")


def test_frozen_plan_and_interrupted_publish(tmp_path, monkeypatch):
    january = plan()
    assert january.digest == plan(counts=dict(reversed(STATIONS.items()))).digest
    original = budget._publish_once
    paths = []

    def interrupt(path, data):
        if len(paths) == 2:
            raise OSError("second region")
        original(path, data)
        paths.append(path)

    with monkeypatch.context() as patch:
        patch.setattr(budget, "_publish_once", interrupt)
        with pytest.raises(OSError, match="second region"):
            save_plan(tmp_path, january)
    assert len(paths) == 2
    with pytest.raises(FileNotFoundError):
        load_plan(tmp_path, january.month)
    old = paths[1].stat().st_mtime_ns
    assert (
        resume_plan(tmp_path, january.month, expected_digest=january.digest) == january
    )
    assert paths[1].stat().st_mtime_ns == old
    assert load_plan(tmp_path, january.month, expected_digest=january.digest) == january
    with pytest.raises(ValueError, match="판본"):
        save_plan(tmp_path, plan(counts={"seoul": 100}))
    with pytest.raises(ValueError, match="체크섬"):
        load_plan(tmp_path, january.month, expected_digest=plan("2025-02").digest)
    paths[1].write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="지자체"):
        load_plan(tmp_path, january.month)
    paths[0].write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="체크섬"):
        resume_plan(tmp_path, january.month, expected_digest=january.digest)
