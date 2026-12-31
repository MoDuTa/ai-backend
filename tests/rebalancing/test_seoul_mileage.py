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


@pytest.mark.parametrize(
    ("late", "duration", "paid"),
    [
        ("L0", 7201, 200),
        ("L1", 7200, 200),
        ("L1", 7201, 0),
        ("L2", 3600, 200),
        ("L2", 3601, 0),
        ("L2", 299, 0),
        ("L2", 300, 200),
    ],
)
def test_seoul_eligibility(late, duration, paid):
    from ai_backend.rebalancing.engine import EventKind, EventResult, Outcome

    ledger = MileageLedger(AT, ["ride"], seoul=SeoulMileage(late=late))
    ledger.settle(
        EventResult(AT, EventKind.RENTAL, "ride", "A", 1, 0, Outcome.APPLIED), 100
    )
    payments = ledger.settle(
        EventResult(
            AT + timedelta(seconds=duration),
            EventKind.RETURN,
            "ride",
            "B",
            0,
            1,
            Outcome.APPLIED,
        ),
        100,
    )
    assert (
        sum(p.approved for p in payments) == sum(p.potential for p in payments) == paid
    )


def test_exhaustion_boundaries():
    from types import SimpleNamespace

    from ai_backend.rebalancing.contracts import CityBudget
    from ai_backend.rebalancing.evaluation.seoul_payments import SeoulPayments

    audit = SeoulPayments(AT, CityBudget(300, 200))
    assert not any(audit.times.values())
    for i, amount in enumerate((100, 90, 3, 7), 1):
        at = AT + timedelta(minutes=i)
        audit.payment(SimpleNamespace(at=at, approved=amount))
        assert sum(v is not None for v in audit.times.values()) == i
    assert audit.times["below_10_at"] == (AT + timedelta(minutes=3)).isoformat()
    opening = SeoulPayments(AT, CityBudget(307, 7))
    opening.payment(SimpleNamespace(at=AT.replace(month=10), approved=7))
    assert (
        opening.times["below_10_at"] == AT.isoformat()
        and opening.times["zero_at"] is None
    )


def test_java_reference_uses_previous_station_counts_and_floors_estimates():
    from ai_backend.rebalancing.evaluation.seoul_payments import backend_seoul_share

    stations = {"seoul": 10, "new": 1}
    assert backend_seoul_share(1100, stations, {}) == 1000
    assert backend_seoul_share(1100, stations, {"seoul": (3, 0)}) == 1000
    # 신규 1곳의 추정 잠재액은 (10+10)/(3+3)의 내림값 3이다.
    assert (
        backend_seoul_share(1100, stations, {"seoul": (3, 10), "gone": (3, 10)})
        == 100 + 9900 // 13
    )


def test_pairs_exclude_unknown_and_no_saving():
    from ai_backend.rebalancing.evaluation.seoul_mileage import paired

    first = {"a": True, "b": True}
    other = {"b": False, "c": True}
    assert paired(first, other, 400) == {
        "common_rentals": 1,
        "avoided_first_failures": 1,
        "points_per_avoided": 400,
    }
    assert paired(other, first, 400)["points_per_avoided"] is None
    assert paired({}, first, 0)["points_per_avoided"] is None


def test_seoul_episode_costs_include_closing_and_unpaid_diversion():
    from types import SimpleNamespace as Item

    from ai_backend.rebalancing.engine.events import Outcome
    from ai_backend.rebalancing.evaluation.seoul_payments import SeoulPayments

    audit = SeoulPayments(AT, None)
    for route, paid, reason in [
        ("original", 100, "approved"),
        ("retry", 50, "daily"),
        ("diverted", 0, "monthly"),
    ]:
        audit.record(
            [
                Item(
                    diverted=route == "diverted",
                    retry=route == "retry",
                    outcome=Outcome.APPLIED,
                )
            ],
            [Item(route=route, requested=100, approved=paid, reason=reason, at=AT)],
        )
    result = audit.efficiency(150)
    assert result["paid_original"] == 100 and result["paid_retry"] == 50
    assert result["paid_diverted"] == 0 and result["diverted_completed"] == 1
    assert result["points_per_diversion"] == 150
    assert result["reduced_daily"] == 50 and result["reduced_monthly"] == 100
    with pytest.raises(ValueError, match="경로별"):
        audit.efficiency(151)


def test_seoul_scaled_limits_leave_published_values_intact():
    from ai_backend.rebalancing.engine.mileage import PlannedLimits
    from ai_backend.rebalancing.evaluation.seoul_mileage import scenario_limits

    plan = PlannedLimits(
        region="seoul",
        month="2025-09",
        schedule=(("2025-09", 201, "digest"), ("2025-10", 300, "next")),
        city_monthly=201,
    )
    half = scenario_limits(plan, "B50")
    assert half.city_monthly == 100 and half.for_month("2025-10").city_monthly == 150
    assert scenario_limits(plan, "B0").city_monthly == 0
    assert scenario_limits(plan, "B200").city_monthly == 402
    assert scenario_limits(plan, "unlimited").city_monthly is None
    assert plan.city_monthly == 201


def test_seoul_diagnostic_matrix_on_synthetic_network(tmp_path, monkeypatch):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.evaluation import seoul_mileage as audit

    monkeypatch.chdir(tmp_path)
    day = fixture_inputs(monkeypatch, tmp_path, "seoul").days[0]
    adapter = audit.get_region("seoul").inputs()
    data = adapter.load_day(tmp_path, day, tmp_path)
    plan = audit.FleetPlan.synthetic(data)
    limits = audit.planned_limits(
        "seoul",
        data.initial.at,
        [audit.load_plan(tmp_path / "config/rebalancing/budgets", "2025-01")],
    )
    rows = list(
        audit.measure(
            data,
            adapter.load_average(tmp_path, day),
            plan,
            limits,
            101,
            list(audit.CASES),
        )
    )
    assert [row["case"] for row in rows] == ["B", *audit.CASES]
    assert all(row["balance_error"] == 0 and row["common_rentals"] == 1 for row in rows)
    assert all(
        row["opening_spent"] == row["opening_personal"]
        for row in rows
        if row["history"] in ("U2", "U3")
    )
    assert (
        next(row for row in rows if row["case"] == "B0")["zero_at"]
        == data.initial.at.isoformat()
    )
    assert rows[-1]["monthly"] is None and rows[-1]["zero_at"] is None
    audit.write_rows(tmp_path / "effects.csv", rows)
    with pytest.raises(FileExistsError):
        audit.write_rows(tmp_path / "effects.csv", rows)
