"""독립형 시민 반응 민감도와 마일리지 효율의 합성 검산."""

import csv
from io import StringIO
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing.engine import EventKind, Outcome
from ai_backend.rebalancing.engine.citizens import M0, M1
from ai_backend.rebalancing.evaluation.citizen_analysis import (
    COUNTS,
    citizen_csv,
    citizen_evidence,
    summarize,
)
from ai_backend.rebalancing.resource_scenario import (
    ResourceScenario,
    comparison_scenarios,
)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_sensitivity_changes_one_assumption_at_a_time(region):
    target = ResourceScenario(region, behavior="nearest")
    cases = comparison_scenarios(target, "sensitivity")
    assert len({c.label for c in cases}) == 5
    base, half, zero, other, both = [c.response(19) for c in cases]
    assert all(c.response(19).maximize_utility for c in cases)
    assert all(c.response(19).seed == 19 for c in cases)
    for direction in (EventKind.RENTAL, EventKind.RETURN):
        assert (
            half.probability(100, 50, direction)
            == base.probability(100, 50, direction) / 2
        )
        assert zero.probability(100, 50, direction) == 0
    assert base.rental_sensitivity == other.rental_sensitivity == M0
    assert {base.return_sensitivity, other.return_sensitivity} == {M0, M1}
    assert both.rental_sensitivity == both.return_sensitivity == M1
    if region == "seoul":
        cases = comparison_scenarios(ResourceScenario(region, 80), "sensitivity")
        assert [c.staffing_percent for c in cases] == [100, 80, 80, 80, 80, 80]


def _row(policy, failures, points, completed=1):
    rental = dict.fromkeys(COUNTS, 0)
    rental.update(
        opportunities=10,
        aware=4,
        candidates=5,
        offers=3,
        accepted=2,
        completed=completed,
        original_paid=points,
        walk_m=100,
        walk_seconds=75,
    )
    return {
        "condition": "baseline",
        "day": "2025-01-13",
        "seed": 3,
        "policy": policy,
        "citizen_activity": {"rental": rental, "return": dict.fromkeys(COUNTS, 0)},
        "rental_attempts": 10,
        "return_attempts": 5,
        "rental_failures": failures,
        "return_failures": 0,
        "approved_points": points,
        "terminal": True,
        "unsettled_points": 0,
        "unsettled_trips": 0,
    }


def test_settlement_approval_does_not_create_an_offer_or_count_retry_as_change():
    report = {
        "citizens": _row("C", 1, 100)["citizen_activity"],
        "mileage": {"episode_approved_points": 400},
    }
    settlement = SimpleNamespace(
        payments=[
            SimpleNamespace(kind=EventKind.RETURN, route="diverted", approved=200),
            SimpleNamespace(kind=EventKind.RENTAL, route="retry", approved=100),
        ],
        events=[
            SimpleNamespace(
                kind=EventKind.RETURN, diverted=True, outcome=Outcome.APPLIED
            ),
            SimpleNamespace(
                kind=EventKind.RENTAL, diverted=False, outcome=Outcome.APPLIED
            ),
        ],
    )
    daily = citizen_evidence(report, settlement)
    assert daily["return"]["completed"] == 1
    assert daily["return"]["offers"] == 0
    assert daily["return"]["diverted_paid"] == 200
    assert daily["rental"]["completed"] == 1
    assert daily["rental"]["retry_paid"] == 100
    assert report["citizens"]["rental"]["retry_paid"] == 0
    with pytest.raises(ValueError, match="마감 포함 원장"):
        citizen_evidence(report, None)


def test_efficiency_uses_aggregate_counts_and_same_truck_baseline():
    rows = [
        _row("C", 4, 100),
        _row("E0-A", 2, 300, 2),
        _row("T", 3, 400),
        _row("T+E0-A", 2, 200),
    ]
    summary = summarize({"region": "seoul", "rows": rows})
    all_rows = {r["policy"]: r for r in summary if r["direction"] == "all"}
    e = all_rows["E0-A"]
    assert e["acceptance_rate"] == 2 / 3
    assert e["points_per_change"] == 150
    assert e["points_per_avoided"] == 100
    assert e["original_share"] == 1 and e["extra_seconds"] == 75
    assert all_rows["T+E0-A"]["base"] == "T"
    assert all_rows["T+E0-A"]["points_per_avoided"] == -200
    assert len(list(csv.DictReader(StringIO(citizen_csv(summary))))) == 12
    rows[1]["seed"] += 1
    with pytest.raises(ValueError, match="공통 표본"):
        summarize({"region": "seoul", "rows": rows})


def test_no_false_efficiency_for_no_improvement_or_open_ledger():
    for pending in (0, 1):
        candidate = _row("E0-A", 0 if pending else 2, 100, 1 if pending else 0)
        candidate["unsettled_trips"] = pending
        rows = summarize({"region": "daejeon", "rows": [_row("C", 1, 200), candidate]})
        assert rows[3]["points_per_change"] is None
        assert rows[3]["points_per_avoided"] is None
        assert rows[5]["acceptance_rate"] is None
        assert rows[5]["original_share"] is None
