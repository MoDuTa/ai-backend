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


def test_seoul_retry_sweep_holds_mileage_and_staffing_constant():
    target = ResourceScenario("seoul", response_multiplier=0.5)
    cases = comparison_scenarios(target, "retry")
    assert len({case.label for case in cases}) == 4
    responses = [case.response(42) for case in cases]
    assert [r.retry_profile for r in responses] == [
        "distance_v1",
        "off",
        "half_v1",
        "nearby",
    ]
    assert [r.empty_retry_probability(250) for r in responses] == [0.74, 0, 0.37, 1]
    assert [r.empty_retry_probability(450) for r in responses] == [0.35, 0, 0.175, 0]
    assert len({r.probability(100, 120) for r in responses}) == 1
    assert all(
        r.response_multiplier == 1 and r.return_sensitivity == M1 for r in responses
    )
    assert len(comparison_scenarios(ResourceScenario("seoul", 80), "retry")) == 5
    with pytest.raises(ValueError):
        comparison_scenarios(ResourceScenario("daejeon"), "retry")
    with pytest.raises(ValueError):
        ResourceScenario("daejeon", behavior="retry_half")


def test_retry_summary_distinguishes_departures_arrivals_and_common_outcomes():
    row = _row("C", 5, 100)
    row.update(requests=8, abandonments=2)
    row["citizen_activity"]["rental"]["free_moves"] = 3
    report = {
        "citizens": row["citizen_activity"],
        "first_rental": {"outcomes": {"empty": 4, "closed": 1}},
        "rental_retry": {"attempts": 2, "failures": 1, "unknown_attempts": 1},
        "mileage": {"episode_approved_points": 100},
    }
    report["citizens"]["rental"]["retry_walk_seconds"] = 225
    row["citizen_activity"] = citizen_evidence(
        report, None, retry_profile="distance_v1"
    )
    rows = summarize({"rows": [row], "region": "seoul"})
    rental = rows[1]
    assert rental["retry_start_rate"] == 0.75
    assert rental["retry_success_rate"] == 0.5
    assert rental["retry_walk_seconds"] == 225
    assert rental["retry_unknown"] == 1
    assert rental["common_abandonment_rate"] == 0.25
    assert rows[2]["retry_started"] is None
    assert "retry_success_rate" in citizen_csv(rows)
