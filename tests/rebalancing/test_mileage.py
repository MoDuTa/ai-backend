"""지급 시각·이용별 중복·개인 한도와 서울 공동 예산의 경계 사례."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    EventResult,
    MileageLedger,
    MileageLimits,
    MileageState,
    Outcome,
    ReturnOption,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.mileage import experiment_limits
from ai_backend.rebalancing.evaluation.day import run_day

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
RENT = StationAction(Mileage.RENTAL_100)
RETURN = StationAction(Mileage.RETURN_100)
RIDE = Trip("ride", AT + 5 * M, AT + 25 * M, "A", "B")
ACTIONS = {"A": RENT, "B": RETURN}


def city(at=AT, a=1):
    return NetworkSnapshot(
        at,
        tuple(
            StationState(station, None, 5, count, True)
            for station, count in (("A", a), ("B", 0), ("C", 1))
        ),
    )


def engine(*, trips=(RIDE,), monthly=0, daily=0, limits=None, a=1, **kwargs):
    return SimulationEngine(
        city(a=a),
        trips,
        rider_ids={t.trip_id: "r" for t in trips},
        mileage_opening=MileageState(AT, {"r": monthly}, {"r": daily}),
        mileage_limits=limits,
        **kwargs,
    )


def event(trip_id="ride", kind=EventKind.RENTAL, at=AT):
    return EventResult(at, kind, trip_id, "A", 1, 0, Outcome.APPLIED)


def test_both_directions_pay_in_their_own_intervals_without_a_detour():
    sim = engine()
    sim.plan(ACTIONS)
    assert not sim.mileage_state.paid
    first, idle, last = sim.step(), sim.step(), sim.step(ACTIONS)
    assert [step.approved_points for step in (first, idle, last)] == [100, 0, 100]
    assert first.payments[0].at == RIDE.start and last.payments[0].at == RIDE.end
    assert len(sim.mileage_state.paid) == 2
    assert sim.mileage_state.monthly == sim.mileage_state.daily == {"r": 200}


def test_walk_across_boundary_rechecks_actual_station_and_policy():
    trip = replace(RIDE, start=AT + 9 * M)
    sim = engine(
        trips=(trip,),
        return_options={"A": [ReturnOption.from_meters("C", 100)]},
        response=CitizenResponse(intercept=100, awareness=1),
    )
    first = sim.step({"C": RENT})
    assert first.choices[0].accepted and not first.payments
    second = sim.step({"A": RENT})
    assert second.events[0].station_no == "C" and not second.payments
    assert not sim.step({"B": RENT}).payments


def test_failed_rental_only_pays_the_successful_retry():
    sim = engine(a=0, return_options={"A": [ReturnOption.from_meters("C", 100)]})
    result = sim.step({"A": RENT, "C": RENT})
    assert result.events[0].outcome is Outcome.EMPTY and result.events[1].retry
    assert result.approved_points == 100
    assert [p.station_no for p in result.payments] == ["C"]
    assert not engine(a=0).step(ACTIONS).payments


@pytest.mark.parametrize("partial,expected", [(False, 0), (True, 50)])
@pytest.mark.parametrize(
    "monthly,daily,reason", [(550, 550, "daily"), (5950, 0, "monthly")]
)
def test_full_or_partial_and_personal_limits(partial, expected, monthly, daily, reason):
    sim = engine(monthly=monthly, daily=daily, limits=MileageLimits(partial=partial))
    (payment,) = sim.step(ACTIONS).payments
    assert (payment.requested, payment.approved, payment.reason) == (
        100,
        expected,
        reason,
    )
    assert sim.mileage_state.monthly["r"] == monthly + expected
    assert sim.mileage_state.daily["r"] == daily + expected


def test_quote_uses_available_points_without_reserving_them():
    options = {"A": [ReturnOption.from_meters("C", 100)]}

    def decide(limits):
        sim = engine(
            monthly=5950,
            limits=limits,
            return_options=options,
            response=CitizenResponse(intercept=100, awareness=1),
        )
        return sim.step({"C": RENT})

    assert not decide(MileageLimits(show_available=True)).choices
    raw = decide(MileageLimits())
    assert raw.choices[0].offered_points == 100 and raw.approved_points == 0
    partial = decide(MileageLimits(partial=True, show_available=True))
    assert partial.choices[0].offered_points == partial.approved_points == 50


def test_duplicate_attempts_and_per_event_and_trip_caps():
    ledger = MileageLedger(
        AT, ["ride"], limits=MileageLimits(partial=True), opening=MileageState(AT, {})
    )
    assert ledger.settle(event(), 200).approved == 200
    duplicate = ledger.settle(event(), 200)
    assert duplicate.reason == "duplicate" and duplicate.approved == 0
    ret = ledger.settle(event(kind=EventKind.RETURN), 200)
    assert (ret.approved, ret.reason) == (100, "trip")
    assert sum(ledger.snapshot().daily.values()) == 300
    assert ledger.settle(event(kind=EventKind.TRUCK), 100) is None
    other = MileageLedger(AT, ["ride"], opening=MileageState(AT, {}))
    assert other.settle(event(), 301).reason == "event"
    assert not other.snapshot().paid


def test_same_interval_stops_offers_and_preserves_first_observation():
    later = replace(RIDE, trip_id="later", origin="B", start=RIDE.start + M)
    sim = engine(
        trips=(RIDE, later),
        limits=experiment_limits(150),
        response=CitizenResponse(intercept=100, awareness=1),
        return_options={"B": [ReturnOption.from_meters("C", 100)]},
    )
    opening = sim.observe()
    assert opening.budget.remaining == 150
    result = sim.step({"A": RENT, "C": RENT})
    assert not any(c for c in result.choices if not c.retry)
    assert opening.budget.remaining == 150 and result.approved_points == 100
    assert sim.observe().budget.remaining == result.closing_budget.remaining == 50
    assert not sim.observe().budget.can_offer


def test_daily_budget_report_and_kst_reset_with_restored_spending():
    class Always:
        def decide(self, observation):
            return ACTIONS

    sim = engine(monthly=100, daily=100, limits=experiment_limits(250), policy=Always())
    summary = run_day(sim, mock=False)["mileage"]
    assert summary["approved_points"] == 100
    assert summary["budget"] == {
        "limit": 250,
        "opening_remaining": 150,
        "closing_remaining": 50,
        "utilization": 0.8,
        "offer_unavailable_at": RIDE.start.isoformat(),
    }
    assert sim.budget.remaining == 250
    zero = run_day(engine(limits=experiment_limits(0), policy=Always()), mock=False)[
        "mileage"
    ]
    assert zero["budget"]["utilization"] is None
    assert zero["budget"]["offer_unavailable_at"] == AT.isoformat()
    assert zero["approved_points"] == 0


def test_city_budget_is_shared_and_does_not_pay_a_fraction_by_default():
    trips = (replace(RIDE, trip_id="z", origin="C"), replace(RIDE, trip_id="a"))
    sim = SimulationEngine(
        city(),
        trips,
        rider_ids={"a": "one", "z": "two"},
        mileage_opening=MileageState(AT, {}),
        mileage_limits=MileageLimits(city_daily=150),
    )
    result = sim.step({"A": RENT, "C": RENT})
    assert [(p.trip_id, p.approved, p.reason) for p in result.payments] == [
        ("a", 100, "approved"),
        ("z", 0, "city_daily"),
    ]
    assert sim.mileage_state.daily == {"one": 100}


def test_restore_same_day_and_midnight_keeps_trip_keys_and_rolls_only_due_limits():
    late = AT.replace(hour=23, minute=50)
    ledger = MileageLedger(
        late, ["ride"], rider_ids={"ride": "r"}, opening=MileageState(late, {"r": 5800})
    )
    assert ledger.settle(event(at=late), 100).approved == 100
    saved = ledger.snapshot()
    resumed = MileageLedger(late, ["ride"], rider_ids={"ride": "r"}, opening=saved)
    assert resumed.settle(event(at=late), 100).reason == "duplicate"
    resumed.advance(late + 10 * M)
    day2 = resumed.snapshot()
    assert day2.monthly == {"r": 5900} and not day2.daily
    assert saved.daily == {"r": 100}
    new = MileageLedger(day2.at, ["ride"], rider_ids={"ride": "r"}, opening=day2)
    assert new.settle(event(kind=EventKind.RETURN, at=day2.at), 100).approved == 100
    assert new.snapshot().monthly == {"r": 6000}
    new.advance(AT.replace(month=3, day=1))
    assert not new.snapshot().monthly and not new.snapshot().daily
    assert new.settle(event(at=new.at), 100).reason == "duplicate"


def test_month_change_cannot_clear_trip_cap_on_carry_in():
    at = AT.replace(month=3, day=1)
    carry = replace(RIDE, start=at - M, end=at + M)
    opening = MileageState(at, {}, paid={("ride", EventKind.RENTAL): ("r", 250)})
    sim = SimulationEngine(
        city(at), [], carry_in=[carry], mileage_opening=opening, rider_ids={"ride": "r"}
    )
    (payment,) = sim.step(ACTIONS).payments
    assert payment.reason == "trip" and not payment.approved


def test_synthetic_accounts_and_month_to_date_are_reproducible_without_real_ids():
    ids = [str(i) for i in range(100)]
    a = MileageLedger(AT, ids, seed=7)
    b = MileageLedger(AT, reversed(ids), seed=7)
    assert a.snapshot() == b.snapshot() and a.assumptions == b.assumptions
    assert a.snapshot() != MileageLedger(AT, ids, seed=8).snapshot()
    assert a.assumptions["history"] == "synthetic_uniform_100"
    assert a.assumptions["synthetic_max"] == 6000
    assert len(a.assumptions["opening_monthly_histogram"]) > 1
    assert not any(MileageLedger(AT.replace(day=1), ids).snapshot().monthly.values())


def test_daily_report_counts_payments_separately_from_accepted_offers():
    class Policy:
        def decide(self, observation):
            return ACTIONS

    sim = engine(monthly=5850, limits=MileageLimits(partial=True), policy=Policy())
    report = run_day(sim, mock=False)
    mileage = report["mileage"]
    assert mileage["approved_points"] == 150 and mileage["return"]["partial"] == 1
    assert mileage["rental"]["approved"] == 1 and mileage["limited_by"] == {
        "monthly": 1
    }
    assert mileage["assumptions"]["history"] == "restored"
    assert not report["citizens"]["rental"]["offers"]
    assert report["balance_error"] == 0 and sim.mileage_state.monthly["r"] == 6000


def test_invalid_limits_and_mismatched_history_are_refused():
    with pytest.raises(ValueError):
        MileageLimits(daily=-1)
    with pytest.raises(ValueError):
        engine(monthly=100, daily=200)
    with pytest.raises(ValueError):
        MileageLedger(AT, ["ride"], rider_ids={})
    with pytest.raises(ValueError):
        MileageLedger(AT, ["ride"], opening=MileageState(AT - M, {}))


def test_local_json_roundtrip_keeps_identity_limits_and_duplicate_protection():
    ledger = MileageLedger(AT, ["ride"], seed=7, opening=MileageState(AT, {}))
    ledger.settle(event(), 100)
    data = json.loads(json.dumps(ledger.snapshot().to_dict()))
    opening = MileageState.from_dict(data)
    restored = MileageLedger(AT, ["ride"], seed=7, opening=opening)
    assert restored.snapshot() == ledger.snapshot()
    assert restored.settle(event(), 100).reason == "duplicate"
    with pytest.raises(ValueError, match="시드"):
        MileageLedger(AT, ["another"], seed=42, opening=opening)
    data["paid"] *= 2
    with pytest.raises(ValueError, match="중복"):
        MileageState.from_dict(data)


def test_shared_budget_can_be_exhausted_during_accepted_walk():
    other = replace(RIDE, trip_id="other", start=RIDE.start + M, origin="B")
    initial = NetworkSnapshot(
        AT, tuple(StationState(k, None, 5, 1, True) for k in "ABC")
    )
    sim = SimulationEngine(
        initial,
        [RIDE, other],
        mileage_limits=MileageLimits(city_daily=100, show_available=True),
        mileage_opening=MileageState(AT, {}),
        return_options={"A": [ReturnOption.from_meters("C", 100)]},
        response=CitizenResponse(intercept=100, awareness=1),
    )
    result = sim.step({"B": RENT, "C": RENT})
    assert result.choices[0].accepted
    assert [(p.trip_id, p.approved, p.reason) for p in result.payments] == [
        ("other", 100, "approved"),
        ("ride", 0, "city_daily"),
    ]
