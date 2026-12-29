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


def test_rental_waits_for_return_and_retains_its_own_terms():
    sim = engine()
    first = sim.step(ACTIONS)
    assert not first.payments and not sim.mileage_state.paid
    assert sim.mileage_state.pending["ride"].rental.at == RIDE.start
    assert not sim.step().payments
    last = sim.step({"B": RETURN})
    assert [p.approved for p in last.payments] == [100, 100]
    assert [p.transaction_at for p in last.payments] == [RIDE.start, RIDE.end]
    assert all(p.at == RIDE.end for p in last.payments)
    assert sim.mileage_state.daily == sim.mileage_state.monthly == {"r": 200}
    assert not sim.mileage_state.pending
    expired = engine()
    expired.step(ACTIONS)
    expired.step()
    (paid,) = expired.step().payments
    assert paid.kind is EventKind.RENTAL and paid.approved == 100


def test_actual_rental_after_walk_and_failed_rental_do_not_earn_original_offer():
    sim = engine(
        trips=(replace(RIDE, start=AT + 9 * M),),
        return_options={"A": [ReturnOption.from_meters("C", 100)]},
        response=CitizenResponse(intercept=100, awareness=1),
    )
    assert sim.step({"C": RENT}).choices[0].accepted
    assert sim.step(ACTIONS).events[0].station_no == "C"
    assert not sim.step().payments
    fail = engine(a=0)
    assert not fail.step(ACTIONS).payments and not fail.mileage_state.pending


def test_free_retry_paid_on_return_and_reported_under_rental():
    class Policy:
        def decide(self, observation):
            return {"A": RENT, "C": RENT}

    sim = engine(
        a=0, return_options={"A": [ReturnOption.from_meters("C", 100)]}, policy=Policy()
    )
    report = run_day(sim, mock=False)
    assert report["citizens"]["rental"]["retry_paid"] == 100
    assert report["citizens"]["rental"]["original_paid"] == 0
    assert report["mileage"]["potential_points"] == 100


def ledger(*, at=AT, limit=1000, monthly=0, daily=0, pending=False):
    return MileageLedger(
        at,
        ["ride"],
        rider_ids={"ride": "r"},
        limits=MileageLimits(city_monthly=limit, allocation_pending=pending),
        opening=MileageState(at, {"r": monthly}, {"r": daily}),
    )


def finish(book, rental, returned, seconds=300, **kwargs):
    at = book.at
    assert not book.settle(event(at=at), rental)
    assert not book.snapshot().paid
    return book.settle(
        event(kind=EventKind.RETURN, at=at + timedelta(seconds=seconds)),
        returned,
        **kwargs,
    )


@pytest.mark.parametrize(
    "start,end,limit,monthly,daily,expected",
    [
        (0, 100, 500, 0, 0, (0, 100)),
        (0, 200, 500, 0, 0, (0, 200)),
        (100, 100, 500, 0, 0, (100, 100)),
        (100, 200, 500, 0, 0, (100, 200)),
        (200, 100, 500, 0, 0, (200, 100)),
        (200, 200, 500, 0, 0, (200, 100)),
        (200, 0, 500, 450, 450, (150, 0)),
        (200, 0, 500, 5950, 0, (50, 0)),
        (200, 0, 500, 6000, 0, (0, 0)),
        (200, 0, 150, 0, 0, (0, 0)),
        (100, 0, 150, 0, 0, (100, 0)),
        (200, 0, 150, 5950, 0, (0, 0)),
        (200, 200, 300, 0, 0, (200, 0)),
        (180, 180, 500, 0, 0, (180, 120)),
        (100, 0, 100, 550, 550, (50, 0)),
        (100, 0, 50, 550, 550, (0, 0)),
        (100, 100, 500, 5900, 0, (100, 0)),
        (100, 100, 150, 0, 0, (100, 0)),
        (200, 100, 150, 0, 0, (0, 100)),
        (200, 200, 0, 0, 0, (0, 0)),
    ],
)
def test_p19_rental_first_budget_before_personal(
    start, end, limit, monthly, daily, expected
):
    book = ledger(limit=limit, monthly=monthly, daily=daily)
    payments = finish(book, start, end)
    actual = {p.kind: p.approved for p in payments}
    assert (
        tuple(actual.get(k, 0) for k in (EventKind.RENTAL, EventKind.RETURN))
        == expected
    )
    state = book.snapshot()
    assert (
        state.city_potential
        == sum(p.potential for p in payments)
        == min(300, start + end)
    )
    assert state.city_spent == sum(expected)
    assert state.daily["r"] == daily + sum(expected)
    assert state.monthly["r"] == monthly + sum(expected)
    assert book.budget.remaining == limit - sum(expected)


@pytest.mark.parametrize(
    "amount,expected", [(None, 0), (9.9, 0), (10.9, 10), (301, 300)]
)
def test_direction_safety_and_minimum(amount, expected):
    book = ledger()
    assert sum(p.approved for p in finish(book, amount, 0)) == expected


@pytest.mark.parametrize(
    "status,seconds",
    [("normal", 299), ("admin", 300), ("withdrawn", 300), ("late", 300)],
)
def test_excluded_rides_pay_neither_direction(status, seconds):
    book = ledger()
    payments = finish(book, 200, 100, seconds, status=status)
    assert len(payments) == 2 and not any(p.approved or p.potential for p in payments)
    assert not book.snapshot().paid


def test_only_actual_riding_time_includes_return_detour():
    trip = replace(RIDE, start=AT, end=AT + timedelta(seconds=299))

    def run(options, actions):
        return engine(
            trips=(trip,),
            return_options=options,
            response=CitizenResponse(intercept=100, awareness=1),
        ).step(actions)

    walk = run({"A": [ReturnOption.from_meters("C", 80)]}, {"C": RENT})
    assert walk.payments[0].reason == "short_trip"
    bike = run({"B": [ReturnOption.from_meters("C", 125)]}, {"C": RETURN})
    assert bike.approved_points == 100 and bike.payments[0].at == trip.end + timedelta(
        seconds=30
    )


@pytest.mark.parametrize("amount,enabled", [(109, False), (110, True)])
def test_exhaustion_is_separate_from_direction_refusal(amount, enabled):
    book = ledger(limit=amount)
    finish(book, 100, 0)
    assert book.budget.can_offer is enabled


def test_zero_and_approved_claims_cannot_be_replayed_after_restore():
    for budget in (50, 500):
        book = ledger(limit=budget)
        finish(book, 200, 200)
        data = json.loads(json.dumps(book.snapshot().to_dict()))
        state = MileageState.from_dict(data)
        restored = MileageLedger(
            state.at,
            ["ride"],
            rider_ids={"ride": "r"},
            limits=book.limits,
            opening=state,
        )
        assert restored.snapshot() == book.snapshot()
        assert not restored.settle(event(kind=EventKind.RETURN, at=state.at), 200)
        assert restored.snapshot() == state
        if state.paid:
            data["paid"] *= 2
            with pytest.raises(ValueError, match="중복"):
                MileageState.from_dict(data)


def test_return_next_month_keeps_old_departure_and_uses_new_personal_limits():
    late = AT.replace(month=1, day=31, hour=23, minute=55)
    book = ledger(at=late, monthly=6000, daily=600)
    book.settle(event(at=late), 200)
    book.advance(late + 5 * M)
    state = MileageState.from_dict(json.loads(json.dumps(book.snapshot().to_dict())))
    assert not state.daily and not state.monthly
    restored = MileageLedger(
        state.at, ["ride"], rider_ids={"ride": "r"}, limits=book.limits, opening=state
    )
    payments = restored.settle(event(kind=EventKind.RETURN, at=state.at), 200)
    assert [p.approved for p in payments] == [200, 100]
    assert restored.snapshot().monthly == {"r": 300}


def test_processing_after_midnight_uses_return_day_and_processing_month():
    at = AT.replace(month=1, day=31, hour=23, minute=54)
    book = ledger(at=at, monthly=5900, daily=550)
    payments = finish(book, 200, 100, processed_at=at + 7 * M)
    state = book.snapshot()
    assert [p.approved for p in payments] == [50, 0]
    assert not state.monthly and not state.daily
    assert state.history["2025-01-31"]["r"] == 600
    assert state.history["2025-01"]["r"] == 5950
    assert state.city_spent == 50 and state.city_potential == 300


def test_wait_for_allocation_and_history_and_correct_theft_once():
    book = ledger(pending=True)
    assert not finish(book, 200, 100, operating=None)
    assert book.snapshot().city_potential == 0
    book.allocate(book.at, 300)
    assert not book.resolve("ride", book.at)
    payments = book.resolve("ride", book.at, operating=(True, False))
    assert [p.approved for p in payments] == [200, 0]
    assert book.snapshot().city_potential == 200
    assert not book.resolve("ride", book.at)
    book = ledger()
    assert not finish(book, 200, 100, status="theft")
    assert not book.snapshot().city_potential
    assert len(book.resolve("ride", book.at, correct_theft=True)) == 2
    assert not book.resolve("ride", book.at, correct_theft=True)
    assert book.snapshot().city_potential == book.snapshot().city_spent == 300


def test_budget_hides_display_only_and_does_not_reserve():
    low, high = ledger(limit=50), ledger(limit=500)
    for book, shown in ((low, 0), (high, 100)):
        assert book.quote("ride", EventKind.RETURN, "B", AT, 100) == shown
        assert book.snapshot().city_spent == 0
        (p,) = finish(book, 0, 100)
        assert p.requested == p.potential == 100 and p.approved == shown


@pytest.mark.parametrize("limit", [0, 100, 200])
def test_budget_exhaustion_does_not_erase_potential(limit):
    class Always:
        def decide(self, observation):
            return ACTIONS

    sim = SimulationEngine(
        city(),
        [RIDE],
        policy=Always(),
        mileage_limits=experiment_limits(limit),
        mileage_opening=MileageState(AT, {}),
    )
    report = run_day(sim, mock=False)["mileage"]
    assert report["episode_potential_points"] == 200
    assert report["episode_approved_points"] == limit
    assert report["budget"]["exhausted_at"] == (RIDE.end if limit else AT).isoformat()


def test_month_budget_report_opening_daily_reset_and_month_reset():
    class Always:
        def decide(self, observation):
            return ACTIONS

    sim = SimulationEngine(
        city(),
        [RIDE],
        policy=Always(),
        rider_ids={"ride": "r"},
        mileage_opening=MileageState(AT, {"r": 100}, city_spent=100),
        mileage_limits=experiment_limits(205),
    )
    report = run_day(sim, mock=False)["mileage"]
    assert report["approved_points"] == 100 and report["potential_points"] == 200
    assert report["budget"]["opening_remaining"] == 105
    assert report["budget"]["closing_remaining"] == 5
    assert report["budget"]["offer_unavailable_at"] == RIDE.end.isoformat()
    assert report["budget"]["exhausted_at"] is None
    assert sim.budget.remaining == 5
    assert sim.mileage_state.monthly == {"r": 200} and not sim.mileage_state.daily
    book = ledger(limit=500)
    finish(book, 100, 100)
    book.advance(AT.replace(month=3, day=1))
    assert book.budget.remaining == 500 and not book.snapshot().city_potential


def test_synthetic_accounts_and_city_opening_are_deterministic():
    ids = [str(i) for i in range(100)]
    a = MileageLedger(AT, ids, limits=experiment_limits(2800), seed=7)
    b = MileageLedger(AT, reversed(ids), limits=experiment_limits(2800), seed=7)
    assert a.snapshot() == b.snapshot() and a.assumptions == b.assumptions
    assert a.budget.remaining == 1700
    assert len(a.assumptions["opening_monthly_histogram"]) > 1
    with pytest.raises(ValueError, match="시드"):
        MileageLedger(AT, ids, seed=8, limits=a.limits, opening=a.snapshot())
    with pytest.raises(ValueError, match="지역"):
        MileageLedger(
            AT, ids, region="daejeon", seed=7, limits=a.limits, opening=a.snapshot()
        )
    assert not any(MileageLedger(AT.replace(day=1), ids).snapshot().monthly.values())


def test_later_departure_can_spend_shared_budget_before_earlier_trip_returns():
    fast = Trip("fast", AT + 6 * M, AT + 11 * M, "C", "B")
    sim = engine(trips=(RIDE, fast), limits=experiment_limits(100))
    assert not sim.step({"A": RENT, "C": RENT}).payments
    (first,) = sim.step().payments
    (second,) = sim.step().payments
    assert (first.trip_id, first.approved) == ("fast", 100)
    assert (second.trip_id, second.approved, second.reason) == (
        "ride",
        0,
        "city_monthly",
    )
    assert sim.mileage_state.city_potential == 200
    assert sim.budget.remaining == 0


def test_engine_carry_in_uses_restored_terms_only():
    carry = replace(RIDE, start=AT - 6 * M, end=AT + M)
    book = ledger(at=carry.start)
    book.settle(event(at=carry.start), 200)
    book.advance(AT)
    for state, expected in ((book.snapshot(), [200, 100]), (None, [100])):
        sim = SimulationEngine(
            city(),
            [],
            carry_in=[carry],
            rider_ids={"ride": "r"},
            mileage_opening=state,
            mileage_limits=book.limits,
        )
        payments = sim.step(ACTIONS).payments
        assert [p.approved for p in payments] == expected
        assert sim.mileage_counts == {
            "normal_returns": 1,
            "missing_departure_terms": int(state is None),
            "unsettled_trips": 0,
        }


def test_held_claim_restores_previous_month_caps_or_rejects_missing_history():
    at = AT.replace(month=1, day=31, hour=23, minute=54)
    book = ledger(at=at, monthly=5950, daily=0)
    assert not finish(book, 100, 100, operating=None)
    book.advance(at + 7 * M)
    state = MileageState.from_dict(json.loads(json.dumps(book.snapshot().to_dict())))
    args = {"limits": book.limits, "rider_ids": {"ride": "r"}}
    restored = MileageLedger(state.at, ["ride"], opening=state, **args)
    payments = restored.resolve("ride", state.at, operating=(True, True))
    assert [p.approved for p in payments] == [50, 0]
    assert restored.snapshot().city_spent == 50
    with pytest.raises(ValueError, match="기존 개인 한도"):
        MileageLedger(state.at, ["ride"], opening=replace(state, history={}), **args)


def test_excluded_trip_remains_ineligible_after_allocation_and_restore():
    book = ledger(pending=True)
    assert not finish(book, 100, 200, status="late")
    state = MileageState.from_dict(json.loads(json.dumps(book.snapshot().to_dict())))
    restored = MileageLedger(
        state.at, ["ride"], rider_ids={"ride": "r"}, limits=book.limits, opening=state
    )
    restored.allocate(state.at, 500)
    assert [p.reason for p in restored.resolve("ride", state.at)] == ["late", "late"]
    assert restored.snapshot().city_potential == restored.snapshot().city_spent == 0


def test_invalid_limits_and_history_are_refused():
    with pytest.raises(ValueError):
        MileageLimits(daily=-1)
    with pytest.raises(ValueError):
        engine(monthly=100, daily=200)
    with pytest.raises(ValueError):
        MileageLedger(AT, ["ride"], rider_ids={})
    with pytest.raises(ValueError):
        MileageLedger(AT, ["ride"], opening=MileageState(AT - M, {}))


def test_restore_capped_terms_below_minimum_and_reject_invalid_amount():
    limits = MileageLimits(per_event=5)
    sim = engine(limits=limits)
    sim.step(ACTIONS)
    state = MileageState.from_dict(json.loads(json.dumps(sim.mileage_state.to_dict())))
    claim = state.pending["ride"]
    assert claim.rental.points == 5

    def resume(opening):
        return SimulationEngine(
            sim.snapshot,
            [],
            carry_in=[RIDE],
            rider_ids={"ride": "r"},
            mileage_opening=opening,
            mileage_limits=limits,
        )

    restored = resume(state)
    restored.step()
    assert [p.approved for p in restored.step(ACTIONS).payments] == [5, 5]
    for invalid in (4, 6):
        bad = replace(claim, rental=replace(claim.rental, points=invalid))
        with pytest.raises(ValueError, match="이월 중"):
            resume(replace(state, pending={"ride": bad}))


def test_midnight_pending_rental_needs_matching_simulated_return():
    start = AT - 10 * M
    ride = replace(RIDE, start=AT - 7 * M, end=AT - timedelta(seconds=5))
    before = SimulationEngine(
        city(start),
        [ride],
        rider_ids={"ride": "r"},
        response=CitizenResponse(intercept=100, awareness=1),
        return_options={"A": [ReturnOption.from_meters("C", 100)]},
    )
    before.step({"C": RENT})
    opening = MileageState.from_dict(before.mileage_state.to_dict())
    # 대여 자체가 자정 전에 끝나되 도착만 다음 날로 넘어가는 조건을 검증한다.
    assert opening.pending["ride"].returned is None
    for carry in ([], [replace(ride, end=AT + M)]):
        with pytest.raises(ValueError, match="이월 반납 예약"):
            SimulationEngine(
                city(),
                [],
                carry_in=carry,
                rider_ids={"ride": "r"},
                mileage_opening=opening,
            )
    restored = SimulationEngine(
        before.snapshot,
        [],
        carry_in=before.in_transit.values(),
        rider_ids={"ride": "r"},
        mileage_opening=opening,
    )
    restored.step()
    assert not restored.mileage_state.pending


@pytest.mark.parametrize("reason", ["held", "outgoing"])
@pytest.mark.parametrize("points", [0, 100])
def test_restore_after_day_without_scheduled_return(reason, points):
    # 내부 반납 실패와 외부 유출은 모두 도시 안에서 더 이상 반납을 예약하지 않는다.
    initial = city()
    ride = RIDE
    if reason == "held":
        initial = replace(
            initial,
            stations=tuple(
                replace(s, inventory=s.capacity) if s.station_no == "B" else s
                for s in initial.stations
            ),
        )
    else:
        ride = replace(ride, destination="outside")
    before = SimulationEngine(
        initial,
        [ride],
        external_stations={"outside"},
        rider_ids={"ride": "r"},
        mileage_opening=MileageState(AT, {"r": 0}),
    )
    for _ in range(144):
        assert not before.step({"A": RENT} if points else {}).payments
    assert not before.in_transit
    assert ("ride" in before.held) == (reason == "held")
    assert before.balance.outgoing == int(reason == "outgoing")
    state = MileageState.from_dict(
        json.loads(json.dumps(before.mileage_state.to_dict()))
    )
    after = SimulationEngine(before.snapshot, [], mileage_opening=state, rider_ids={})
    assert state.pending["ride"].status == reason
    assert state.pending["ride"].rental.points == points
    assert not after.step(ACTIONS).payments
    assert after.mileage_state.pending == state.pending
    assert not after.mileage_state.paid and after.mileage_state.city_spent == 0

    # 같은 원장의 대여를 정상 이동 중으로 기록했다면 예약 검사를 생략하면 안 된다.
    active = replace(state.pending["ride"], status="normal")
    with pytest.raises(ValueError, match="이월 반납 예약"):
        SimulationEngine(
            before.snapshot,
            [],
            mileage_opening=replace(state, pending={"ride": active}),
            rider_ids={},
        )


def test_midnight_retry_still_needs_booking_alongside_outgoing():
    # 최초 반납은 만차로 실패했지만, 재탐색 후 도착이 다음 날로 예약된 상태다.
    initial = city(AT - 10 * M)
    initial = replace(
        initial,
        stations=tuple(
            replace(s, inventory=s.capacity) if s.station_no == "B" else s
            for s in initial.stations
        ),
    )
    retry = replace(RIDE, start=AT - 8 * M, end=AT - timedelta(seconds=2))
    outside = replace(retry, trip_id="outside", origin="C", destination="external")
    before = SimulationEngine(
        initial,
        [retry, outside],
        external_stations={"external"},
        return_options={"B": [ReturnOption.from_meters("C", 100)]},
    )
    before.step({"A": RENT})
    state = MileageState.from_dict(
        json.loads(json.dumps(before.mileage_state.to_dict()))
    )
    assert state.pending["ride"].status == "normal"
    assert state.pending["outside"].status == "outgoing"
    with pytest.raises(ValueError, match="이월 반납 예약"):
        SimulationEngine(before.snapshot, [], mileage_opening=state)
    carry = before.in_transit["ride"]
    with pytest.raises(ValueError, match="외부 유출"):
        SimulationEngine(
            before.snapshot,
            [],
            mileage_opening=state,
            carry_in=[carry, replace(carry, trip_id="outside", origin="C")],
        )
    after = SimulationEngine(
        before.snapshot, [], carry_in=[carry], mileage_opening=state
    )
    payments = after.step().payments
    assert [(p.trip_id, p.approved) for p in payments] == [("ride", 100)]
    assert set(after.mileage_state.pending) == {"outside"}
