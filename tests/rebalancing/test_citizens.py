"""요청별 선택·우회·무상 재탐색이 같은 자전거 한 대에만 반영되는지 확인한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.seoul import SeoulDay
from ai_backend.rebalancing.contracts import (
    CenterState,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    MileageState,
    Outcome,
    ReturnLimit,
    ReturnOption,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.citizens import M1
from ai_backend.rebalancing.evaluation.day import run_day

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
WALK = timedelta(seconds=75)
RENT = StationAction(Mileage.RENTAL_100)
RETURN = StationAction(Mileage.RETURN_100)
YES = CitizenResponse(intercept=100, awareness=1)
NO = CitizenResponse(intercept=-100, awareness=1)
RIDE = Trip("ride", AT, AT + 5 * M, "A", "B")
NEAR = {
    "A": [ReturnOption.from_meters("C", 100)],
    "B": [ReturnOption.from_meters("D", 100)],
}


def city(**stocks):
    values = {"A": 1, "B": 0, "C": 1, "D": 0, **stocks}
    return NetworkSnapshot(
        AT,
        tuple(StationState(key, None, 3, value, True) for key, value in values.items()),
    )


def engine(*, trips=(RIDE,), options=NEAR, response=YES, **stocks):
    return SimulationEngine(
        city(**stocks), trips, return_options=options, response=response
    )


@pytest.mark.parametrize(
    ("a", "expected"), [(-2.5, 0.0911), (-1.5, 0.2142), (-0.5, 0.4256)]
)
def test_probability_and_common_random_numbers(a, expected):
    response = CitizenResponse(seed=42, intercept=a)
    assert response.probability(100, 100) == pytest.approx(expected, abs=0.0001)
    assert response.probability(100, 300) > 0
    assert (
        response.probability(0, 1)
        == response.probability(-1, 0)
        == response.probability(100, 300.01)
        == 0
    )
    value = response.draw(AT, "ride", EventKind.RENTAL)
    assert 0 <= value < 1
    assert value == CitizenResponse(seed=42).draw(AT + M, "ride", EventKind.RENTAL)
    assert value != response.draw(AT, "ride", EventKind.RETURN)
    assert value != response.draw(AT + timedelta(days=1), "ride", EventKind.RENTAL)
    assert value != CitizenResponse(seed=43).draw(AT, "ride", EventKind.RENTAL)


@pytest.mark.parametrize(
    "kind,origin,neighbor,original,offer",
    [
        (EventKind.RENTAL, "A", "C", RENT, Mileage.RENTAL_200),
        (EventKind.RETURN, "B", "D", RETURN, Mileage.RETURN_200),
    ],
)
def test_directional_increase_is_visible_and_paid_once(
    kind, origin, neighbor, original, offer
):
    # 유인액은 제안액 200P에서 원래 100P를 뺀 값이다. 추첨은 이 수치와 별도로 고정한다.
    response = CitizenResponse(seed=42, intercept=3, awareness=1)
    result = engine(response=response).step(
        {origin: original, neighbor: StationAction(offer)}
    )
    (choice,) = result.choices
    assert (
        choice.accepted
        and choice.original_points == 100
        and choice.offered_points == 200
    )
    assert choice.probability == response.probability(100, 100)
    (payment,) = result.payments
    assert payment.kind == kind and payment.station_no == neighbor
    assert payment.requested == payment.approved == result.approved_points == 200
    assert result.reward.seoul.approved_points == 200


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("kind", [EventKind.RENTAL, EventKind.RETURN])
def test_response_multiplier_preserves_common_draws(region, kind):
    reference = CitizenResponse(region=region, seed=5)
    for multiplier in (0, 0.5, 1):
        response = replace(reference, response_multiplier=multiplier)
        assert response.awareness_rate == reference.awareness_rate
        for draw in ("aware", "accept"):
            assert response.draw(AT, "ride", kind, draw) == reference.draw(
                AT, "ride", kind, draw
            )
        assert response.probability(
            100, 100, kind
        ) == multiplier * reference.probability(100, 100, kind)
        signature = engine(response=response).input_signature()["citizen_response"]
        assert signature.get("response_multiplier", 1) == multiplier
        assert ("response_multiplier" in signature) == (multiplier != 1)


@pytest.mark.parametrize("invalid", [False, True, 0.2, -1, "0", float("nan"), None])
def test_invalid_response_multiplier(invalid):
    with pytest.raises(ValueError, match="반응 배율"):
        replace(YES, response_multiplier=invalid)


def test_zero_response_keeps_original_payment_and_free_retry():
    response = replace(YES, response_multiplier=0)
    result = engine(response=response).step(
        {"A": RENT, "C": StationAction(Mileage.RENTAL_200)}
    )
    (choice,) = result.choices
    assert not choice.accepted and choice.probability == 0
    assert result.approved_points == 100
    assert result.payments[0].station_no == "A"
    retry = engine(A=0, response=response).step({})
    assert retry.choices[0].retry and retry.choices[0].accepted
    assert retry.approved_points == 0


def test_limit_applies_to_mileage_candidates_and_free_retry():
    sim = SimulationEngine(
        city(D=3),
        [RIDE],
        response=YES,
        return_options=NEAR,
        return_limit=ReturnLimit.DOUBLE,
    )
    result = sim.step({"D": RETURN})
    assert result.choices[0].accepted and result.snapshot.by_station["D"].inventory == 4
    retry = SimulationEngine(
        city(B=6, D=3), [RIDE], return_options=NEAR, return_limit=ReturnLimit.DOUBLE
    )
    report = run_day(retry, mock=False)
    assert report["first_return"]["failures"] == 1
    assert report["return_capacity"]["retry_above_racks"] == 1
    assert not report["balance_error"]


def test_disabled_free_search_does_not_disable_offers_or_require_neighbor_observation():
    day = SeoulDay(
        "2024-12",
        city(),
        {"A": (37.5, 127), "C": (37.501, 127)},
        (RIDE,),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    sim = day.engine(radius_m=0, neighbor_radius_m=0, response=YES)
    assert sim.step({"C": RENT}).events[0].station_no == "C"
    baseline = replace(day, initial=city(A=0)).engine(radius_m=0).step({"C": RENT})
    assert not baseline.choices and baseline.events[0].outcome is Outcome.EMPTY


def test_paid_reroutes_replace_both_events_and_shift_trip_duration():
    sim = engine()
    result = sim.step({"C": RENT, "D": RETURN})
    assert [c.at for c in result.choices] == [AT, RIDE.end + WALK]
    assert [(e.at, e.station_no, e.diverted) for e in result.events] == [
        (AT + WALK, "C", True),
        (RIDE.end + WALK + timedelta(seconds=24), "D", True),
    ]
    assert [s.inventory for s in sim.snapshot.stations] == [1, 0, 0, 1]
    assert result.snapshot.by_station["C"].recent_10m.rentals == 1
    assert result.snapshot.by_station["D"].recent_10m.returns == 1
    assert not sim.in_transit and not sim.pending_choices and sim.balance.total == 2
    assert not sim.step().events


def test_no_offer_for_same_points_wrong_direction_or_out_of_radius():
    assert not engine().step({"A": RENT, "C": RENT, "D": RENT}).choices
    assert not engine().step({"C": RETURN, "B": RETURN, "D": RETURN}).choices
    assert (
        not engine(options={"A": [ReturnOption.from_meters("C", 300.1)]})
        .step({"C": RENT})
        .choices
    )
    assert not engine(C=0, D=3).step({"C": RENT, "D": RETURN}).choices


def test_nearest_three_operating_then_check_availability_and_tie_by_id():
    options = {
        "A": [
            ReturnOption.from_meters(k, d)
            for k, d in [("F", 150), ("E", 80), ("C", 80), ("D", 10)]
        ]
    }
    sim = engine(options=options, E=1, F=1)
    (chosen,) = sim.step({"C": RENT, "E": RENT, "F": RENT}).choices
    assert chosen.alternative.station_no == "C"
    assert not engine(options=options, E=1, F=1).step({"F": RENT}).choices
    initial = city(E=1, F=1)
    initial = replace(
        initial,
        stations=tuple(
            replace(s, operating=s.station_no != "D") for s in initial.stations
        ),
    )
    sim = SimulationEngine(initial, [RIDE], return_options=options, response=YES)
    assert sim.step({"F": RENT}).choices[0].alternative.station_no == "F"


def test_partial_visible_amount_and_rejection_leave_original_trip():
    def quote(trip_id, kind, key, at, nominal):
        assert (
            trip_id == "ride"
            and kind is EventKind.RENTAL
            and at == AT
            and nominal == 100
        )
        return 60 if key == "C" else 20

    response = replace(NO, quote=quote)
    result = engine(response=response).step({"A": RENT, "C": RENT})
    (offer,) = result.choices
    assert not offer.accepted and (offer.original_points, offer.offered_points) == (
        20,
        60,
    )
    assert offer.probability == response.probability(40, 100)
    assert [e.station_no for e in result.events] == ["A", "B"]


def test_walk_crosses_policy_boundary_without_reservation_or_second_offer():
    ride = replace(RIDE, start=AT + 9 * M, end=AT + 11 * M)
    sim = engine(trips=(ride,))
    first = sim.step({"C": RENT, "D": RETURN})
    assert not first.events and sim.balance.riding == 0 and sim.balance.stations == 2
    assert sim.pending_choices["ride"].alternative.station_no == "C"
    second = sim.step({"A": RENT})
    assert not second.choices
    assert [e.station_no for e in second.events] == ["C", "B"]
    assert [e.at for e in second.events] == [ride.start + WALK, ride.end + WALK]


def test_competing_rentals_same_time_do_not_reserve_and_use_id_order():
    earlier = Trip("a", AT + WALK, AT + 8 * M, "C", "B")
    sim = engine(
        trips=(RIDE, earlier),
        options={"A": NEAR["A"], "C": [ReturnOption.from_meters("A", 100)]},
    )
    step = sim.step({"C": RENT})
    rentals = [e for e in step.events if e.kind is EventKind.RENTAL]
    assert [(e.event_id, e.outcome, e.retry) for e in rentals] == [
        ("a", Outcome.APPLIED, False),
        ("ride", Outcome.EMPTY, False),
        ("ride", Outcome.APPLIED, True),
    ]
    assert rentals[1].diverted and not rentals[2].diverted
    assert len(step.choices) == 2 and step.choices[1].retry
    assert sim.snapshot.by_station["B"].inventory == 2
    assert sim.balance.total == 2


def test_free_retry_once_for_empty_origin_and_no_return_if_retry_fails():
    other = Trip("other", AT + M, AT + 4 * M, "C", "B")
    sim = engine(
        trips=(RIDE, other),
        A=0,
        D=1,
        options={"A": NEAR["A"], "C": [ReturnOption.from_meters("D", 100)]},
    )
    result = sim.step()
    assert [(e.outcome, e.retry) for e in result.events if e.event_id == "ride"] == [
        (Outcome.EMPTY, False),
        (Outcome.EMPTY, True),
    ]
    assert len(result.choices) == 1 and result.choices[0].retry
    assert not sim.in_transit and not sim.held and not sim.step().events


def test_external_return_in_flight_and_held_after_one_free_retry():
    incoming = Trip("outside", AT - M, AT + 10 * M - timedelta(seconds=10), "X", "B")
    fill = Trip("fill", AT - M, incoming.end + timedelta(seconds=5), "X", "D")
    fill_b = Trip("fill_b", AT - M, incoming.end + timedelta(seconds=30), "X", "B")
    options = {"B": NEAR["B"], "D": [ReturnOption.from_meters("B", 100)]}
    sim = SimulationEngine(
        city(B=2, D=2),
        [incoming, fill, fill_b],
        external_stations={"X"},
        return_options=options,
        response=YES,
    )
    first = sim.step({"D": RETURN})
    assert first.balance.incoming == 2 and first.balance.riding == 1
    assert sim.in_transit["outside"].destination == "D"
    second = sim.step()
    assert [(e.retry, e.outcome) for e in second.events if e.event_id == "outside"] == [
        (False, Outcome.FULL),
        (True, Outcome.FULL),
    ]
    assert sim.balance.incoming == 3 and sim.balance.held == 1 and not sim.in_transit
    assert set(sim.held) == {"outside"} and not sim.pending_choices


def test_daily_counts_do_not_mix_retry_and_paid_choice():
    class Policy:
        def decide(self, observation):
            return {"D": RETURN}

    sim = SimulationEngine(
        city(A=0), [RIDE], return_options=NEAR, response=YES, policy=Policy()
    )
    report = run_day(sim, mock=False)
    assert report["first_rental"]["attempts"] == report["first_rental"]["failures"] == 1
    assert report["rental_retry"]["outcomes"] == {"applied": 1}
    assert report["first_return"]["attempts"] == 1 and report["retry"]["attempts"] == 0
    assert report["citizens"]["rental"]["free_moves"] == 1
    assert report["citizens"]["rental"]["offers"] == 0
    assert report["citizens"]["return"]["completed"] == 1
    returned = report["citizens"]["return"]
    assert returned["detour_minutes"] == 1.65
    assert returned["ride_seconds"] == 24 and returned["walk_seconds"] == 75
    assert returned["ride_m"] == returned["walk_m"] == 100


def test_midnight_unfinished_walk_has_no_completed_transaction():
    class Policy:
        def decide(self, observation):
            return {"C": RENT}

    ride = replace(
        RIDE, start=AT + timedelta(hours=23, minutes=59), end=AT + timedelta(days=1)
    )
    sim = SimulationEngine(
        city(), [ride], return_options=NEAR, response=YES, policy=Policy()
    )
    report = run_day(sim, mock=False)
    rental = report["citizens"]["rental"]
    assert rental["pending"] == rental["accepted"] == 1
    assert rental["completed"] == 0 and rental["detour_minutes"] == 1
    assert report["balance_error"] == 0 and not sim.in_transit
    assert report["first_rental"]["outcomes"] == {}
    assert report["first_rental"]["pending"] == 1
    assert report["reward"]["seoul"]["score"] == pytest.approx(-5.77)
    assert len(sim.settle_day().midnight.walk_opening.rentals) == 1
    assert not sim.walk_opening.rentals  # 최종 정산에서는 새 대여를 시작하지 않는다.


@pytest.mark.parametrize("offer", [False, True])
def test_midnight_counts_same_first_request_once_even_with_free_retry(offer):
    class Policy:
        def decide(self, observation):
            return {"C": RENT} if offer else {}

    midnight = AT + timedelta(days=1)
    ride = replace(RIDE, start=midnight - M, end=midnight)
    sim = SimulationEngine(
        city(A=int(offer)), [ride], return_options=NEAR, response=YES, policy=Policy()
    )
    report = run_day(sim, mock=False, include_stations=True, terminal=False)
    first = report["first_rental"]
    failed = int(not offer)
    assert first["attempts"] == first["failures"] == failed
    assert first["failure_rate"] == (None if offer else 1)
    assert first["outcomes"] == ({} if offer else {"empty": 1})
    assert report["citizens"]["rental"]["pending"] == 1
    assert report["citizens"]["rental"]["completed"] == 0
    assert report["reward"]["seoul"]["failures"] == failed
    assert report["reward"]["seoul"]["abandonments"] == 0
    assert report["station_attempts"]["A"].get("rental", 0) == failed
    assert report["station_attempts"]["A"].get("rental_failed", 0) == failed
    assert report["reward"]["most_first_failures"] == (
        [] if offer else [{"station_no": "A", "failures": 1}]
    )
    assert report["mileage"]["approved_points"] == 0
    assert report["balance_error"] == 0

    # 첫 시도와 무상 재시도를 실제 도착한 날에 구분한다.
    restored = SimulationEngine(
        sim.snapshot,
        [],
        return_options=NEAR,
        response=YES,
        policy=Policy(),
        carry_in=sim.in_transit.values(),
        walk_opening=sim.walk_opening,
        mileage_opening=sim.mileage_state,
    )
    following = run_day(sim, mock=False)
    resumed = run_day(restored, mock=False)
    for key in ("first_rental", "rental_retry", "first_return", "citizens", "reward"):
        assert resumed[key] == following[key]
    assert following["first_rental"]["attempts"] == int(offer)
    assert following["citizens"]["rental"]["completed"] == int(offer)
    assert following["citizens"]["rental"]["walk_seconds"] == 15
    assert following["citizens"]["rental"]["opportunities"] == 0
    assert following["mileage"]["approved_points"] == 0  # 실제 운행 1분으로 시간 미달
    assert following["rental_retry"]["attempts"] == int(not offer)
    assert following["first_return"]["attempts"] == 1
    assert following["reward"]["seoul"]["failures"] == 0
    assert following["balance_error"] == 0


def test_carried_over_rental_failing_on_arrival_is_not_penalized_twice():
    class Policy:
        def decide(self, observation):
            return {"C": RENT}

    midnight = AT + timedelta(days=1)
    walk = replace(RIDE, start=midnight - M, end=midnight)
    # 자정에 다른 이용자가 마지막 한 대를 빌려 00:00:15 도착한 우회자는 대여할 수 없다.
    other = Trip("other", midnight, midnight + M, "C", "B")
    sim = SimulationEngine(
        city(), [walk, other], return_options=NEAR, response=YES, policy=Policy()
    )
    assert run_day(sim, mock=False, terminal=False)["first_rental"]["failures"] == 0
    arrival = sim.step()
    assert arrival.events[1].carried_over
    assert arrival.events[1].outcome is Outcome.EMPTY
    assert arrival.reward.seoul.failures == arrival.reward.seoul.abandonments == 1


@pytest.mark.parametrize(
    "intercept, rate", [(None, 0), (-2.5, 0.1), (-1.5, 0.3), (-0.5, 0.5)]
)
def test_profiles_use_separate_draws_for_awareness_and_acceptance(intercept, rate):
    response = CitizenResponse(42, intercept)
    assert response.awareness_rate == rate
    results = engine(response=response).step({"C": RENT})
    first = results.opportunities[0]
    assert first.candidate and first.aware == (first.awareness_draw < rate)
    assert bool(results.choices) == first.aware
    draw = response.draw(AT, "ride", EventKind.RENTAL)
    assert draw != first.awareness_draw
    assert draw != response.draw(AT, "ride", EventKind.RENTAL, attempt=1)
    assert draw != replace(response, region="daejeon").draw(
        AT, "ride", EventKind.RENTAL
    )
    if first.aware:
        assert results.choices[0].draw == draw


def test_r0_preserves_routes_but_not_payment_and_counts_unseen_opportunity():
    class Policy:
        def decide(self, observation):
            return {"A": RENT, "C": StationAction(Mileage.RENTAL_200)}

    sim = SimulationEngine(
        city(),
        [RIDE],
        policy=Policy(),
        response=CitizenResponse(42, None),
        return_options=NEAR,
    )
    baseline = engine(response=CitizenResponse(42, None))
    report = run_day(sim, mock=False)
    original = run_day(baseline, mock=False)
    assert sim.snapshot == baseline.snapshot
    assert report["first_rental"] == original["first_rental"]
    assert report["first_return"] == original["first_return"]
    assert report["mileage"]["approved_points"] == 100
    assert original["mileage"]["approved_points"] == 0
    counts = report["citizens"]["rental"]
    assert counts["opportunities"] == counts["candidates"] == 1
    assert counts["aware"] == counts["offers"] == counts["accepted"] == 0
    assert counts["original_paid"] == 100 and counts["acceptance_rate"] is None


def test_unavailable_origin_uses_nearest_free_retry_even_with_larger_offer():
    sim = engine(
        A=0, E=1, options={"A": [*NEAR["A"], ReturnOption.from_meters("E", 50)]}
    )
    result = sim.step({"C": RENT})
    (retry,) = result.choices
    assert retry.retry and retry.alternative.station_no == "E"
    assert result.events[0].outcome is Outcome.EMPTY
    assert len(result.opportunities) == 2 and not result.opportunities[0].candidate
    assert result.approved_points == 0


def test_common_draws_survive_midnight_delay_and_an_unrelated_retry():
    midnight = AT + timedelta(days=1)
    ride = replace(RIDE, start=midnight - M, end=midnight - timedelta(seconds=30))
    extra = Trip("extra", ride.start, midnight, "E", "F")
    options = {**NEAR, "E": [ReturnOption.from_meters("F", 30)]}
    before = engine(trips=(ride,), response=YES)
    after = engine(trips=(ride, extra), options=options, E=0, F=1, response=YES)
    for sim in (before, after):
        for _ in range(143):
            sim.step()
    direct = before.step({"D": RETURN})
    last = after.step({"C": RENT, "D": RETURN})
    assert any(c.retry for c in last.choices)
    shifted = after.step({"D": RETURN})
    left, right = (
        next(
            c
            for c in step.choices
            if c.kind is EventKind.RETURN and c.trip_id == "ride"
        )
        for step in (direct, shifted)
    )
    assert left.at < midnight < right.at and left.draw == right.draw
    first, second = (
        next(
            o
            for o in step.opportunities
            if o.kind is EventKind.RETURN and o.trip_id == "ride"
        )
        for step in (direct, shifted)
    )
    assert first.awareness_draw == second.awareness_draw and second.carry_in
    assert shifted.balance.total == last.balance.total


def test_expected_points_can_be_fractional_and_utility_is_directional():
    model = replace(YES, return_sensitivity=M1)
    assert model.probability(100, 50) == YES.probability(100, 50)
    assert replace(model, intercept=0).probability(100, 50, EventKind.RETURN) == 0.5
    options = {
        "B": [ReturnOption.from_meters("C", 50), ReturnOption.from_meters("D", 100)]
    }
    actions = {"C": RETURN, "D": StationAction(Mileage.RETURN_200)}
    # M1에서 50m·100P와 100m·200P의 효용은 모두 0이다. 이때는 가까운 순이다.
    (tie,) = (
        engine(response=replace(model, maximize_utility=True), options=options)
        .step(actions)
        .choices
    )
    assert tie.alternative.station_no == "C"
    options["B"][1] = ReturnOption.from_meters("D", 75)
    (nearest,) = engine(response=model, options=options).step(actions).choices
    assert nearest.alternative.station_no == "C"
    utility = replace(model, maximize_utility=True, quote=lambda *args: args[-1] - 0.5)
    (best,) = engine(response=utility, options=options).step(actions).choices
    assert best.alternative.station_no == "D" and best.offered_nominal == 200
    assert best.incremental_points == 199.5 and best.draw == nearest.draw
    assert (
        engine(response=model).input_signature()["citizen_response"]
        != engine(response=utility).input_signature()["citizen_response"]
    )


@pytest.mark.parametrize(
    "target, direct, expected", [("B", False, 0), ("C", True, 80), ("C", False, 200)]
)
def test_detour_then_retry_walks_to_original_destination(target, direct, expected):
    # B 대신 D로 이동하는 사이 다른 시민이 D의 마지막 자리를 쓴다.
    other = Trip("other", AT + M, RIDE.end + timedelta(seconds=1), "C", "D")
    options = {
        "B": [ReturnOption.from_meters("D", 100)],
        "D": [ReturnOption.from_meters(target, 100)],
    }
    if direct:
        options[target] = [ReturnOption.from_meters("B", 80)]
    result = engine(trips=(RIDE, other), options=options, D=2).step({"D": RETURN})
    final = [e for e in result.events if e.event_id == "ride"][-1]
    assert (
        final.retry and final.station_no == target and final.outcome is Outcome.APPLIED
    )
    assert final.post_walk_m == expected


@pytest.mark.parametrize("case", ["offer", "last_retry", "back_to_origin"])
def test_midnight_return_resume_matches_continuous_run(case):
    # 100m 이동은 24초. D가 나중에 차면 재탐색 도착은 더 늦어진다.
    initial = replace(city(B=3 if case == "last_retry" else 0, D=2), at=AT - 10 * M)
    # 유도된 D에서 다시 출발해도 재탐색 시간은 원래 목적지 B의 센터에 귀속한다.
    initial = replace(
        initial,
        stations=tuple(replace(s, center_id=s.station_no) for s in initial.stations),
        centers=tuple(CenterState(s.station_no) for s in initial.stations),
    )
    ride = replace(
        RIDE,
        start=AT - 9 * M,
        end=AT - timedelta(seconds=35 if case == "back_to_origin" else 10),
    )
    trips = [ride]
    if case != "offer":
        trips.append(
            Trip("fill", AT - 8 * M, ride.end + timedelta(seconds=5), "C", "D")
        )
    options = {
        "B": [ReturnOption.from_meters("D", 100)],
        "D": [ReturnOption.from_meters("C" if case == "last_retry" else "B", 100)],
    }
    config = {"return_options": options, "response": YES}
    sim = SimulationEngine(initial, trips, **config)
    sim.step({"A": RENT, **({} if case == "last_retry" else {"D": RETURN})})
    assert sim.pending_choices["ride"].retry == (case != "offer")
    restored = SimulationEngine(
        sim.snapshot,
        [],
        carry_in=sim.in_transit.values(),
        mileage_opening=MileageState.from_dict(sim.mileage_state.to_dict()),
        **config,
    )
    actions = {"B": RETURN} if case == "offer" else {}
    expected = sim.step(actions)
    actual = restored.step(actions)
    assert actual.events == expected.events
    assert actual.choices == expected.choices == ()
    assert actual.opportunities == expected.opportunities == ()
    assert actual.payments == expected.payments
    assert actual.reward == expected.reward
    assert restored.mileage_state == sim.mileage_state
    assert restored.held == sim.held
    assert restored.balance == sim.balance
    if case == "last_retry":
        assert "ride" in restored.held and not actual.payments
    elif case == "back_to_origin":
        assert actual.events[0].post_walk_m == 0
    else:
        assert actual.events[0].diverted and actual.events[0].post_walk_m == 100


def test_midnight_redirected_external_arrival_is_counted_once():
    ride = Trip("incoming", AT - 8 * M, AT - timedelta(seconds=10), "X", "B")
    config = {"external_stations": {"X"}, "return_options": NEAR, "response": YES}
    before = SimulationEngine(replace(city(), at=AT - 10 * M), [ride], **config)
    before.step({"D": RETURN})
    assert before.balance.incoming == 1
    carry = before.in_transit["incoming"]
    with pytest.raises(ValueError, match="반납지 변경 기록"):
        SimulationEngine(
            before.snapshot, [], carry_in=[replace(carry, end=carry.end + M)], **config
        )
    with pytest.raises(TypeError, match="이월 운행"):
        SimulationEngine(before.snapshot, [carry], **config)
    resumed = SimulationEngine(before.snapshot, [], carry_in=[carry], **config)
    assert resumed.pending_choices == before.pending_choices
    assert resumed.step().events == before.step().events
    assert resumed.balance.incoming == 0
    assert resumed.balance.total == before.balance.total


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("retry", [False, True])
def test_post_return_walk_survives_midnight(region, retry):
    # 23:59:59 반납 이후 75초 중 74초가 남는다. 이미 반납해 운행 목록은 비어 있다.
    initial = replace(city(B=3 if retry else 0), at=AT - 10 * M)
    ride = replace(RIDE, start=AT - 9 * M, end=AT - timedelta(seconds=25))
    config = {"return_options": NEAR, "response": replace(YES, region=region)}
    sim = SimulationEngine(initial, [ride], **config)
    before = sim.step({} if retry else {"D": RETURN})
    assert not sim.in_transit
    field = "retry_minutes" if retry else "detour_minutes"
    assert getattr(before.reward.seoul, field) * 60 == pytest.approx(25)
    opening = sim.walk_opening
    assert opening.walks == (("B", AT + timedelta(seconds=74), retry),)
    resumed = SimulationEngine(
        sim.snapshot,
        [],
        walk_opening=opening,
        mileage_opening=sim.mileage_state,
        **config,
    )
    expected = sim.step()
    actual = resumed.step()
    assert actual.reward == expected.reward
    assert getattr(actual.reward.seoul, field) * 60 == pytest.approx(74)
    assert resumed.mileage_state == sim.mileage_state and resumed.balance == sim.balance
    assert not resumed.walk_opening.walks
    assert getattr(resumed.step().reward.seoul, field) == 0
    with pytest.raises(ValueError, match="보행 인계 시각"):
        SimulationEngine(sim.snapshot, [], walk_opening=opening, **config)
    for origin, end in [("missing", AT + M), ("B", AT)]:
        with pytest.raises(ValueError, match="이월 보행"):
            SimulationEngine(
                replace(initial, at=AT),
                [],
                walk_opening=replace(opening, walks=((origin, end, retry),)),
                **config,
            )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("compete", [False, True])
def test_rental_walk_resumes_without_reserving_a_bike(region, retry, compete):
    # 23:59에 시작한 100m 보행은 00:00:15에 끝난다. 그 전에도 다른 사람이 빌릴 수 있다.
    initial = replace(city(A=int(not retry)), at=AT - 10 * M)
    ride = replace(RIDE, start=AT - M, end=AT + 4 * M)
    others = [Trip("other", AT, AT + M, "C", "B")] if compete else []
    config = {"return_options": NEAR, "response": replace(YES, region=region)}
    sim = SimulationEngine(initial, [ride, *others], **config)
    sim.step({} if retry else {"C": RENT})
    assert not sim.in_transit and sim.snapshot.by_station["C"].inventory == 1
    restored = SimulationEngine(
        sim.snapshot,
        others,
        carry_in=sim.in_transit.values(),
        walk_opening=sim.walk_opening,
        mileage_opening=MileageState.from_dict(sim.mileage_state.to_dict()),
        **config,
    )
    assert restored.pending_choices == sim.pending_choices
    expected = sim.step({"C": RENT})
    actual = restored.step({"C": RENT})
    assert actual.events == expected.events
    assert actual.choices == expected.choices
    assert actual.opportunities == expected.opportunities
    assert actual.reward == expected.reward
    assert actual.payments == expected.payments
    assert restored.mileage_state == sim.mileage_state
    assert restored.balance == sim.balance and restored.snapshot == sim.snapshot
    assert not restored.walk_opening.rentals
    results = [e for e in actual.events if e.event_id == "ride"]
    assert results[0].retry == retry and results[0].diverted != retry
    assert results[0].at == AT + timedelta(seconds=15)
    assert results[0].outcome is (Outcome.EMPTY if compete else Outcome.APPLIED)
    assert len(results) == (1 if compete else 2)
    assert actual.reward.seoul.abandonments == int(compete)
    if not compete:
        assert results[1].at == ride.end + WALK
    assert not restored.step().events


def test_rental_walk_at_midnight_checks_identity_and_arrival_time():
    ride = replace(RIDE, start=AT - WALK, end=AT + M)
    sim = SimulationEngine(
        replace(city(), at=AT - 10 * M), [ride], return_options=NEAR, response=YES
    )
    sim.step({"C": RENT})
    opening = sim.walk_opening
    (walk,) = opening.rentals
    assert walk.trip.start == AT
    with pytest.raises(ValueError, match="이월 대여 예약 ID 중복"):
        SimulationEngine(sim.snapshot, [walk.trip], walk_opening=opening)
    with pytest.raises(ValueError, match="이월 대여 예약 ID 중복"):
        SimulationEngine(
            sim.snapshot, [], walk_opening=replace(opening, rentals=(walk, walk))
        )
    with pytest.raises(ValueError, match="이미 거래된"):
        SimulationEngine(
            sim.snapshot,
            [],
            walk_opening=opening,
            mileage_opening=replace(sim.mileage_state, finished=frozenset({"ride"})),
        )
    bad = replace(walk, trip=replace(walk.trip, start=AT + M))
    with pytest.raises(ValueError, match="보행 기록"):
        SimulationEngine(
            sim.snapshot, [], walk_opening=replace(opening, rentals=(bad,))
        )
    restored = SimulationEngine(
        sim.snapshot, [], walk_opening=opening, mileage_opening=sim.mileage_state
    )
    assert (
        restored.input_signature()["walks_sha256"]
        != SimulationEngine(sim.snapshot, []).input_signature()["walks_sha256"]
    )
    assert restored.step().events == sim.step().events


@pytest.mark.parametrize("kind", [EventKind.RENTAL, EventKind.RETURN])
@pytest.mark.parametrize("reason", [Outcome.CLOSED, Outcome.UNKNOWN_INVENTORY])
def test_seoul_unverified_or_closed_does_not_move_nearby_stock(kind, reason):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    rental = kind is EventKind.RENTAL
    state = city()
    stations = list(state.stations)
    index = 0 if rental else 1
    stations[index] = replace(
        stations[index],
        operating=reason is not Outcome.CLOSED,
        inventory=None if reason is Outcome.UNKNOWN_INVENTORY else 1,
    )
    sim = SimulationEngine(
        replace(state, stations=tuple(stations)),
        (RIDE,),
        return_options=NEAR,
        response=ResourceScenario("seoul").response(1),
    )
    step = sim.step({"C": RENT} if rental else {"D": RETURN})
    assert step.events[-1].outcome is reason
    assert not step.choices and not step.payments
    assert sim.snapshot.by_station["C"].inventory == 1
    assert sim.snapshot.by_station["D"].inventory == 0
    assert sim.balance.held == int(not rental)


@pytest.mark.parametrize(
    "meters,expected",
    [
        (0, 0.965),
        (100, 0.965),
        (100.01, 0.89),
        (200, 0.89),
        (250, 0.74),
        (300, 0.74),
        (400, 0.535),
        (500, 0.35),
        (500.01, 0),
    ],
)
def test_seoul_empty_retry_distance_bands(meters, expected):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    response = ResourceScenario("seoul").response(42)
    assert response.empty_retry_probability(meters) == expected


def test_seoul_500m_is_rental_retry_only(monkeypatch):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    draws = []

    def draw(self, at, trip_id, kind, decision="accept", attempt=0):
        draws.append(decision)
        return 0.0

    monkeypatch.setattr(CitizenResponse, "draw", draw)
    day = SeoulDay(
        "2024-12",
        city(A=0, B=3),
        {"A": (37.5, 127), "C": (37.504, 127), "B": (37.6, 127), "D": (37.604, 127)},
        (RIDE,),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    response = ResourceScenario("seoul").response(42)
    sim = day.engine(response=response)
    assert not sim.snapshot.by_station["A"].neighbor_ids
    result = sim.step({"C": RENT})
    (move,) = result.choices
    assert move.retry and move.probability == 0.35
    assert result.events[1].at == AT + move.alternative.delay
    assert result.events[1].retry and result.events[1].outcome is Outcome.APPLIED
    assert draws.count("empty_retry") == 1
    # 반납 목적지까지 약 445m인 대안과 300m 밖 제안은 여전히 제외한다.
    assert sim.step().events[-1].outcome is Outcome.FULL
    assert sim.balance.held == 1
    normal = replace(day, initial=city()).engine(response=response)
    assert not normal.step({"C": RENT}).choices


def test_seoul_rejected_retry_does_not_draw_again(monkeypatch):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    draws = []

    def draw(self, at, trip_id, kind, decision="accept", attempt=0):
        draws.append(decision)
        return 0.74

    monkeypatch.setattr(CitizenResponse, "draw", draw)
    options = {
        "A": [ReturnOption.from_meters("C", 299), ReturnOption.from_meters("D", 300)]
    }
    result = engine(
        A=0, D=1, response=ResourceScenario("seoul").response(1), options=options
    ).step()
    assert draws.count("empty_retry") == 1
    assert not result.choices and len(result.events) == 1
    assert result.events[0].outcome is Outcome.EMPTY


def test_seoul_retry_carry_preserves_walk_and_minimum_riding_time(monkeypatch):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    class Policy:
        def decide(self, observation):
            return {"C": RENT, "B": RETURN}

    draws = []

    def draw(self, at, trip_id, kind, decision="accept", attempt=0):
        if decision == "empty_retry":
            draws.append((at, trip_id))
        return 0.0

    monkeypatch.setattr(CitizenResponse, "draw", draw)
    start = AT + timedelta(hours=23, minutes=59)
    trip = replace(RIDE, start=start, end=start + timedelta(seconds=299))
    options = {"A": [ReturnOption.from_meters("C", 500)]}
    settings = {
        "return_options": options,
        "policy": Policy(),
        "response": ResourceScenario("seoul").response(1),
    }
    sim = SimulationEngine(city(A=0), [trip], **settings)
    first = run_day(sim, mock=False, terminal=False)
    assert first["citizens"]["rental"]["retry_walk_seconds"] == 60
    assert first["citizens"]["rental"]["free_moves"] == 1
    assert first["reward"]["seoul"]["abandonments"] == 0
    assert first["rental_retry"]["attempts"] == 0
    resumed = SimulationEngine(
        sim.snapshot,
        [],
        walk_opening=sim.walk_opening,
        mileage_opening=sim.mileage_state,
        **settings,
    )
    second = run_day(resumed, mock=False)
    assert draws == [(start, trip.trip_id)]
    assert second["citizens"]["rental"]["retry_walk_seconds"] == 315
    assert second["citizens"]["rental"]["free_moves"] == 0
    assert second["rental_retry"]["outcomes"] == {"applied": 1}
    assert second["mileage"]["approved_points"] == 0
    assert first["balance_error"] == second["balance_error"] == 0


def test_seoul_retry_does_not_reserve_or_retry_twice(monkeypatch):
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    monkeypatch.setattr(CitizenResponse, "draw", lambda *args: 0.0)
    other = Trip("other", AT + M, AT + 4 * M, "C", "B")
    sim = engine(
        trips=(RIDE, other),
        A=0,
        D=1,
        response=ResourceScenario("seoul").response(2),
        options={
            "A": [ReturnOption.from_meters("C", 400)],
            "C": [ReturnOption.from_meters("D", 100)],
        },
    )
    report = run_day(sim, mock=False)
    assert report["rental_retry"]["outcomes"] == {"empty": 1}
    assert report["reward"]["seoul"]["abandonments"] == 1
    assert report["citizens"]["rental"]["free_moves"] == 1
    assert report["first_return"]["attempts"] == 1
    assert report["balance_error"] == 0


def test_daejeon_keeps_existing_free_move_profile():
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    response = ResourceScenario("daejeon").response(42)
    assert (
        response.settings()
        == CitizenResponse(region="daejeon", seed=42, maximize_utility=True).settings()
    )
    assert "retry_profile" not in response.settings()
    with pytest.raises(ValueError, match="서울"):
        replace(response, retry_profile="distance_v1")


def test_seoul_retry_has_its_own_random_stream_and_costs_no_points():
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    default = ResourceScenario("seoul").response(42)
    disabled = ResourceScenario("seoul", behavior="retry_off").response(42)
    no_incentive = ResourceScenario("seoul", response_multiplier=0).response(42)
    assert default.draw(AT, "ride", EventKind.RENTAL) != default.draw(
        AT, "ride", EventKind.RENTAL, "empty_retry"
    )
    # 같은 시민의 무상 재탐색은 수락 배율과 무관하다.
    for i in range(10):
        trip = replace(RIDE, trip_id=str(i))
        first = engine(A=0, trips=(trip,), response=default).step()
        second = engine(A=0, trips=(trip,), response=no_incentive).step()
        assert first.events == second.events
        assert first.choices == second.choices
        assert first.approved_points == 0

    off = engine(A=0, response=disabled).step()
    assert not off.choices and off.events[0].outcome is Outcome.EMPTY
    assert len(off.events) == 1
