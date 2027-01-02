"""신규 대전 공통 시민 반응·반납일과 처리일·실제 보상. 합성 사건만 사용한다."""

from dataclasses import replace
from datetime import timedelta

import pytest
from test_tashu_operating_day import (
    END,
    FIRST,
    FIXED,
    MID,
    SPEC,
    D,
    M,
    book,
    event,
    limits,
    make,
    restore,
    ride,
)

from ai_backend.rebalancing.contracts import (
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.engine import (
    EventKind,
    MileageState,
    Opening,
    ReturnLimit,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.citizens import M0, M1, CitizenResponse, ReturnOption
from ai_backend.rebalancing.engine.mileage import TrainingLimits
from ai_backend.rebalancing.engine.network import Interval
from ai_backend.rebalancing.evaluation.citizen_analysis import citizen_evidence
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.seoul_continuity import TashuContinuation
from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT, Experiment
from ai_backend.rebalancing.independent_run import IndependentDays
from ai_backend.rebalancing.regions import get_region
from ai_backend.rebalancing.resource_scenario import (
    ResourceScenario,
    comparison_scenarios,
)

S = timedelta(seconds=1)
RENT = EventKind.RENTAL
BACK = EventKind.RETURN
DJ = "daejeon"
agent = ResourceScenario(DJ).response(42, operating=True)
option = ReturnOption.from_meters


def network(stock, at=FIRST):
    return NetworkSnapshot(
        at, tuple(StationState(k, None, 10, n, True) for k, n in stock.items())
    )


def offers(**items):
    return {key: StationAction(Mileage(code)) for key, code in items.items()}


class Policy:
    def __init__(self, actions):
        self.actions = actions

    def decide(self, view):
        return {
            k: v
            for k, v in self.actions.items()
            if view.snapshot.by_station[k].inventory is not None
        }


def simulation(
    trips=(),
    *,
    stock=None,
    edges=None,
    actions=None,
    spec=SPEC,
    response=agent,
    at=FIRST,
    link=None,
    cap=None,
):
    snapshot = network(stock or {"A": 5, "B": 5, "C": 5}, at)
    kw = {}
    if link:
        snapshot = link.prepare(replace(make(at), initial=snapshot), None).initial
        ledger, walks, rides = link.carry
        kw.update(mileage_opening=ledger, walk_opening=walks, carry_in=rides)
        cap = ledger.limits
    else:
        kw.update(
            opening=Opening(
                stations=snapshot.stations,
                observed_at=at - 2 * M,
                received_at=at - 2 * M,
            )
        )
    sim = SimulationEngine(
        snapshot,
        trips,
        predictor=FIXED,
        policy=Policy(actions or {}),
        operating_day=spec,
        return_limit=ReturnLimit.UNLIMITED,
        lead_minutes=2,
        response=response,
        return_options=edges or {},
        mileage_limits=cap or limits(at),
        mileage_seed=response.seed,
        **kw,
    )
    if link:
        link.restore(sim)
    return sim


@pytest.fixture
def draws(monkeypatch):
    calls = []

    def draw(self, at, trip_id, kind, decision="accept", attempt=0):
        calls.append((at, trip_id, kind, decision, attempt))
        return 0.0

    monkeypatch.setattr(CitizenResponse, "draw", draw)
    return calls


def test_regional_response_and_control_are_versioned():
    assert agent.rental_sensitivity == M0 and agent.return_sensitivity == M1
    assert (
        agent.awareness_rate == 0.3
        and agent.intercept == -1.5
        and agent.maximize_utility
    )
    assert agent.probability(100, 100, RENT) == pytest.approx(0.214165, abs=0.00001)
    assert agent.probability(100, 100, BACK) == pytest.approx(0.154465, abs=0.00001)
    assert ResourceScenario(DJ).response(42).return_sensitivity == M0
    assert ResourceScenario(DJ).response(42).retry_profile is None
    assert "tashu_operating" not in ResourceScenario("seoul").response(42).settings()
    for sweep, size in [("sensitivity", 2), ("tashu_factors", 4)]:
        cases = comparison_scenarios(ResourceScenario(DJ), sweep, operating=True)
        responses = [c.response(42, operating=True) for c in cases]
        assert len({c.comparison_label(True) for c in cases}) == size
        assert responses[0] == agent
        assert (
            responses[1].return_sensitivity == M0
            and responses[1].retry_profile == "nearby"
        )
        assert all(
            c.draw(FIRST, "one", RENT) == agent.draw(FIRST, "one", RENT)
            for c in responses
        )
    assert (
        len(
            {
                agent.draw(FIRST, "one", RENT, k)
                for k in ("aware", "accept", "empty_retry")
            }
        )
        == 3
    )


@pytest.mark.parametrize(
    ("meters", "prob"),
    [
        (100, 0.965),
        (100.01, 0.89),
        (200, 0.89),
        (200.01, 0.74),
        (300, 0.74),
        (300.01, 0.535),
        (400, 0.535),
        (400.01, 0.35),
        (500, 0.35),
        (500.01, 0),
    ],
)
def test_distance_retry_is_independent_of_paid_response(meters, prob):
    assert replace(agent, response_multiplier=0).empty_retry_probability(meters) == prob


@pytest.mark.parametrize(
    "behavior,maximum", [("regional", 500), ("tashu_reference", 300)]
)
def test_retry_radius_does_not_expand_paid_or_neighbor_radius(behavior, maximum):
    data = replace(make(), locations={"A": (36.0, 127.0), "B": (36.0036, 127.0)})
    sim = data.engine(
        lead_minutes=2,
        operating_day=SPEC,
        response=ResourceScenario(DJ, behavior=behavior).response(0, operating=True),
        mileage_limits=limits(FIRST),
    )
    assert bool(sim._fleet.options["A"]) == (maximum == 500)
    assert (
        not sim._fleet.offer_options["A"]
        and not sim.snapshot.by_station["A"].neighbor_ids
    )


def test_d1_boundaries_and_three_candidates_without_replacement(draws):
    def choose(seconds, options, actions):
        trip = Trip(
            "r", FIRST, FIRST + seconds * S, "A", "B", requested_at=FIRST - 10 * M
        )
        return agent.choose(
            trip,
            BACK,
            Interval(network(dict.fromkeys("ABCDE", 5)), ReturnLimit.UNLIMITED),
            {"B": options},
            actions,
        )

    candidates = (option("A", 50), option("C", 100), option("D", 150), option("E", 200))
    actions = offers(A="return_100", C="return_200")
    # 100P와 50m의 효용 차이가 상쇄되면 가까운 A를 유지한다.
    assert choose(3576, candidates, actions).alternative.station_no == "A"
    candidates = (option("A", 60), *candidates[1:])
    assert choose(3576, candidates, actions).alternative.station_no == "C"
    assert choose(3577, candidates, actions).alternative.station_no == "A"
    assert choose(3589, candidates, actions) is None
    assert choose(900, candidates, offers(E="return_200")) is None
    assert choose(900, (option("A", 300.01),), actions) is None
    assert [c[3] for c in draws].count("accept") == 3
    assert all(c[0] == FIRST - 10 * M for c in draws)


@pytest.mark.parametrize(
    "seconds,approved,reason",
    [
        (299, 0, "short_trip"),
        (300, 300, "approved"),
        (3600, 300, "approved"),
        (3601, 0, "late"),
    ],
)
def test_actual_trip_interval_uses_seconds(seconds, approved, reason):
    ledger = book()
    ledger.settle(event(MID, "ride"), 200)
    payments = ledger.settle(event(MID + seconds * S, "ride", BACK), 100)
    assert sum(p.approved for p in payments) == approved and {
        p.reason for p in payments
    } == {reason}
    assert ledger.daily_budget.remaining == 10000 - approved
    assert not ledger.settle(event(MID + seconds * S, "ride", BACK), 100)


def test_invalidated_detour_does_not_prevent_original_return(draws):
    sim = simulation(
        [ride("r", FIRST, FIRST + 3590 * S)],
        edges={"B": [option("C", 100)]},
        actions=offers(A="rental_200", B="return_100", C="return_200"),
    )
    report = run_day(sim, mock=False)
    assert report["citizens"]["return"]["audit"]["d1_excluded"] == 1
    assert (
        report["first_return"]["attempts"] == 1
        and report["mileage"]["episode_approved_points"] == 300
    )
    assert report["reward"]["seoul"]["detour_minutes"] == 0


@pytest.mark.parametrize("stock,reason", [(5, "paid_closed"), (0, "closed")])
def test_known_winter_closure_blocks_walk_at_planned_arrival(stock, reason, draws):
    at = FIRST.replace(month=1)
    sim = simulation(
        [ride("night", at + 23 * 60 * M - 2 * M)],
        stock={"A": stock, "B": 5, "C": 5},
        edges={"A": [option("C", 400 if not stock else 200)]},
        actions=offers(C="rental_200"),
        at=at,
    )
    report = run_day(sim, mock=False)
    assert report["citizens"]["rental"]["audit"][reason] == 1
    assert report["citizens"]["rental"]["free_moves"] == 0
    assert all(row[3] not in ("empty_retry", "accept") for row in draws)


def test_one_retry_after_paid_diversion_failure_and_no_reservation(draws):
    sim = simulation(
        [ride("r", FIRST), Trip("compete", FIRST + S, FIRST + 10 * M, "B", "A")],
        stock={"A": 1, "B": 1, "C": 1},
        edges={"A": [option("B", 100)], "B": [option("C", 400)]},
        actions=offers(B="rental_200", C="rental_100"),
    )
    step = sim.step()
    assert [
        (x.original, x.alternative.station_no, x.retry)
        for x in step.choices
        if x.trip_id == "r"
    ] == [("A", "B", False), ("B", "C", True)]
    assert step.reward.seoul.failures == 1 and step.reward.seoul.abandonments == 0
    assert (
        step.reward.seoul.detour_minutes == 1.25
        and step.reward.seoul.retry_minutes == 5
    )
    assert step.reward.seoul.losses()["detour_minutes"] == 0.0125
    assert sum(k[3] == "empty_retry" for k in draws) == 1
    paid = sim.step().payments
    assert [p.route for p in paid if p.trip_id == "r"] == ["retry"]


def test_rejected_retry_is_not_no_candidate_or_second_draw(monkeypatch):
    monkeypatch.setattr(CitizenResponse, "draw", lambda *args: 0.99)
    sim = simulation(
        [ride("r", FIRST)],
        stock={"A": 0, "B": 2, "C": 2},
        edges={"A": [option("B", 50), option("C", 100)]},
    )
    report = run_day(sim, mock=False)
    audit = report["citizens"]["rental"]["audit"]
    assert audit["declined"] == 1 and "no_candidate" not in audit
    assert (
        report["reward"]["seoul"]["abandonments"] == 1
        and not report["first_return"]["attempts"]
    )


def test_retry_walk_spans_operating_boundary_once(draws):
    spec = replace(SPEC, mode="full", terminal=False)
    state = {"A": 0, "B": 5, "C": 1}
    edges = {"A": [option("C", 400)]}
    sim = simulation([ride("walk", END - M)], stock=state, edges=edges, spec=spec)
    a = run_day(sim, mock=False, terminal=False)
    assert a["reward"]["seoul"]["retry_minutes"] == 1
    assert (
        a["first_rental"]["failures"] == 1 and a["reward"]["seoul"]["abandonments"] == 0
    )
    link = TashuContinuation(sim)
    assert link.carry[1].rentals[0].choice.retry_draw == 0
    nxt = simulation(
        stock=state, edges=edges, spec=replace(spec, terminal=True), link=link, at=END
    )
    b = run_day(nxt, mock=False)
    assert b["rental_retry"]["attempts"] == 1 and b["first_rental"]["attempts"] == 0
    assert (
        b["reward"]["seoul"]["retry_minutes"] == 4
        and b["reward"]["losses"]["detour_minutes"] == 0
    )
    assert sum(k[3] == "empty_retry" for k in draws) == 1


@pytest.mark.parametrize("terminal", [True, False])
def test_return_walk_and_actual_settlement_cost(terminal, draws):
    spec = replace(SPEC, mode="full", terminal=terminal)
    edges = {"B": [option("C", 100)]}
    sim = simulation(
        [ride("r", END - 6 * M, END - 12 * S)],
        edges=edges,
        spec=spec,
        actions=offers(A="rental_200", C="return_100"),
    )
    a = run_day(sim, mock=False, terminal=terminal)
    reports = [a]
    if not terminal:
        nxt = simulation(
            edges=edges,
            spec=replace(spec, terminal=True),
            link=TashuContinuation(sim),
            at=END,
        )
        reports.append(run_day(nxt, mock=False))
    assert sum(
        r["reward"]["seoul"]["detour_minutes"] for r in reports
    ) == pytest.approx(99 / 60)
    assert sum(r["mileage"]["episode_approved_points"] for r in reports) == 200
    assert sum(
        r["reward"]["losses"]["approved_points"] for r in reports
    ) == pytest.approx(0.04)
    if terminal:
        rows = citizen_evidence(a, sim.settlement, retry_profile=sim.retry_profile)
        assert (
            rows["rental"]["original_paid"] == 200 and rows["return"]["completed"] == 1
        )
        assert (
            rows["return"]["walk_seconds"] == 75
            and rows["return"]["ride_seconds"] == 24
        )


@pytest.mark.parametrize("stock,minutes", [(10, 0), (19, 5), (39, 10)])
def test_unlimited_200_percent_and_no_double_cost_at_400(stock, minutes):
    sim = simulation([ride("r", FIRST)], stock={"A": 5, "B": stock})
    result = sim.step()
    assert result.snapshot.by_station["B"].inventory == stock + 1
    assert result.reward.seoul.excess_minutes == minutes
    assert result.reward.seoul.losses()["excess_minutes"] == minutes * 0.0005


def test_off_and_on_delayed_monthly_and_personal_days():
    for daily in (False, True):
        at = MID - D
        cap = limits(at, 300000, daily=daily, next_amount=310000)
        ledger = book(at, cap=cap)
        ledger.settle(event(MID - 6 * M, "ride"), 200)
        paid = ledger.settle(event(MID - M, "ride", BACK), 100, processed_at=MID + M)
        assert sum(p.approved for p in paid) == 300
        ledger.advance(FIRST)
        state = ledger.snapshot()
        assert state.city_spent == 300 and not state.monthly and not state.daily
        assert state.delayed_total(monthly=True) == 300
        copy = restore(state)
        assert copy.budget.remaining == 309700
        assert (copy.daily_budget.remaining if daily else None) == (
            9700 if daily else None
        )
        invalid = state.to_dict()
        invalid["delayed"] *= 2
        with pytest.raises(ValueError):
            MileageState.from_dict(invalid)
        with pytest.raises(ValueError):
            restore(replace(state, delayed={}))


@pytest.mark.parametrize(
    "monthly,daily,expected,reason",
    [(500, 500, 100, "daily"), (5900, 100, 100, "monthly"), (0, 0, 300, "trip")],
)
def test_approval_prioritizes_rental_with_personal_caps(
    monthly, daily, expected, reason
):
    at = MID + 15 * D
    ledger = book(at)
    base = ledger.snapshot()
    owner = ledger._riders["ride"]
    state = replace(
        base,
        monthly={owner: monthly},
        daily={owner: daily},
        city_spent=monthly,
        city_day_opening_spent=monthly - daily,
    )
    ledger = restore(state)
    ledger.settle(event(at, "ride"), 200)
    payments = ledger.settle(event(at + 5 * M, "ride", BACK), 200)
    assert [p.approved for p in payments] == [
        min(expected, 200),
        max(0, expected - 200),
    ]
    assert payments[-1].reason == reason


@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_learning_path_forbids_daily_cap(tmp_path, policy):
    with pytest.raises(ValueError, match="평가 전용"):
        IndependentDays(
            tmp_path,
            get_region(DJ),
            [FIRST.date()],
            "development",
            None,
            Experiment(lead_minutes=2),
            training_policy=policy,
            training=policy == "E0-A",
            daily_budget=True,
        )


def test_actual_points_are_counted_for_both_policies_but_only_cost_e0a():
    for limits_, exp, expected in [
        (TrainingLimits(region=DJ, month="2026-05"), Experiment(lead_minutes=2), 0.06),
        (limits(FIRST, daily=False), TRUCK_EXPERIMENT, 0),
    ]:
        sim = simulation(
            [ride("paid", FIRST)],
            actions=offers(A="rental_200", B="return_200"),
            cap=limits_,
        )
        report = run_day(sim, mock=False, weights=exp.weights)
        assert report["mileage"]["episode_approved_points"] == 300
        assert report["reward"]["losses"]["approved_points"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("amount", "enabled", "expected", "reason"),
    [
        (0, True, 0, "city_monthly"),
        (3100, True, 100, "city_daily"),
        (3100, False, 300, None),
    ],
)
def test_quote_priority_calendar_report_and_csv(amount, enabled, expected, reason):
    import json

    from ai_backend.rebalancing.evaluation.independent_comparison import (
        _budget_evidence,
    )
    from ai_backend.ui.independent_workspace import daily_csv, daily_rows

    cap = limits(FIRST, amount, daily=enabled)
    sim = simulation(
        [ride("r", FIRST)], actions=offers(A="rental_100", B="return_200"), cap=cap
    )
    assert sim._ledger.quote("r", RENT, "A", FIRST, 200) == (200 if not enabled else 0)
    report = run_day(sim, mock=False)
    evidence = _budget_evidence(json.loads(json.dumps(report)))
    first, second = evidence["calendar_days"]
    assert first["approved_points"] == expected and second["approved_points"] == 0
    assert first["rejections"] == ({reason: 2 if amount == 0 else 1} if reason else {})
    assert report["reward"]["losses"]["approved_points"] == pytest.approx(
        expected * 0.0002
    )
    if enabled:
        assert first["daily"]["closing_remaining"] == 0
        assert first["daily"]["denied"] == int(reason == "city_daily")
        assert (
            first["daily"]["below_100_at"]
            == (FIRST + (5 * M if amount else 0 * S)).isoformat()
        )
    row = {
        **evidence,
        "overlap": {},
        "terminal": True,
        "unsettled_trips": 0,
        "unsettled_points": 0,
    }
    batch = {"calendar": "tashu", "daily_budget": enabled, "rows": [row], "region": DJ}
    [display] = daily_rows(batch)
    assert ("다음 날 00시" in daily_csv(batch)) == enabled
    if enabled:
        assert display["calendar_0_approved_points"] == expected
        assert display["calendar_1_opening_remaining"] == (amount - expected) // 30


def test_failed_retry_after_competition_is_final(draws):
    sim = simulation(
        [ride("empty", FIRST), Trip("take", FIRST + S, FIRST + 10 * M, "B", "A")],
        stock={"A": 0, "B": 1, "C": 2},
        edges={"A": [option("C", 200), option("B", 100)], "B": [option("C", 10)]},
    )
    result = sim.step()
    assert [c.alternative.station_no for c in result.choices] == ["B"]
    assert result.reward.seoul.failures == result.reward.seoul.abandonments == 1
    assert not any(k == "empty" for k in sim.in_transit)
    assert not result.payments and not result.reward.seoul.detour_minutes
    assert sim.citizen_audit["rental"]["band_100_empty"] == 1


def test_no_compensation_with_fourth_candidate_or_unverified_stock(draws):
    options = {"A": [option(k, 10 * i) for i, k in enumerate("BCDE", 1)]}
    view = Interval(
        network({"A": 1, "B": None, "C": 0, "D": 0, "E": 2}), ReturnLimit.UNLIMITED
    )
    assert (
        agent.choose(ride("no", FIRST), RENT, view, options, offers(E="rental_200"))
        is None
    )
    assert not any(d[3] == "accept" for d in draws)


def test_departure_before_midnight_arrival_same_operating_day(draws):
    sim = simulation(
        [ride("before", MID + D - M)],
        edges={"A": [option("C", 100)]},
        actions=offers(C="rental_100"),
    )
    report = run_day(sim, mock=False)
    assert report["citizens"]["return"]["carry_in"] == 0
    assert report["citizens"]["rental"]["completed"] == 1
    assert report["mileage"]["budget"]["calendar_days"][1]["approved_points"] == 100


def test_post_return_walk_is_split_without_replaying_approval(draws):
    spec = replace(SPEC, mode="full", terminal=False)
    edges = {"B": [option("C", 100)]}
    sim = simulation(
        [ride("ret", END - 8 * M, END - 39 * S)],
        spec=spec,
        edges=edges,
        actions=offers(C="return_100"),
    )
    a = run_day(sim, mock=False, terminal=False)
    nxt = simulation(
        at=END,
        spec=replace(spec, terminal=True),
        edges=edges,
        link=TashuContinuation(sim),
    )
    b = run_day(nxt, mock=False)
    assert [row["citizens"]["return"]["walk_seconds"] for row in (a, b)] == [15, 60]
    assert [row["mileage"]["episode_approved_points"] for row in (a, b)] == [100, 0]
    assert b["citizens"]["return"]["offers"] == 0


def test_net_9800_handover_daily_limit_and_operating_cost():
    from test_tashu_operating_day import synthetic_reconstruction, transact

    ledger = book()
    payments = transact(ledger, MID + M)
    ledger.advance(FIRST)
    state, _ = synthetic_reconstruction(
        ledger.snapshot(), payments, [("r-1", ("ride", BACK), MID + 9 * M, 100)]
    )
    # 합성 승인 근거를 보존한 01시 상태를 직렬화해 같은 이용자 시드로 복원한다.
    sim = SimulationEngine(
        make().initial,
        [ride("new", MID + D + 10 * M)],
        lead_minutes=2,
        operating_day=SPEC,
        return_limit=ReturnLimit.UNLIMITED,
        predictor=FIXED,
        policy=Policy(offers(A="rental_200")),
        response=replace(agent, seed=0),
        mileage_limits=state.limits,
        mileage_opening=restore(state).snapshot(),
    )
    report = run_day(sim, mock=False)
    budget = report["mileage"]["budget"]
    first, second = budget["calendar_days"]
    assert report["operating_day"]["history"] == "U2"
    assert first["daily"]["opening_remaining"] == 9800
    assert (
        first["approved_points"] == 0
        and second["approved_points"] == second["net_spent"] == 200
    )
    assert (second["daily"]["limit"], second["daily"]["closing_remaining"]) == (
        10326,
        10126,
    )
    assert budget["remaining_after_settlement"] == 309600
    assert report["reward"]["seoul"]["approved_points"] == 200


def test_replayed_retry_needs_departure_draw(draws):
    spec = replace(SPEC, mode="full", terminal=False)
    sim = simulation(
        [ride("walk", END - M)],
        stock={"A": 0, "B": 5, "C": 1},
        edges={"A": [option("C", 400)]},
        spec=spec,
    )
    run_day(sim, mock=False, terminal=False)
    link = TashuContinuation(sim)
    ledger, walks, rides = link.carry
    row = walks.rentals[0]
    invalid = replace(row, choice=replace(row.choice, retry_draw=0.99))
    link.carry = ledger, replace(walks, rentals=(invalid,)), rides
    with pytest.raises(ValueError, match="추첨"):
        simulation(at=END, spec=replace(spec, terminal=True), link=link)


def test_actual_overdue_return_is_recorded_but_not_paid():
    sim = simulation(
        [ride("late", FIRST, FIRST + 3601 * S)],
        actions=offers(A="rental_200", B="return_100"),
    )
    row = run_day(sim, mock=False)
    assert row["citizens"]["return"]["audit"]["original_late"] == 1
    assert row["mileage"]["limited_by"] == {"late": 2}
    assert not row["reward"]["losses"]["approved_points"]
    assert sim.snapshot.by_station["B"].inventory == 6
