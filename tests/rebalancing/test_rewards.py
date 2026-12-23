"""정책 경계, 사건 사이의 비용과 서울·센터 합계 검증."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.seoul import SeoulDay
from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationForecast,
    StationState,
    TruckIntervention,
    TruckTask,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    MileageLimits,
    MileageState,
    ReturnOption,
    RewardTerms,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.fleet import compare_policies
from ai_backend.rebalancing.fieldops import Visit, plan_work
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.policies import ForecastMileage, NoMileage
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
A = StationState("A", "west", 20, 1, True)
B = StationState("B", "east", 20, 0, True)
CITY = NetworkSnapshot(AT, (A, B), (CenterState("west"), CenterState("east")))
RIDE = Trip("t", AT + 2 * M, AT + 6 * M, "A", "B")
BOUNDS = InventoryRange(1, 2, 3)
ZERO = Demand(0, 0)
RENT = StationAction(Mileage.RENTAL_100)
RETURN = StationAction(Mileage.RETURN_100)


@pytest.mark.parametrize("seconds", [24, 25])
def test_midnight_return_is_scored_only_when_attempted(seconds):
    class Policy:
        def decide(self, observation):
            return {"A": RETURN}

    midnight = AT + timedelta(days=1)
    ride = replace(RIDE, end=midnight - timedelta(seconds=seconds))
    engine = SimulationEngine(
        CITY,
        [ride],
        policy=Policy(),
        response=CitizenResponse(intercept=100, awareness=1),
        return_options={"B": [ReturnOption.from_meters("A", 100)]},
    )
    steps = []
    report = run_day(
        engine, mock=False, on_step=steps.append, include_stations=True, terminal=False
    )
    pending = int(seconds == 24)  # 100m 주행에 24초. 자정 도착은 다음 날 처리한다.
    assert report["first_return"]["attempts"] == 1 - pending
    assert report["first_return"]["pending"] == pending
    assert report["first_return"]["failures"] == 0
    assert report["citizens"]["return"]["pending"] == pending
    assert report["citizens"]["return"]["completed"] == 1 - pending
    assert report["station_attempts"]["B"].get("return_failed", 0) == 0
    assert steps[-1].reward.by_center["east"].failures == 0
    assert steps[-1].reward.by_center["west"].failures == 0
    assert steps[-1].reward.seoul.failures == 0
    assert report["balance_error"] == 0
    following = run_day(engine, mock=False)
    assert following["first_return"]["attempts"] == pending
    assert following["citizens"]["return"]["completed"] == pending
    assert following["mileage"]["approved_points"] == 100 * pending
    assert following["reward"]["seoul"]["failures"] == 0
    assert following["balance_error"] == 0


def test_reward_example_and_sensitivity():
    terms = RewardTerms(
        failures=120,
        abandonments=30,
        empty_minutes=1000,
        excess_minutes=500,
        approved_points=30000,
        distance_km=40,
        handling_minutes=120,
        detour_minutes=400,
    )
    assert terms.score() == pytest.approx(-164.45)
    assert terms.score(include_imbalance=False) == pytest.approx(-162.2)
    assert terms.score(cost_scale=0.5) == pytest.approx(-160.35)
    assert terms.score(cost_scale=2) == pytest.approx(-172.65)
    assert RewardTerms(distance_km=5, handling_minutes=10).score() == -0.25
    assert RewardTerms(
        approved_points=1000, detour_minutes=10
    ).score() == pytest.approx(-0.30)
    assert RewardTerms(failures=1).score() == RewardTerms(approved_points=5000).score()


@pytest.mark.parametrize(
    ("stock", "expected"),
    [
        (0, Mileage.RETURN_200),
        (1.9, Mileage.RETURN_100),
        (2, Mileage.NONE),
        (18, Mileage.NONE),
        (18.1, Mileage.RENTAL_100),
        (20, Mileage.RENTAL_200),
        (40, Mileage.RENTAL_200),
    ],
)
def test_rule_uses_30m_only_and_excludes_unavailable(stock, expected):
    forecast = StationForecast(Demand(1, stock), Demand(50, 0))
    city = replace(CITY, stations=(A, B, replace(A, station_no="X", inventory=None)))
    engine = SimulationEngine(
        city,
        [],
        predictor=FixedDemandPredictor(forecast),
        operating_ranges=lambda _: {"A": BOUNDS},
        policy=ForecastMileage(),
    )
    actions = engine.plan().decision.actions
    assert actions == {"A": StationAction(expected)}
    assert NoMileage().decide(engine.observe()) == {
        "A": StationAction(Mileage.NONE),
        "B": StationAction(Mileage.NONE),
    }
    missing = SimulationEngine(CITY, [], operating_ranges=lambda _: {"A": BOUNDS})
    assert not ForecastMileage().decide(missing.observe())


@pytest.mark.parametrize("remaining", [0, 99, 150, 200])
def test_rule_depletion_ignores_private_balance(remaining):
    obs = SimulationEngine(
        CITY,
        [],
        mileage_limits=MileageLimits(city_monthly=remaining),
        predictor=FixedDemandPredictor(StationForecast(Demand(5, 0), ZERO, ZERO)),
    ).observe()
    assert obs.projections["A"].after_30m == -4
    assert ForecastMileage().decide(obs)["A"] == StationAction(Mileage.RETURN_200)


def test_cross_center_charges_each_station_until_actual_event_time():
    engine = SimulationEngine(
        CITY,
        [replace(RIDE, end=AT + 7 * M)],
        operating_ranges=lambda _: {"A": BOUNDS, "B": BOUNDS},
        mileage_opening=MileageState(AT, {}),
    )
    reward = engine.step({"A": RENT, "B": RETURN}).reward
    for center, minutes in [("west", 8), ("east", 7)]:
        assert reward.by_center[center] == RewardTerms(
            empty_minutes=minutes,
            approved_points=100,
            empty_coverage_minutes=10,
            excess_coverage_minutes=10,
            imbalance_minutes=minutes,
            covered_station_minutes=10,
        )
    assert reward.seoul == RewardTerms.total(reward.by_center.values())
    assert reward.seoul.score() == pytest.approx(-0.07)
    assert sum(t.score() for t in reward.by_center.values()) == pytest.approx(
        reward.seoul.score()
    )


def test_accepted_walk_is_split_between_steps_and_charged_at_original_center():
    ride = replace(RIDE, start=AT + 9 * M, end=AT + 15 * M, origin="B", destination="A")
    engine = SimulationEngine(
        replace(CITY, stations=(A, replace(B, inventory=1))),
        [ride],
        return_options={"B": [ReturnOption.from_meters("A", 100)]},
        response=CitizenResponse(intercept=100, awareness=1),
        mileage_opening=MileageState(AT, {}),
    )
    first = engine.step({"A": RENT})
    second = engine.step({"A": RENT})
    assert (
        first.reward.seoul.detour_minutes
        == first.reward.by_center["east"].detour_minutes
        == 1
    )
    assert first.reward.seoul.approved_points == 0
    assert second.reward.by_center["east"].detour_minutes == 0.25
    assert second.reward.by_center["west"].approved_points == 100
    assert engine.step().reward.seoul.detour_minutes == 0


def test_failed_free_retry_and_failed_truck_do_not_add_failures_or_paid_walk():
    # B의 대여 실패 후 A로 이동하는 동안 다른 이용자가 마지막 한 대를 가져간다.
    retry = replace(RIDE, trip_id="retry", origin="B", start=AT + M)
    engine = SimulationEngine(
        CITY, [retry, RIDE], return_options={"B": [ReturnOption.from_meters("A", 100)]}
    )
    engine.schedule_completion(
        TruckCompletion("bad", AT + 3 * M, TruckTask("truck", "A", pickup=2))
    )
    result = engine.step()
    assert any(e.retry for e in result.events)
    assert result.reward.seoul.failures == result.reward.seoul.abandonments == 1
    assert result.reward.by_center["east"].abandonments == 1
    assert result.reward.seoul.retry_minutes == 1.25
    assert (
        result.reward.seoul.detour_minutes == result.reward.seoul.handling_minutes == 0
    )
    assert result.reward.by_center["east"].failures == 1


def test_fixed_joint_action_protects_work_and_charges_only_completed_events():
    west = CenterState("west", 1, 3, 0, 12, 0, 0)
    city = replace(
        CITY,
        centers=(west, CITY.centers[1]),
        stations=(replace(A, inventory=4), replace(B, inventory=2)),
    )
    engine = SimulationEngine(
        city,
        [replace(RIDE, origin="B", destination="A", end=AT + 7 * M)],
        operating_ranges=lambda _: {"A": InventoryRange(5, 10, 15)},
        mileage_opening=MileageState(AT, {}),
    )
    decision = engine.plan(
        {"A": StationAction(Mileage.RETURN_100, TruckIntervention.HALF)}
    ).decision
    assert policy_goals(decision)["A"].target == 7
    work = plan_work(
        decision,
        [
            Visit("keep", "west", "A", delivery=2, started=True),
            Visit("waiting", "west", "A", delivery=2),
        ],
    ).by_center["west"][0]
    assert [v.delivery for v in work.retained] == [2, 1]
    for ident, minute, amount in [("keep", 3, 2), ("waiting", 4, 1)]:
        engine.schedule_completion(
            TruckCompletion(
                ident, AT + minute * M, TruckTask("t", "A", delivery=amount)
            )
        )
    step = engine.step()
    assert step.snapshot.by_station["A"].inventory == 8
    assert step.reward.seoul.imbalance_minutes == 3
    assert step.reward.seoul.approved_points == 100
    # 주행·작업 시간이 없는 외부 완료 사건에는 소요시간을 가정하지 않는다.
    assert step.reward.seoul.score() == pytest.approx(-0.02)


def test_unknown_inventory_and_unresolved_return_are_not_abandonments():
    unknown = replace(B, inventory=None)
    sim = SimulationEngine(
        replace(CITY, stations=(A, unknown)),
        [replace(RIDE, trip_id="no-data", origin="B"), RIDE],
    )
    report = run_day(sim, mock=False, include_stations=True)
    assert report["first_rental"]["attempts"] == 1
    assert report["first_rental"]["unknown_rate"] == 0.5
    assert report["first_return"]["attempts"] == 0
    assert report["first_return"]["failure_rate"] is None
    assert not report["station_attempts"]["B"]
    terms = report["reward"]["seoul"]
    assert terms["unknown_attempts"] == 2 and terms["held_returns"] == 1
    assert terms["failures"] == terms["abandonments"] == 0
    assert terms["empty_coverage_minutes"] == 1440
    assert report["balance_error"] == 0

    full = replace(B, inventory=B.capacity)
    result = SimulationEngine(replace(CITY, stations=(A, full)), [RIDE]).step()
    assert result.reward.seoul.failures == result.reward.seoul.held_returns == 1
    assert not result.reward.seoul.abandonments


@pytest.mark.parametrize(
    ("region", "stock", "expected"),
    [
        ("seoul", 39, 0),
        ("seoul", 40, 10),
        ("seoul", 50, 10),
        ("daejeon", 10, 0),
        ("daejeon", 20, 10),
    ],
)
def test_actual_exposure_does_not_require_forecasts(region, stock, expected):
    city = replace(
        CITY,
        stations=(
            replace(A, inventory=stock),
            B,
            replace(B, station_no="no-racks", capacity=0),
            replace(B, station_no="closed", operating=False),
        ),
    )
    sim = SimulationEngine(city, [], response=CitizenResponse(region=region))
    terms = sim.step().reward.seoul
    assert terms.empty_minutes == 20 and terms.excess_minutes == expected
    assert terms.empty_coverage_minutes == 30 and terms.excess_coverage_minutes == 20
    assert terms.covered_station_minutes == 0
    assert terms.score() == pytest.approx(-0.04 - 0.0005 * expected)


def test_nine_minutes_empty_and_extra_return_walk_spans_steps():
    ride = replace(RIDE, start=AT - M, end=AT + 9 * M)
    assert (
        SimulationEngine(CITY, [], carry_in=[ride]).step().reward.seoul.empty_minutes
        == 9
    )
    sim = SimulationEngine(
        CITY,
        [],
        carry_in=[ride],
        response=CitizenResponse(intercept=100, awareness=1),
        return_options={"B": [ReturnOption.from_meters("A", 100)]},
    )
    first = sim.step({"A": RETURN}).reward
    second = sim.step().reward
    # 24초 추가 주행과 75초 보행을 원래 반납 지점에 귀속한다.
    assert first.by_center["east"].detour_minutes == 1
    assert second.by_center["east"].detour_minutes == pytest.approx(0.65)
    assert (
        first.by_center["west"].detour_minutes
        == second.by_center["west"].detour_minutes
        == 0
    )
    assert sim.step().reward.seoul.detour_minutes == 0


@pytest.mark.parametrize("succeeds", [False, True])
def test_retry_resolution_in_later_interval_only_charges_confirmed_abandonment(
    succeeds,
):
    ride = replace(RIDE, origin="B", start=AT + 9 * M, end=AT + 17 * M)
    trips = [ride]
    if not succeeds:
        trips.append(replace(RIDE, trip_id="last", start=AT + 10 * M, end=AT + 19 * M))
    sim = SimulationEngine(
        CITY, trips, return_options={"B": [ReturnOption.from_meters("A", 100)]}
    )
    first = sim.step().reward
    second = sim.step().reward
    assert first.seoul.failures == 1 and not first.seoul.abandonments
    assert not second.seoul.failures
    assert second.by_center["east"].abandonments == int(not succeeds)
    assert first.seoul.retry_minutes == 1 and second.seoul.retry_minutes == 0.25
    assert not second.seoul.detour_minutes


def test_paid_diversion_failure_and_abandonment_have_different_centers():
    # A에서 B로 유도된 사이 B의 마지막 한 대가 소진된다.
    city = replace(CITY, stations=(A, replace(B, inventory=1)))
    other = Trip("other", AT + 3 * M, AT + 12 * M, "B", "A")
    sim = SimulationEngine(
        city,
        [RIDE, other],
        return_options={"A": [ReturnOption.from_meters("B", 100)]},
        response=CitizenResponse(intercept=100, awareness=1),
    )
    reward = sim.step({"B": RENT}).reward
    assert (
        reward.by_center["east"].failures == 1
        and reward.by_center["east"].abandonments == 0
    )
    assert (
        reward.by_center["west"].failures == 0
        and reward.by_center["west"].abandonments == 1
    )
    assert reward.by_center["west"].detour_minutes == 1.25
    assert reward.seoul.failures == reward.seoul.abandonments == 1
    assert reward.seoul == RewardTerms.total(reward.by_center.values())


def test_day_preserves_unassigned_and_worst_station():
    city = NetworkSnapshot(AT, (replace(B, center_id=None),))
    engine = SimulationEngine(city, [replace(RIDE, origin="B")])
    report = run_day(engine, mock=False)["reward"]
    assert (
        report["seoul"]["failures"] == 1
        and not report["seoul"]["covered_station_minutes"]
    )
    assert report["by_center"] == [{"center_id": None, **report["seoul"]}]
    assert report["most_first_failures"] == [{"station_no": "B", "failures": 1}]


@pytest.mark.parametrize(("first", "points"), [(Demand(0, 10), 0), (Demand(1, 0), 100)])
def test_a_to_d_reuse_inputs_with_injected_predictor(first, points):
    stations = tuple(replace(s, center_id=None, inventory=2) for s in (A, B))
    data = SeoulDay(
        "2024-12",
        NetworkSnapshot(AT, stations),
        {"A": (37.5, 127), "B": (37.6, 127)},
        (replace(RIDE, end=AT + 7 * M),),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    quiet = FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO))
    # 지도학습 예측기 연결 지점에는 손계산용 고정 출력을 주입한다.
    busy = FixedDemandPredictor(StationForecast(first, ZERO, ZERO))
    runs = compare_policies(
        data, quiet, supervised=busy, centers=2, log=lambda _: None
    )["scenarios"]
    assert list(runs) == list("ABCD")
    assert [r["trucks"] for r in runs.values()] == [0, 2, 2, 2]
    assert all(
        r["initial"]["total"] == 4 and r["balance_error"] == 0 for r in runs.values()
    )
    assert all(r["steps"] == 144 for r in runs.values())
    assert runs["A"]["reward"]["seoul"] == runs["B"]["reward"]["seoul"]
    assert runs["C"]["reward"]["seoul"]["approved_points"] == 0
    assert runs["D"]["reward"]["seoul"]["approved_points"] == points
    assert runs["D"]["rule_decisions"]["eligible"] == 2 * 144
    assert runs["D"]["rule_decisions"]["fallback_rate"] == 0
    assert runs["D"]["coverage"]["range_calculations"]["selected_120m"] == 2 * 12
