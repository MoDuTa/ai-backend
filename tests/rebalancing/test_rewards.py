"""정책 경계, 사건 사이의 비용과 서울·센터 합계 검증."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.seoul import SeoulDay
from ai_backend.rebalancing.contracts import (
    CenterState,
    CityBudget,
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
def test_return_at_midnight_is_charged_to_original_center_once(seconds):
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
    report = run_day(engine, mock=False, on_step=steps.append, include_stations=True)
    pending = int(seconds == 24)  # 100m 주행에 24초. 자정 도착은 다음 날 처리한다.
    assert report["first_return"]["attempts"] == 1
    assert report["first_return"]["failures"] == pending
    assert report["citizens"]["return"]["pending"] == pending
    assert report["citizens"]["return"]["completed"] == 1 - pending
    assert report["station_attempts"]["B"]["return_failed"] == pending
    assert steps[-1].reward.by_center["east"].failures == pending
    assert steps[-1].reward.by_center["west"].failures == 0
    assert steps[-1].reward.seoul.failures == pending
    assert report["balance_error"] == 0
    following = run_day(engine, mock=False)
    assert following["first_return"]["attempts"] == 0
    assert following["citizens"]["return"]["completed"] == pending
    assert following["mileage"]["approved_points"] == 100 * pending
    assert following["reward"]["seoul"]["failures"] == 0
    assert following["balance_error"] == 0


def test_reward_example_and_sensitivity():
    terms = RewardTerms(1, 10, 200, 2, 4)
    assert terms.score() == pytest.approx(-6.8)
    assert terms.score(include_imbalance=False) == pytest.approx(-5.8)
    assert terms.score(cost_scale=0.5) == pytest.approx(-6.4)
    assert terms.score(cost_scale=2) == pytest.approx(-7.6)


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


@pytest.mark.parametrize(
    "remaining,expected",
    [(99, Mileage.NONE), (150, Mileage.RETURN_100), (200, Mileage.RETURN_200)],
)
def test_rule_uses_affordable_offer_for_depletion(remaining, expected):
    obs = SimulationEngine(
        CITY,
        [],
        predictor=FixedDemandPredictor(StationForecast(Demand(5, 0), ZERO, ZERO)),
    ).observe()
    assert obs.projections["A"].after_30m == -4
    limited = replace(obs, budget=CityBudget(200, remaining))
    assert ForecastMileage().decide(limited)["A"] == StationAction(expected)


def test_cross_center_charges_each_station_until_actual_event_time():
    engine = SimulationEngine(
        CITY,
        [RIDE],
        operating_ranges=lambda _: {"A": BOUNDS, "B": BOUNDS},
        mileage_opening=MileageState(AT, {}),
    )
    reward = engine.step({"A": RENT, "B": RETURN}).reward
    assert reward.by_center["west"] == RewardTerms(0, 8, 100, 0, 0, 10)
    assert reward.by_center["east"] == RewardTerms(0, 6, 100, 0, 0, 10)
    assert reward.seoul == RewardTerms(0, 14, 200, 0, 0, 20)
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
    assert result.reward.seoul == RewardTerms(failures=1)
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
        [replace(RIDE, origin="B", destination="A")],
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
    assert step.reward.seoul == RewardTerms(0, 3, 100, 0, 0, 10)
    assert step.reward.seoul.score() == pytest.approx(-0.4)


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
        (RIDE,),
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
