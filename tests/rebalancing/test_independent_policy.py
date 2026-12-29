"""두 정책의 실행 순서·장애·예산 시각과 실제 환경 연결 검사."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    CityBudget,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
    TruckIntervention,
)
from ai_backend.rebalancing.engine import MileageLimits, SimulationEngine, Trip
from ai_backend.rebalancing.joint_policy import IndependentPolicy
from ai_backend.rebalancing.policies import NoMileage

AT = datetime(2025, 1, 6, 8, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
A = StationState("001", "C", 10, 2, True, pending_delivery=3)
B = replace(A, station_no="002", inventory=0)
CITY = NetworkSnapshot(AT, (A, B), (CenterState("C", 1),))
LIMITS = MileageLimits(city_monthly=300)


def test_independent_inputs_combined_once():
    calls = []

    def offers(view):
        assert not hasattr(view, "forecasts")
        assert not hasattr(view.stations[0], "pending_delivery")
        assert view.budget.limit == 300
        calls.append("mileage")
        return {"002": Mileage.RETURN_100}

    def truck(state):
        assert not hasattr(state, "budget")
        assert state.snapshot.by_station["001"].pending_delivery == 3
        calls.append("truck")
        return {"001": TruckIntervention.NONE}

    policy = IndependentPolicy(offers, truck)
    engine = SimulationEngine(
        CITY, [], mileage_limits=LIMITS, independent_policy=policy
    )
    plan = engine.plan()
    assert engine.plan() is plan
    assert engine.step().plan is plan
    assert calls == ["mileage", "truck"]
    assert "001" not in plan.independent.offers
    assert plan.decision.actions["001"].intervention is TruckIntervention.NONE
    assert plan.decision.actions["002"] == StationAction(Mileage.RETURN_100)
    assert engine.snapshot.at == AT + 10 * M
    reverse = replace(policy, truck_first=True)
    assert (
        reverse.evaluate(plan.decision.observation, CityBudget(300, 300))
        == plan.independent
    )
    assert calls[2:] == ["truck", "mileage"]


@pytest.mark.parametrize("truck_first", [False, True])
def test_failures_and_missing_budget(truck_first):
    def fail(_):
        raise RuntimeError("장애")

    state = SimulationEngine(CITY, []).observe()
    policy = IndependentPolicy(lambda _: {"001": Mileage.NONE}, fail, True, truck_first)
    # 소진 후에도 산정액을 남길 수 있다. 무배정과 미수신은 각각 보류한다.
    empty = CityBudget(100, 0)
    assert policy.evaluate(state, empty).offers == {"001": Mileage.NONE}
    assert policy.evaluate(state, empty).truck_error == "RuntimeError"
    assert policy.evaluate(state, None).offer_error == "budget_unavailable"
    assert policy.evaluate(state, CityBudget(0, 0)).offer_error == "unallocated"
    truck = {"002": TruckIntervention.FULL}
    bad = replace(policy, mileage=fail, truck=lambda _: truck)
    assert bad.evaluate(state, empty).interventions == truck
    assert bad.evaluate(state, empty).offer_error == "RuntimeError"
    with pytest.raises(RuntimeError):
        replace(bad, allow_partial=False).evaluate(state, empty)
    with pytest.raises(ValueError):
        replace(
            policy,
            truck=None,
            mileage=lambda _: {"unknown": Mileage.NONE},
            allow_partial=False,
        ).evaluate(state, empty)
    with pytest.raises(ValueError):
        SimulationEngine(CITY, [], policy=NoMileage(), independent_policy=policy)


@pytest.mark.parametrize("minute", [17, 18, 19])
def test_post_cutoff_approval_not_visible_until_next_window(minute):
    engine = SimulationEngine(
        CITY,
        [Trip("id", AT + 10 * M, AT + minute * M, "001", "002")],
        mileage_limits=LIMITS,
        lead_minutes=2,
    )
    assert engine.policy_budget is None
    initial = 300 - (300 * 5 // 31)  # 1월 6일 기초 원장
    assert engine.budget.remaining == initial
    engine.step()
    engine.step({"001": StationAction(Mileage.RENTAL_100)})
    assert engine.budget.remaining == initial - 100
    assert engine.policy_budget.remaining == (initial - 100 if minute < 18 else initial)
    engine.step()
    assert engine.policy_budget.remaining == initial - 100


def test_month_boundary_does_not_expose_previous_balance():
    state = replace(CITY, at=AT.replace(day=31, hour=23, minute=50))
    engine = SimulationEngine(state, [], lead_minutes=2, mileage_limits=LIMITS)
    engine.step()
    assert engine.policy_budget is None
