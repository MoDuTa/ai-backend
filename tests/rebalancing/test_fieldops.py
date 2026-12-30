"""FieldOps에 전달할 재고 목표와 미완료 방문 조정의 손계산 사례."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
    RangePlan,
    StationAction,
    StationState,
    TruckIntervention,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.evaluation.dispatch import MockDispatcher, schedule_visits
from ai_backend.rebalancing.fieldops import (
    Direction,
    TruckGoal,
    Visit,
    plan_work,
    policy_goals,
)

AT = datetime(2025, 2, 12, 8, tzinfo=timezone(timedelta(hours=9)))
BOUNDS = InventoryRange(5, 10, 15)
A = StationState("A", "west", 20, 2, True)
CITY = NetworkSnapshot(AT, (A,), (CenterState("west"),))
HALF = StationAction(Mileage.RETURN_100, TruckIntervention.HALF)
NONE = StationAction(Mileage.NONE, TruckIntervention.NONE)


def decide(stock=2, action=None, *, bounds=BOUNDS, at=AT, **changes):
    station = replace(A, inventory=stock, **changes)
    city = replace(CITY, at=at, stations=(station,))
    observation = PolicyInput(city, {}, {} if bounds is None else {"A": bounds})
    return PolicyDecision(observation, {} if action is None else {"A": action})


def work(decision, visits=(), **kwargs):
    return plan_work(decision, visits, **kwargs).by_center["west"][0]


def test_mock_dispatch_respects_explicit_goals_and_completion_timing():
    center = CenterState("west", 1, 8, 0, 7, 0, 0)
    city = replace(CITY, centers=(center,))
    engine = SimulationEngine(
        city,
        [],
        operating_ranges=lambda _: {"A": BOUNDS},
        dispatcher=MockDispatcher(city),
    )
    assert engine.plan({"A": NONE}).by_center["west"] == ()
    engine.step()
    (task,) = engine.plan({"A": HALF}).by_center["west"]
    assert task.delivery == 4
    assert schedule_visits(engine) == 1
    assert engine.snapshot.by_station["A"].inventory == 2
    assert engine.step().snapshot.by_station["A"].inventory == 6
    assert engine.balance.trucks == 4 and engine.balance.total == 10


def test_engine_updates_goals_per_ten_minutes_and_refreshes_full_plan_once():
    # 예측 시 2대에서 목표 6대. 시민이 실제 반납한 뒤에는 3대에서 7대로 재결정한다.
    city = replace(CITY, stations=(A, replace(A, station_no="B")))
    trip = Trip("ride", AT + timedelta(minutes=1), AT + timedelta(minutes=3), "B", "A")
    engine = SimulationEngine(city, [trip], operating_ranges=lambda _: {"A": BOUNDS})
    for i in range(13):
        decision = engine.plan({"A": HALF}).decision
        plan = plan_work(decision)
        assert plan.full_plan == (i in (0, 12))
        assert plan.period == AT + timedelta(hours=2 * (i // 12))
        assert policy_goals(decision)["A"].target == (6 if i == 0 else 7)
        assert plan.by_center["west"][0].add_delivery == 4
        assert engine.step().balance.total == 4


def test_reduced_need_uses_real_stock_and_reduces_only_unstarted_quantities():
    goals = policy_goals(decide(3, HALF))
    assert goals["A"] == TruckGoal(AT, AT, Direction.DELIVERY, 7)
    first = Visit("1", "west", "A", delivery=2, started=True)
    second = Visit("2", "west", "A", delivery=2)
    # 계획서의 4대 + 배치 잔량 4대 → 목표 7대. 남은 작업에서 정확히 1대만 뺀다.
    result = work(decide(4, pending_delivery=4), [second, first], goals=goals)
    assert result.need.delivery == 3 and result.add_delivery == 0
    assert result.retained == (first, replace(second, delivery=1))
    assert second.delivery == 2
    again = work(decide(4, pending_delivery=3), result.retained, goals=goals)
    assert again == result
    assert work(decide(6), [first, second], goals=goals).retained == (first,)


def test_target_has_direction_and_never_reverses_after_citizen_use():
    goal = {"A": TruckGoal(AT, AT, Direction.PICKUP, 15)}
    pending = Visit("1", "west", "A", pickup=2)
    result = work(decide(19), [pending], goals=goal)
    assert result.need.pickup == 4 and result.add_pickup == 2
    assert result.retained == (pending,)
    assert work(decide(14), [pending], goals=goal).cancelled == ("1",)
    assert work(decide(14), goals=goal).add_delivery == 0
    conflict = work(decide(0), goals=goal)
    assert conflict.need.source == "opposite_emergency" and not conflict.add_delivery
    assert work(decide(15, HALF)).add_pickup == 3
    assert work(decide(4, HALF)).add_delivery == 3


@pytest.mark.parametrize(
    ("stock", "delivery", "pickup"), [(2, 8, 0), (3, 0, 0), (17, 0, 0), (18, 0, 8)]
)
def test_rule_threshold_for_new_visits_only(stock, delivery, pickup):
    result = work(decide(stock))
    assert (result.add_delivery, result.add_pickup) == (delivery, pickup)


def test_existing_valid_visit_survives_small_gap_and_imminent_has_priority():
    early = Visit("early", "west", "A", delivery=4)
    near = Visit("near", "west", "A", delivery=4, imminent=True)
    result = work(decide(4), [early, near])
    assert result.retained == (near, replace(early, delivery=2))
    assert result.add_delivery == 0
    assert work(decide(5), [near]).cancelled == ("near",)
    assert work(decide(4), [near]).add_delivery == 0


def test_policy_none_differs_from_no_policy_or_expired_policy():
    visit = Visit("v", "west", "A", delivery=2)
    assert work(decide(2, NONE), [visit]).cancelled == ("v",)
    assert work(decide(2, StationAction(Mileage.NONE)), [visit]).add_delivery == 6
    for goal in (
        TruckGoal(AT - timedelta(minutes=10), AT, Direction.NONE, None),
        TruckGoal(AT, AT - timedelta(hours=2), Direction.NONE, None),
        TruckGoal(AT, AT, Direction.DELIVERY, 25),
    ):
        assert work(decide(), [visit], goals={"A": goal}).add_delivery == 6


@pytest.mark.parametrize(
    "direction, target, stock, expected",
    [
        (Direction.DELIVERY, 4, 2, (8, 0)),
        (Direction.DELIVERY, 11, 2, (8, 0)),
        (Direction.PICKUP, 9, 18, (0, 8)),
        (Direction.PICKUP, 16, 18, (0, 8)),
        (Direction.DELIVERY, 5, 4, (1, 0)),
        (Direction.DELIVERY, 10, 9, (1, 0)),
        (Direction.PICKUP, 10, 11, (0, 1)),
        (Direction.PICKUP, 15, 16, (0, 1)),
    ],
)
def test_goal_must_be_inside_directional_range(direction, target, stock, expected):
    goal = TruckGoal(AT, AT, direction, target)
    item = work(decide(stock), goals={"A": goal})
    assert (item.add_delivery, item.add_pickup) == expected
    assert item.need.source == ("policy" if sum(expected) == 1 else "rule")


def test_late_goal_expires_at_next_boundary_even_for_none():
    saved = AT + timedelta(minutes=1, seconds=15)
    goals = {"A": TruckGoal(saved, AT, Direction.NONE, None)}
    assert work(decide(), goals=goals).add_delivery == 8
    assert work(decide(), goals=goals, checked_at=saved).need.source == "policy_none"
    end = AT + timedelta(minutes=10)
    before = end - timedelta(microseconds=1)
    assert work(decide(), goals=goals, checked_at=before).need.source == "policy_none"
    assert work(decide(), goals=goals, checked_at=end).add_delivery == 8


def test_bad_target_only_falls_back_for_its_own_station_and_deducts_all_pending():
    city = replace(
        CITY,
        stations=(replace(A, pending_delivery=5), replace(A, station_no="B")),
    )
    decision = PolicyDecision(PolicyInput(city, {}, {"A": BOUNDS, "B": BOUNDS}), {})
    goals = {
        "A": TruckGoal(AT, AT, Direction.DELIVERY, 11),
        "B": TruckGoal(AT, AT, Direction.DELIVERY, 5),
    }
    visits = (
        Visit("first", "west", "A", delivery=2, started=True, completed_units=1),
        Visit("second", "west", "A", delivery=3),
    )
    a, b = plan_work(decision, visits, goals=goals).by_center["west"]
    assert (a.need.source, a.need.delivery, a.add_delivery) == ("rule", 8, 3)
    assert a.retained == visits
    assert (b.need.source, b.need.delivery, b.add_delivery) == ("policy", 3, 3)
    assigned = (*visits, Visit("new", "west", "A", delivery=a.add_delivery))
    current = replace(city, stations=(replace(A, pending_delivery=8), city.stations[1]))
    next_decision = replace(
        decision, observation=replace(decision.observation, snapshot=current)
    )
    again = plan_work(next_decision, assigned, goals=goals).by_center["west"][0]
    assert again.add_delivery == 0 and again.retained == assigned


@pytest.mark.parametrize("minutes", [30, 120])
def test_expired_range_preserves_visits_and_only_adds_repairs(minutes):
    decision = decide(0)
    expiry = AT + timedelta(minutes=minutes)
    if minutes == 30:
        plan = RangePlan(AT, expiry, minutes, 1)
        decision = replace(
            decision,
            observation=replace(decision.observation, range_plans={"A": plan}),
        )
    visit = Visit("old", "west", "A", delivery=2)
    assert (
        work(decision, [visit], checked_at=expiry - timedelta(seconds=1)).add_delivery
        == 8
    )
    item = work(decision, [visit], checked_at=expiry, damaged={"A": 2})
    assert item.need.source == "missing_range"
    assert item.retained == (visit,)
    assert (item.add_delivery, item.add_pickup, item.add_damaged) == (0, 0, 2)


def test_emergencies_override_none_and_allow_less_than_three():
    bounds = InventoryRange(1, 10, 19)
    assert work(decide(0, NONE, bounds=bounds)).add_delivery == 10
    assert work(decide(20, NONE, bounds=bounds)).add_pickup == 0
    assert work(decide(79, NONE, bounds=bounds)).add_pickup == 0
    assert work(decide(80, NONE, bounds=bounds)).add_pickup == 70
    assert work(decide(81, NONE, bounds=bounds)).add_pickup == 71
    assert work(decide(0, HALF, bounds=bounds)).add_delivery == 5
    assert work(decide(50, HALF, bounds=bounds)).add_pickup == 31


@pytest.mark.parametrize(("stock", "pickup"), [(27, 0), (28, 24)])
def test_emergency_uses_exact_rack_ratio(stock, pickup):
    result = work(decide(stock, NONE, capacity=7, bounds=InventoryRange(2, 4, 6)))
    assert result.add_pickup == pickup


def test_missing_plan_preserves_previous_and_only_adds_repairs():
    old = Visit("prev", "west", "A", delivery=2)
    result = work(decide(0, NONE, bounds=None), [old], damaged={"A": 1})
    assert result.retained == (old,) and not result.cancelled
    assert not result.add_delivery and result.add_damaged == 1


def test_direction_change_preserves_started_and_damaged_but_cancels_other_work():
    visits = [
        Visit("1", "west", "A", pickup=3),
        Visit("2", "west", "A", pickup=2, damaged=2),
    ]
    result = work(decide(), visits, damaged={"A": 3})
    assert result.cancelled == ("1",)
    assert result.retained == (replace(visits[1], pickup=0),)
    assert result.add_delivery == 8 and result.add_damaged == 1
    started = replace(visits[0], started=True)
    result = work(decide(), [started], damaged={"A": 2})
    assert (
        result.wait_for_completion
        and result.add_delivery == 0
        and result.add_damaged == 2
    )
    assert result.retained == (started,)
    assert work(decide(2, NONE), [started]).retained == (started,)


def test_missing_range_does_not_generate_truck_target_or_drop_repair():
    existing = Visit("x", "west", "A", damaged=1)
    result = work(decide(0, NONE, bounds=None), [existing], damaged={"A": 2})
    assert result.need.source == "missing_range" and result.add_delivery == 0
    assert result.add_damaged == 1 and result.retained == (existing,)
    assert work(decide(2, operating=False), [existing], damaged={"A": 2}).cancelled == (
        "x",
    )
    delivery = replace(existing, delivery=2)
    assert work(decide(None), [delivery]).retained == (delivery,)


def test_cross_center_unknown_duplicate_or_inconsistent_pending_is_rejected():
    visit = Visit("x", "west", "A", delivery=1)
    with pytest.raises(ValueError, match="중복"):
        work(decide(), [visit, visit])
    with pytest.raises(ValueError, match="센터"):
        work(decide(), [replace(visit, center_id="east")])
    with pytest.raises(ValueError, match="잔량"):
        work(decide(pending_delivery=3), [visit])
    with pytest.raises(ValueError, match="미등록"):
        work(decide(), damaged={"unknown": 1})


def test_plan_partitions_all_stations_by_center_and_reports_unmapped():
    stations = (
        replace(A, station_no="Z", center_id=None),
        replace(A, station_no="B", center_id="east"),
        A,
    )
    city = NetworkSnapshot(AT, stations, (CenterState("west"), CenterState("east")))
    decision = PolicyDecision(PolicyInput(city, {}, dict.fromkeys("ABZ", BOUNDS)), {})
    plan = plan_work(decision)
    assert plan.unassigned_stations == ("Z",)
    assert [s.station_no for s in plan.by_center["west"]] == ["A"]
    assert [s.station_no for s in plan.by_center["east"]] == ["B"]
