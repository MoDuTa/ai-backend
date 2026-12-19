"""실제 서울 원본 없이 결정 시각, 사건 우선순위와 상태 격리를 검증한다."""

import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
    TruckTask,
    Usage,
)
from ai_backend.rebalancing.engine import (
    EventKind,
    Outcome,
    ReturnLimit,
    SimulationEngine,
    Trip,
    TruckCompletion,
)

AT = datetime(2025, 6, 1, 8, tzinfo=timezone(timedelta(hours=9)))
MINUTE = timedelta(minutes=1)
CENTERS = (CenterState("west", 1, 1, 0, 2), CenterState("east", 1, 1, 0, 2))


def city(a=1, b=0, *, at=AT):
    return NetworkSnapshot(
        at,
        (
            StationState("001", "west", 3, a, True),
            StationState("002", "east", 3, b, True),
        ),
        CENTERS,
    )


def trip(key, start, end, origin="001", destination="002"):
    return Trip(key, AT + start * MINUTE, AT + end * MINUTE, origin, destination)


def test_engine_runs_without_platform_or_third_party_packages():
    src = Path(__file__).resolve().parents[2] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(src)!r})
from ai_backend.rebalancing.engine import SimulationEngine
assert not [m for m in sys.modules if m.startswith('ai_backend.')
            and m.split('.')[1] != 'rebalancing']
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True)


def test_boundary_returns_before_rerental_across_centers():
    first = trip("z", 0, 10)
    second = trip("a", 10, 20, "002", "001")
    initial = city()
    engine = SimulationEngine(initial, [second, first, first])
    step1 = engine.step()
    assert [e.event_id for e in step1.events] == ["z"]
    assert step1.snapshot.at == AT + 10 * MINUTE
    assert step1.snapshot.by_station["001"].inventory == 0
    assert step1.snapshot.by_station["002"].inventory == 0
    step2 = engine.step()
    assert [(e.kind, e.before, e.after) for e in step2.events] == [
        (EventKind.RETURN, 0, 1),
        (EventKind.RENTAL, 1, 0),
    ]
    assert step2.snapshot.by_station["002"].recent_10m == Usage(1, 1)
    assert engine.step().snapshot.by_station["001"].inventory == 1
    assert initial.by_station["001"].inventory == 1
    assert step1.snapshot.by_station["001"].inventory == 0


def test_same_instant_returns_truck_and_rentals_are_deterministic():
    instant = AT + timedelta(seconds=37)
    trips = [
        Trip("z", instant, instant + MINUTE, "002", "001"),
        Trip("b", AT, instant, "001", "002"),
        Trip("a", AT, instant, "001", "002"),
        Trip("c", instant, instant + MINUTE, "002", "001"),
    ]
    pickup = TruckCompletion("T1", instant, TruckTask("truck", "002", pickup=2))
    delivery = TruckCompletion("T2", instant, TruckTask("truck", "002", delivery=1))
    engine = SimulationEngine(city(a=2), trips)
    for item in (delivery, pickup, pickup):
        engine.schedule_completion(item)
    step = engine.step()
    assert [(e.event_id, e.after) for e in step.events if e.at == instant] == [
        ("a", 1),
        ("b", 2),
        ("T1", 0),
        ("T2", 1),
        ("c", 0),
        ("z", 0),
    ]
    assert [(e.event_id, e.outcome) for e in step.events[-2:]] == [
        ("z", Outcome.EMPTY),
        ("c", Outcome.APPLIED),
    ]
    assert step.snapshot.centers[1] == CenterState("east", 1, 2, 0, 1)
    assert step.snapshot.by_station["002"].recent_10m == Usage(1, 2)
    engine.schedule_completion(pickup)
    assert not engine.step().events


def test_zero_duration_only_returns_after_success_and_can_supply_next_rental():
    trips = [trip("b", 1, 1, "002", "001"), trip("a", 1, 1)]
    empty = SimulationEngine(city(a=0), trips).step()
    assert [e.outcome for e in empty.events] == [Outcome.EMPTY, Outcome.EMPTY]
    available = SimulationEngine(city(), trips).step()
    assert [(e.event_id, e.kind) for e in available.events] == [
        ("a", EventKind.RENTAL),
        ("a", EventKind.RETURN),
        ("b", EventKind.RENTAL),
        ("b", EventKind.RETURN),
    ]


@pytest.mark.parametrize(
    ("limit", "stock", "applied"),
    [
        (ReturnLimit.RACKS, 3, False),
        (ReturnLimit.ONE_AND_HALF, 3, True),
        (ReturnLimit.ONE_AND_HALF, 4, False),
        (ReturnLimit.DOUBLE, 5, True),
        (ReturnLimit.DOUBLE, 6, False),
        (ReturnLimit.UNLIMITED, 8, True),
    ],
)
def test_citizen_return_limit_does_not_change_racks_or_truck_space(
    limit, stock, applied
):
    sim = SimulationEngine(city(b=stock), [trip("ride", 0, 2)], return_limit=limit)
    sim.schedule_completion(
        TruckCompletion("T", AT + 3 * MINUTE, TruckTask("truck", "002", delivery=1))
    )
    assert sim.input_signature()["return_limit"] == limit.value
    result = sim.step()
    assert result.events[1].outcome is (Outcome.APPLIED if applied else Outcome.FULL)
    assert result.events[2].outcome is Outcome.FULL
    station = result.snapshot.by_station["002"]
    assert station.capacity == 3 and station.inventory == stock + int(applied)
    assert result.balance.total == 3 + stock
    assert result.balance.held == int(not applied)


@pytest.mark.parametrize(
    ("stock", "operating", "racks", "expected"),
    [
        (None, True, 3, Outcome.UNKNOWN_INVENTORY),
        (3, False, 3, Outcome.CLOSED),
        (0, True, 0, Outcome.FULL),
    ],
)
def test_unlimited_return_requires_usable_station(stock, operating, racks, expected):
    initial = city(b=stock)
    a, b = initial.stations
    network = replace(
        initial, stations=(a, replace(b, operating=operating, capacity=racks))
    )
    sim = SimulationEngine(
        network, [trip("ride", 0, 2)], return_limit=ReturnLimit.UNLIMITED
    )
    result = sim.step()
    assert result.events[-1].outcome is expected
    assert result.balance.held == 1


def test_missing_closed_and_full_are_distinct_and_failed_trips_do_not_return():
    ride = trip("one", 1, 2)
    missing = SimulationEngine(city(a=None), [ride]).step()
    assert [e.outcome for e in missing.events] == [Outcome.UNKNOWN_INVENTORY]
    assert missing.snapshot.by_station["001"].recent_10m == Usage()
    start = city()
    closed = replace(start.stations[0], operating=False)
    offline = SimulationEngine(
        replace(start, stations=(closed, start.stations[1])), [ride]
    ).step()
    assert [e.outcome for e in offline.events] == [Outcome.CLOSED]
    full = SimulationEngine(city(b=3), [ride]).step()
    assert full.events[-1].outcome is Outcome.FULL
    assert full.snapshot.by_station["002"].inventory == 3


def test_decision_once_per_boundary_and_plan_is_not_completion():
    calls = []
    action = StationAction(Mileage.RENTAL_100)

    class Predictor:
        def predict(self, snapshot, *, full_plan):
            calls.append(("predict", snapshot.at, full_plan))
            return {}

    class Policy:
        def decide(self, observation):
            calls.append(("policy", observation.snapshot.at))
            return {"001": action}

    class Dispatcher:
        def plan(self, center_id, decision):
            calls.append((center_id, decision))
            return (TruckTask("t", "002", delivery=1),) if center_id == "east" else ()

    engine = SimulationEngine(
        city(), [], predictor=Predictor(), policy=Policy(), dispatcher=Dispatcher()
    )
    observed = engine.observe()
    plan = engine.plan()
    assert observed is plan.decision.observation
    assert plan is engine.plan()
    with pytest.raises(ValueError, match="행동"):
        engine.step({})
    step = engine.step()
    assert step.plan is plan
    assert calls == [
        ("predict", AT, True),
        ("policy", AT),
        ("east", plan.decision),
        ("west", plan.decision),
    ]
    assert step.snapshot.by_station["002"].inventory == 0
    assert step.snapshot.at == AT + 10 * MINUTE
    calls.clear()
    engine.step({})
    assert calls[0] == ("predict", AT + 10 * MINUTE, False)
    assert all(item[0] != "policy" for item in calls)


def test_midnight_boundary():
    start = AT.replace(hour=23, minute=50)
    midnight = start + 10 * MINUTE
    engine = SimulationEngine(
        city(at=start), [Trip("x", start, midnight, "001", "002")]
    )
    assert engine.step().snapshot.by_station["002"].inventory == 0
    after = engine.step()
    assert after.events[0].at == midnight
    assert after.snapshot.by_station["002"].inventory == 1


def test_full_plans_follow_kst_clock_over_a_day():
    calls = []

    class Predictor:
        def predict(self, snapshot, *, full_plan):
            calls.append((snapshot.at, full_plan))
            return {}

    engine = SimulationEngine(city(at=AT + 10 * MINUTE), [], predictor=Predictor())
    for _ in range(144):
        engine.step()
    assert engine.snapshot.at == AT + 10 * MINUTE + timedelta(days=1)
    assert len(calls) == 144
    assert [at for at, full in calls if full] == [
        AT + timedelta(hours=2 * n) for n in range(1, 13)
    ]


def test_over_capacity_station_only_allows_removal():
    engine = SimulationEngine(city(a=5), [])
    engine.schedule_completion(
        TruckCompletion("a", AT, TruckTask("t", "001", delivery=1))
    )
    engine.schedule_completion(
        TruckCompletion("b", AT, TruckTask("t", "001", pickup=1))
    )
    result = engine.step()
    assert [e.outcome for e in result.events] == [Outcome.FULL, Outcome.APPLIED]
    assert result.snapshot.by_station["001"].inventory == 4
    assert result.snapshot.centers[0].bikes_on_trucks == 2


def test_conflicting_ids_and_invalid_inputs_rejected_before_execution():
    ride = trip("one", 0, 3)
    with pytest.raises(ValueError, match="같은 ID"):
        SimulationEngine(city(), [ride, replace(ride, end=AT)])
    with pytest.raises(ValueError, match="이전"):
        SimulationEngine(city(), [trip("old", -1, 2)])
    with pytest.raises(ValueError, match="미등록"):
        SimulationEngine(city(), [trip("x", 0, 1, destination="003")])
    with pytest.raises(ValueError, match="반납"):
        trip("x", 1, 0)
    with pytest.raises(ValueError, match="한국 시간"):
        replace(ride, end=AT.replace(tzinfo=None))
    job = TruckCompletion("t", AT + 10 * MINUTE, TruckTask("t1", "001", delivery=1))
    engine = SimulationEngine(city(), [])
    engine.schedule_completion(job)
    with pytest.raises(ValueError, match="같은 ID"):
        engine.schedule_completion(replace(job, at=AT))
    assert not engine.step().events
    with pytest.raises(ValueError, match="이미 처리"):
        engine.schedule_completion(replace(job, completion_id="late", at=AT))
    assert engine.step().snapshot.by_station["001"].inventory == 2


@pytest.mark.parametrize(
    ("task", "reason"),
    [
        (TruckTask("t", "001", pickup=2), Outcome.INSUFFICIENT_STOCK),
        (TruckTask("t", "001", delivery=2), Outcome.INSUFFICIENT_LOAD),
        (TruckTask("t", "001", pickup=3), Outcome.INSUFFICIENT_SPACE),
    ],
)
def test_infeasible_transfer_does_not_partially_change_stock(task, reason):
    initial = city(a=3 if reason is Outcome.INSUFFICIENT_SPACE else 1)
    engine = SimulationEngine(initial, [])
    engine.schedule_completion(TruckCompletion("job", AT, task))
    result = engine.step()
    assert result.events[0].outcome is reason
    assert result.snapshot.centers == initial.centers
    assert (
        result.snapshot.by_station["001"].inventory
        == initial.by_station["001"].inventory
    )


def test_reject_cross_center_dispatch_before_processing_trips():
    class Dispatcher:
        def plan(self, center_id, decision):
            return (TruckTask("t", "001", pickup=1),)

    initial = city()
    engine = SimulationEngine(initial, [trip("a", 0, 1)], dispatcher=Dispatcher())
    with pytest.raises(ValueError, match="관할"):
        engine.step()
    assert engine.snapshot is initial
