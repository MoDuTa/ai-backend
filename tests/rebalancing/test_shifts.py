"""P25 합성 근무표, 정규 계획과 첫 배차 분리, 교대·복귀 경계."""

from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.fieldops import Visit, vehicles
from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS, Schedule, Shift
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
from ai_backend.rebalancing.predictors import FixedDemandPredictor

DAY = datetime(2025, 7, 5, tzinfo=timezone(timedelta(hours=9)))  # 토요일
MIN = timedelta(minutes=1)
HOME = (37.0, 127.0)
SEOUL = REGIONAL_SHIFTS["seoul"]
ZERO = Demand(0, 0)


class Road(RoutingSettings):
    """경도 0.001 차이를 1m로 보고 1초에 1m를 이동한다."""

    def straight_distance(self, a, b):
        return self.distance(a, b)

    def distance(self, a, b):
        return round(abs(a[1] - b[1]) * 1000)


def build(
    at,
    *,
    distance=0,
    truck=None,
    midpoint=False,
    predictor=None,
    trips=(),
    stock=20,
    schedule=SEOUL,
):
    truck = truck or Truck("T", "C", HOME)
    station = StationState("A", "C", 25, stock, True)
    center = CenterState("C", 1, truck.normal, truck.damaged, truck.space)
    fleet = VehicleFleet(
        [truck],
        {"C": HOME},
        {"A": (37.0, 127 + distance / 1000)},
        Road(
            speed_kmh=3.6,
            service_seconds=60,
            protect_m=50,
            full_ms=1000,
            partial_ms=1000,
        ),
        schedule=schedule,
    )
    engine = SimulationEngine(
        NetworkSnapshot(at, (station,), (center,)),
        trips,
        vehicles=fleet,
        midpoint_dispatch=midpoint,
        predictor=predictor,
        operating_ranges=None
        if predictor
        else lambda _: {"A": InventoryRange(2, 15, 15)},
    )
    return engine, fleet


def test_shift_supply_never_counts_a_vehicle_twice():
    shifts = Schedule("sample", Shift(7, 16, 7), Shift(13, 22, 7))
    for size, expected in [(10, [0, 7, 10, 7, 0]), (1, [0, 1, 1, 1, 0])]:
        ids = [str(i) for i in range(size)]
        rosters = [shifts.roster(DAY.replace(hour=h), ids) for h in (6, 7, 13, 16, 22)]
        assert list(map(len, rosters)) == expected
        assert rosters[2]["0"].hour == 16
        assert rosters[3][ids[-1]].hour == 22
    with pytest.raises(ValueError):
        Shift(16, 7)
    with pytest.raises(ValueError):
        Shift(13, 22, -1)


@pytest.mark.parametrize("missing", [False, True])
def test_opening_reuses_06_plan_or_recovers_once_and_keeps_08(missing):
    calls = []

    class Forecast(FixedDemandPredictor):
        def predict(self, snapshot, *, full_plan):
            if full_plan:
                calls.append(snapshot.at.hour)
            if missing and snapshot.at.hour == 6:
                return {}
            return super().predict(snapshot, full_plan=full_plan)

    engine, fleet = build(
        DAY.replace(hour=6),
        predictor=Forecast(StationForecast(ZERO, ZERO, ZERO)),
        stock=63,
    )
    history = engine.track_dispatch()
    for _ in range(6):
        assert not engine.step().new_assignments
    assert not fleet.reports
    assert engine.full_plan is missing
    plan = engine.plan()
    assert engine.full_plan is missing
    current = plan.decision.observation.range_plans["A"]
    assert current.calculated_at.hour == (7 if missing else 6)
    assert current.expires_at == DAY.replace(hour=8)
    assert engine.plan() is plan and plan.new_assignments
    assert len(history.records) == 1 and history.records[0]["full"]
    for _ in range(7):
        engine.step()
    assert calls == ([6, 7, 8] if missing else [6, 8])


@pytest.mark.parametrize("hour", [0, 6, 22, 23])
def test_overnight_emergency_and_midpoint_stop_but_mileage_continues(hour, monkeypatch):
    at = DAY.replace(hour=hour)
    trip = Trip("ride", at + MIN, at + 7 * MIN, "A", "A")
    engine, fleet = build(at, trips=[trip], midpoint=True, stock=25)
    monkeypatch.setattr(vehicles, "solve", lambda *args: pytest.fail("야간 신규 배차"))
    result = engine.step({"A": StationAction(Mileage.RENTAL_200)})
    assert result.approved_points == 200
    assert not result.new_assignments and result.midpoint_plan is None
    assert not fleet.reports and fleet.shift_report()["inactive_steps"] == 1
    assert engine.snapshot.by_station["A"].inventory == 25


@pytest.mark.parametrize("hour", [15, 21])
@pytest.mark.parametrize("distance, allowed", [(750, True), (780, False)])
def test_route_includes_service_and_return_deadline(hour, distance, allowed):
    # 왕복 25분 + 작업 5분이면 허용한다. 왕복만 1분 늘면 종료 후 도착한다.
    engine, fleet = build(DAY.replace(hour=hour, minute=30), distance=distance)
    plan = engine.plan()
    assert bool(plan.new_assignments) is allowed
    assert fleet.trucks["T"].duty_end.hour == hour + 1
    assert fleet.reports[0].unassigned == (0 if allowed else 5)


@pytest.mark.parametrize("hour", [16, 22])
@pytest.mark.parametrize("started", [True, False])
def test_protected_visit_finishes_then_returns_with_load_and_overtime(hour, started):
    at = DAY.replace(hour=hour)
    first = Visit("old", "C", "A", pickup=2, started=started)
    tail = Visit("later", "C", "A", pickup=3)
    truck = Truck(
        "T",
        "C",
        (37.0, 127.12 if started else 127.08),
        normal=3,
        route=(first, tail),
        service_left=30 if started else None,
        duty_end=at,
    )
    engine, fleet = build(at, truck=truck, distance=120, midpoint=hour == 22)
    result = engine.step()
    assert not result.new_assignments and len(result.completed_tasks) == 2
    assert truck.position == HOME and truck.normal == 5 and not truck.route
    if hour == 22:
        (check,) = result.dispatch_checks
        assert check.retained_quantity == 2 and check.cancelled_quantity == 3
        assert (
            "off_shift" in check.override_reason
            and "shift_hold" in check.override_reason
        )
    assert engine.snapshot.by_station["A"].inventory == 18
    assert fleet.metrics["return_m"] == 120
    assert fleet.metrics["overtime_seconds"] == (210 if started else 280)
    assert result.reward.seoul.distance_km == pytest.approx(
        (120 if started else 160) / 1000
    )


def test_afternoon_driver_waits_for_return_then_can_take_next_midpoint():
    at = DAY.replace(hour=16)
    visit = Visit("old", "C", "A", pickup=2, started=True)
    truck = Truck(
        "T", "C", (37.0, 127.12), route=(visit,), service_left=30, duty_end=at
    )
    engine, fleet = build(at, truck=truck, distance=120, midpoint=True)
    step = engine.step()
    assert not step.plan.new_assignments
    assert step.midpoint_plan.new_assignments[0].pickup == 3
    assert truck.duty_end.hour == 22
    assert fleet.metrics["overtime_seconds"] == 210
    assert [e.at for e in fleet.events if e.kind == "handoff"] == [at + 5 * MIN]


def test_13_adds_second_driver_without_moving_old_visits():
    at = DAY.replace(hour=13)
    old = Visit("previous", "C", "A", pickup=2)
    trucks = [
        Truck("1", "C", HOME, route=(old,), duty_end=at.replace(hour=16)),
        Truck("2", "C", HOME),
    ]
    fleet = VehicleFleet(
        trucks,
        {"C": HOME},
        {"A": HOME},
        schedule=Schedule("sample", Shift(7, 16, 1), Shift(13, 22, 1)),
    )
    snapshot = NetworkSnapshot(
        at, (StationState("A", "C", 25, 20, True),), (CenterState("C", 2, 0, 0, 30),)
    )
    engine = SimulationEngine(
        snapshot,
        [],
        vehicles=fleet,
        operating_ranges=lambda _: {"A": InventoryRange(2, 15, 15)},
    )
    history = engine.track_dispatch()
    plan = engine.plan()
    assert [t.duty_end.hour for t in trucks] == [16, 22]
    assert trucks[0].route[0].visit_id == "previous"
    assert [(t.truck_id, t.pickup) for t in plan.new_assignments] == [("2", 3)]
    assert len(history.records) == 1 and not history.records[0]["full"]
    assert engine.step().snapshot.by_station["A"].inventory == 15


def test_timeout_cannot_reinstate_route_that_misses_deadline(monkeypatch):
    at = DAY.replace(hour=21, minute=50)
    truck = Truck("T", "C", HOME, route=(Visit("far", "C", "A", pickup=5),))
    engine, fleet = build(at, truck=truck, distance=500)

    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(vehicles, "solve", timeout)
    assert not engine.plan().by_center["C"]
    assert fleet.reports[0].status == "timeout" and fleet.reports[0].unassigned == 5


def test_overtime_on_one_vehicle_does_not_block_the_rest_of_the_center():
    at = DAY.replace(hour=21, minute=50)
    visit = Visit("protected", "C", "A", pickup=2, started=True)
    trucks = [
        Truck("1", "C", HOME, route=(visit,), service_left=600),
        Truck("2", "C", HOME),
    ]
    fleet = VehicleFleet(trucks, {"C": HOME}, {"A": HOME}, schedule=SEOUL)
    snapshot = NetworkSnapshot(
        at, (StationState("A", "C", 25, 20, True),), (CenterState("C", 2, 0, 0, 30),)
    )
    engine = SimulationEngine(
        snapshot,
        [],
        vehicles=fleet,
        operating_ranges=lambda _: {"A": InventoryRange(2, 15, 15)},
    )
    before = engine.step()
    assert [(t.truck_id, t.pickup) for t in before.new_assignments] == [("2", 3)]
    after = engine.step()
    assert not after.new_assignments
    assert after.snapshot.by_station["A"].inventory == 15
    assert before.reward.seoul.handling_minutes == 13
    assert after.reward.seoul.handling_minutes == 1
    assert fleet.metrics["overtime_seconds"] == 60 and fleet.reports[0].kept_previous


def test_restore_replays_only_daytime_and_keeps_the_same_first_dispatch(monkeypatch):
    at = DAY.replace(hour=6, minute=50)
    original, fleet = build(at, midpoint=True)
    history = original.track_dispatch()
    original.step()
    original.step()
    assert [r["full"] for r in history.records] == [True, False]
    monkeypatch.setattr(vehicles, "solve", lambda *args: pytest.fail("복원 중 재탐색"))
    restored, replay = build(at, midpoint=True)
    records = restored.track_dispatch()
    with records.replay(history.records):
        restored.step()
        restored.step()
    assert restored.snapshot == original.snapshot
    assert (
        replay.events == fleet.events and replay.shift_report() == fleet.shift_report()
    )


def test_handoff_preserves_loaded_bikes_and_vehicle_identity():
    engine, fleet = build(DAY.replace(hour=15, minute=50), stock=20)
    engine.step()
    assert fleet.trucks["T"].normal == 5
    engine.step()
    assert fleet.trucks["T"].normal == 5
    assert fleet.trucks["T"].duty_end.hour == 22
    assert [(e.truck_id, e.normal) for e in fleet.events if e.kind == "handoff"] == [
        ("T", 5)
    ]
