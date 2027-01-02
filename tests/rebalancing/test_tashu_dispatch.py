"""외삼동 모의 편성, 휴게·인계, 정기·긴급 회차와 잔량 보호."""

import json
from dataclasses import asdict, replace
from datetime import timedelta

import pytest
from test_shifts import DAY, HOME, MIN, build
from test_tashu_operating_day import FIRST, FIXED, SPEC, limits, make
from test_truck_policy import encode, state

from ai_backend.rebalancing.contracts import CenterState
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.goals import Need
from ai_backend.rebalancing.fieldops.planning import StationWork, Visit
from ai_backend.rebalancing.fieldops.routing import Truck, candidates, within_shift
from ai_backend.rebalancing.fieldops.routing_settings import (
    TASHU_DISPATCH,
    DispatchSettings,
)
from ai_backend.rebalancing.fieldops.shifts import tashu_schedule
from ai_backend.rebalancing.fieldops.snapshot import DispatchInput
from ai_backend.rebalancing.fieldops.supply import FleetPlan
from ai_backend.rebalancing.joint_policy import IndependentPolicy
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.regions import TASHU_DEPOT, TASHU_GATE
from ai_backend.rebalancing.resource_scenario import (
    ResourceScenario,
    TashuResources,
    comparison_scenarios,
)
from ai_backend.ui.rl_dispatch import _daily_rounds

SCHEDULE = tashu_schedule()
IDS = [f"T{i:02}" for i in range(11)]


def regional(raw=None, **kwargs):
    return routed_engine(
        raw or make(),
        FIXED,
        operating_day=SPEC,
        experiment=Experiment(lead_minutes=2),
        mileage_limits=limits(FIRST),
        **kwargs,
    )


@pytest.mark.parametrize(
    "name,count,peak", [("TRK-01", 2, 4), ("TRK-02", 4, 8), ("TRK-03", 6, 11)]
)
def test_gate_and_overlapping_rosters(name, count, peak):
    raw = make()
    a, b = raw.initial.stations
    raw = replace(
        raw,
        initial=replace(
            raw.initial, stations=(replace(a, capacity=4), replace(b, capacity=18))
        ),
    )
    plan = FleetPlan.tashu(raw, name)
    engine, fleet = regional(raw, fleet_plan=plan)
    assert fleet.depots == {"ST1220": (36.402205, 127.309734)}
    assert plan.station_centers == (("A", "ST1220"), ("B", "ST1220"))
    assert len(fleet.trucks) == 11
    assert all(
        t.position == TASHU_GATE and t.space == 15 for t in fleet.trucks.values()
    )
    assert fleet.settings == TASHU_DISPATCH.routing and fleet.cadence == "R1"
    schedule = fleet.schedule
    assert (schedule.teams, schedule.drivers_per_team) == (3, 7)
    morning = schedule.roster(DAY.replace(hour=7), IDS)
    both = schedule.roster(DAY.replace(hour=15), IDS)
    night = schedule.roster(DAY.replace(hour=16), IDS)
    assert len(morning) == len(night) == count
    assert len(both) == peak and morning.items() <= both.items()
    assert set(both) == set(morning) | set(night)
    assert len(schedule.roster(DAY.replace(hour=15), IDS[:1])) == 1
    assert not schedule.roster(DAY.replace(hour=15), [])
    assert schedule.roster(DAY.replace(hour=23, minute=50), IDS) == night
    assert schedule.roster(DAY + timedelta(days=1), IDS) == night
    assert set(night.values()) == {DAY + 1500 * MIN}
    assert not schedule.roster(DAY + 1500 * MIN, IDS)
    assert not replace(
        schedule, afternoon=replace(schedule.afternoon, drivers=0)
    ).roster(DAY.replace(hour=17), IDS)
    scenario = TashuResources("daejeon", tashu_roster=name)
    assert ResourceScenario.restore("daejeon", asdict(scenario)) == scenario
    assert all(
        c.tashu_roster == name
        for c in comparison_scenarios(scenario, "sensitivity", operating=True)
    )
    sig = json.loads(json.dumps(engine.input_signature()))
    assert scenario.verify(str(FIRST.date()), sig) == peak
    from ai_backend.rebalancing.fieldops.supply import verify_tashu_routes

    routes = sig["routes"]
    assert (
        verify_tashu_routes(dict(routes, cadence="R5"), str(FIRST.date())).name == name
    )
    with pytest.raises(ValueError, match="배차"):
        verify_tashu_routes(
            dict(routes, cadence="R5"), str(FIRST.date()), calibration=True
        )
    with pytest.raises(ValueError, match="배차"):
        verify_tashu_routes(
            dict(routes, routing=DispatchSettings().routing.input_signature()),
            str(FIRST.date()),
        )
    sig["routes"]["schedule"]["gate"][0] = 37
    with pytest.raises(ValueError, match="외삼동"):
        scenario.verify(str(FIRST.date()), sig)


def test_reject_mixed_fleet_and_legacy_dispatch():
    old = FleetPlan.daejeon(make())
    assert old.owned == {"mock-1": 1} and not old.schedules
    with pytest.raises(ValueError):
        regional(fleet_plan=old)
    with pytest.raises(ValueError):
        regional(dispatch=DispatchSettings())
    with pytest.raises(ValueError):
        FleetPlan.tashu(make(), "TRK-04")
    with pytest.raises(ValueError):
        FleetPlan.tashu(replace(make(), locations={"A": HOME}))
    with pytest.raises(ValueError):
        replace(FleetPlan.tashu(make()), depots=((TASHU_DEPOT, HOME),))
    with pytest.raises(ValueError):
        replace(FleetPlan.tashu(make()), daejeon_trucks=12)
    _, fleet = regional(dispatch=DispatchSettings("R02"), policy=ForecastMileage())
    assert fleet.settings.split_mode == "adaptive"
    assert "tashu_roster" not in asdict(ResourceScenario("daejeon"))


@pytest.mark.parametrize(
    "cadence,expected", [("R1", 96), ("R2", 32), ("R3", 16), ("R4", 8), ("R5", 8)]
)
def test_144_steps_have_a_single_07_round_and_no_break_rounds(cadence, expected):
    engine, fleet = build(DAY + 60 * MIN, schedule=SCHEDULE, cadence=cadence, stock=15)
    history = engine.track_dispatch()
    for _ in range(144):
        engine.step()
    assert engine.snapshot.at == DAY + 1500 * MIN
    assert fleet.shift_report()["active_steps"] == 96
    times = [r.at for r in fleet.reports]
    assert len(set(times)) == len(times) == len(history.records) == expected
    assert _daily_rounds("daejeon", fleet.cadence, True) == expected
    assert fleet.dispatch_rounds["scheduled"] == expected
    assert fleet.dispatch_rounds.total() == 96
    assert times[0] == DAY + 420 * MIN
    assert [t.hour for t in times if t.hour % 2 == 0 and not t.minute] == [
        8,
        10,
        14,
        16,
        20,
        22,
        0,
    ]
    assert [
        t.hour for t, r in zip(times, history.records, strict=True) if r["full"]
    ] == [7, 8, 10, 14, 16, 20, 22, 0]


def test_cutoff_roster_and_no_extra_t_on_emergency_rounds():
    calls = []
    policy = IndependentPolicy(
        lambda view: {}, lambda obs: calls.append(obs.snapshot.at) or {}
    )
    sim, fleet = regional(
        dispatch=DispatchSettings("T08", "R5"), independent_policy=policy
    )
    for _ in range(144):
        observation = sim.observe()
        if observation.snapshot.at.hour == 7 and not observation.snapshot.at.minute:
            assert observation.dispatch_open and observation.dispatch_due
            assert observation.rostered_trucks == {"ST1220": 4}
            assert observation.snapshot.centers[0].active_trucks == 0
            assert sim.snapshot.centers[0].active_trucks == 11
            assert not sim.full_plan
        sim.step()
    assert [t.hour for t in calls] == [8, 10, 14, 16, 20, 22, 0]
    assert fleet.dispatch_rounds["scheduled"] == 8
    assert all(t.minute == 0 for t in calls)


def test_t_delegates_zero_working_even_if_four_rostered():
    obs = replace(
        state(),
        region="daejeon",
        tashu_operating=True,
        dispatch_open=True,
        rostered_trucks={"c": 4},
    )
    cutoff = replace(obs.snapshot, centers=(CenterState("c", 0, 0, 0, 0),))
    assert encode(replace(obs, snapshot=cutoff)).truck_delegate.tolist() == [True]
    assert encode(obs).truck_delegate.tolist() == [False]


@pytest.mark.parametrize("hour", [1, 6, 12, 18])
@pytest.mark.parametrize("cadence", ["R1", "R5"])
def test_closed_even_for_emergency(hour, cadence):
    sim, fleet = build(
        DAY.replace(hour=hour, minute=10), stock=100, cadence=cadence, schedule=SCHEDULE
    )
    assert not sim.step().new_assignments and not fleet.reports


@pytest.mark.parametrize(
    "stock,load,expected",
    [(0, 5, True), (0, 0, False), (99, 0, False), (100, 0, True), (100, 15, False)],
)
def test_r5_between_rounds(stock, load, expected):
    truck = Truck("T", "C", HOME, normal=load)
    sim, fleet = build(
        DAY.replace(hour=9, minute=10),
        stock=stock,
        truck=truck,
        cadence="R5",
        schedule=SCHEDULE,
    )
    assert bool(sim.plan().new_assignments) == expected
    assert not fleet.dispatch_rounds["scheduled"]
    assert not any(r.at.minute == 0 for r in fleet.reports)


def test_emergency_does_not_duplicate_old_visit():
    old = Visit("old", "C", "A", pickup=2)
    truck = Truck("T", "C", HOME, route=(old,))
    sim, fleet = build(
        DAY.replace(hour=9, minute=10),
        stock=100,
        truck=truck,
        cadence="R5",
        schedule=SCHEDULE,
    )
    assert not sim.plan().new_assignments and not fleet.reports
    assert truck.route == (replace(old, imminent=True),)


@pytest.mark.parametrize("hour", [11, 17])
@pytest.mark.parametrize("distance,accepted", [(300, True), (301, False)])
def test_finish_work_by_break_without_forcing_round_trip(hour, distance, accepted):
    sim, fleet = build(
        DAY.replace(hour=hour, minute=50), distance=distance, schedule=SCHEDULE
    )
    assert bool(sim.plan().new_assignments) == accepted
    if accepted:
        sim.step()
        t = fleet.trucks["T"]
        assert t.service_left == 0
        for _ in range(6):
            assert not sim.step().new_assignments
        assert t.normal == 5 and t.position == fleet.locations["A"] and not t.returning
        assert not fleet.metrics["return_m"]


@pytest.mark.parametrize("hour", [15, 0])
@pytest.mark.parametrize("distance,accepted", [(150, True), (151, False)])
def test_ride_service_and_return_deadline(hour, distance, accepted):
    sim, fleet = build(
        DAY.replace(hour=hour, minute=50), distance=distance, schedule=SCHEDULE
    )
    assert bool(sim.plan().new_assignments) == accepted
    assert fleet.trucks["T"].duty_end == DAY.replace(hour=hour + 1)


def test_overtime_handoff_after_return_and_only_once():
    at = DAY.replace(hour=16)
    first = Visit("waiting", "C", "A", pickup=2, started=True, completed_units=1)
    t = Truck(
        "T",
        "C",
        (37.0, 127.12),
        normal=2,
        damaged=1,
        route=(first, Visit("tail", "C", "A", pickup=3)),
        service_left=30,
        duty_end=at,
    )
    sim, fleet = build(at, truck=t, distance=120, schedule=SCHEDULE)
    result = sim.step()
    assert (
        not result.new_assignments
        and t.position == HOME
        and t.normal == 4
        and not t.damaged
    )
    assert fleet.metrics["overtime_seconds"] == 210
    assert fleet.metrics["damaged_unloaded"] == 1 and not fleet.metrics["handoffs"]
    sim.step()
    sim.step()
    assert t.duty_end == DAY + 1500 * MIN and fleet.metrics["handoffs"] == 1
    assert [e.kind for e in fleet.events if e.kind in ("handoff", "depot")][:2] == [
        "depot",
        "handoff",
    ]


def test_imminent_visit_does_not_turn_into_first_qr_or_shrink():
    old = Visit("near", "C", "A", pickup=4)
    t = Truck("T", "C", HOME, route=(old,))
    sim, _ = build(
        DAY.replace(hour=10, minute=10),
        truck=t,
        stock=15,
        distance=20,
        schedule=SCHEDULE,
    )
    assert not sim.plan().new_assignments
    assert t.route == (replace(old, imminent=True),)


def test_partial_keeps_owner_and_tail_and_only_resplits_new_units():
    at = DAY.replace(hour=10, minute=10)
    prior = tuple(Visit(f"old-{i}", "C", "A", pickup=1) for i in range(4))
    trucks = [Truck("a", "C", HOME, route=prior), Truck("b", "C", HOME)]
    for t in trucks:
        t.duty_end = DAY.replace(hour=16)
        t.work_until = DAY.replace(hour=12)
    cfg = TASHU_DISPATCH.routing
    work = StationWork("B", Need("rule", pickup=13), (), (), add_pickup=13)
    fresh = candidates("C", (work,), at, trucks, cfg)
    assert [v.pickup for v in fresh] == [5, 5, 3]
    case = DispatchInput(
        "C",
        at,
        False,
        HOME,
        trucks,
        {"a": prior, "b": ()},
        fresh,
        {"A": HOME, "B": HOME},
        {"B": work.need},
        (),
        cfg,
        len(fresh),
    )
    saved = DispatchInput.loads(case.dumps())
    assert saved.trucks == trucks
    assert saved.with_strategy(DispatchSettings().routing).previous == case.previous
    routes, status = saved.plan(cfg)
    assert status == "ok"
    assert set(routes["a"][:3]) == set(prior[:3])
    assert routes["a"][3:] == prior[3:]
    assert set(routes["b"]) == set(fresh)
    assert sum(v.pickup for v in routes["b"]) == 13
    assert len({v.visit_id for r in routes.values() for v in r}) == 7

    def timeout(*args):
        raise TimeoutError

    assert saved.plan(cfg, timeout) == (case.previous, "timeout")


def test_partial_fallback_does_not_truncate_old_tail_or_exceed_7200():
    at = DAY.replace(hour=9, minute=10)
    t = Truck("a", "C", HOME, work_until=at + 170 * MIN, duty_end=at + 200 * MIN)
    cfg = replace(TASHU_DISPATCH.routing, service_seconds=600)
    prior = tuple(Visit(f"old-{i}", "C", "A", pickup=3) for i in range(4))
    extra = Visit("new", "C", "A", pickup=1)
    assert within_shift(t, prior + (extra,), at, {"A": HOME}, HOME, cfg) == prior
    case = DispatchInput(
        "C", at, False, HOME, [t], {"a": prior}, [extra], {"A": HOME}, {}, (), cfg, 1
    )
    routes, status = case.plan(cfg, lambda *args: {"a": (extra, *prior)})
    assert routes == case.previous and status == "kept_previous"


@pytest.mark.parametrize("unpaid", [False, True])
def test_t0_and_rule_mileage_do_not_call_t_between_rounds(unpaid):
    from ai_backend.rebalancing.truck_inference import _RuleWithTruck

    calls = []
    model = _RuleWithTruck(lambda o: calls.append(o.snapshot.at) or {}, unpaid)
    obs = replace(state(), region="daejeon", tashu_operating=True, dispatch_open=True)
    model.evaluate(replace(obs, dispatch_due=False))
    model.evaluate(replace(obs, dispatch_open=False))
    model.evaluate(replace(obs, rostered_trucks={"c": 0}))
    assert not calls
    model.evaluate(obs)
    assert calls == [obs.snapshot.at]


def test_midnight_keeps_same_shift_load_and_unfinished_visit():
    at = DAY.replace(hour=23, minute=50)
    sim, fleet = build(at, stock=100, distance=850, cadence="R5", schedule=SCHEDULE)
    t = fleet.trucks["T"]
    sim.step()
    first = t.route[0]
    assert t.duty_end == DAY + 1500 * MIN and t.position != HOME
    sim.step()
    assert (
        t.normal > 0
        and t.duty_end == DAY + 1500 * MIN
        and not fleet.metrics["handoffs"]
    )
    assert (
        next(e.visit_id for e in fleet.events if e.kind == "applied") == first.visit_id
    )
    assert sim.snapshot.by_station["A"].inventory + t.normal == 100


@pytest.mark.parametrize("hour", [11, 17, 0])
def test_r5_emergency_does_not_bypass_shift_or_break_deadline(hour):
    at = DAY.replace(hour=hour, minute=50)
    sim, fleet = build(at, stock=100, distance=350, cadence="R5", schedule=SCHEDULE)
    assert not sim.step().new_assignments
    assert fleet.metrics["distance_m"] == 0


def test_roster_supply_and_prior_dispatch_cannot_mix(tmp_path, monkeypatch):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.independent_run import IndependentDays
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.version import execution_version

    fixture_inputs(monkeypatch, tmp_path, "daejeon")
    split = load_registered_split("daejeon", "v002")
    day = split.comparison_days()[0]
    spec = execution_version(
        "daejeon", "development", "average", "T", split=split.identity()
    )
    assert spec["dispatch"] == "tashu-oesam-v1"
    with DayCache([day]) as store:
        args = (
            tmp_path,
            get_region("daejeon"),
            [day],
            "development",
            store,
            Experiment(lead_minutes=2),
        )
        res = TashuResources("daejeon", tashu_roster="TRK-01")
        with pytest.raises(ValueError, match="TRK"):
            IndependentDays(*args, resources=res)
        prepared = IndependentDays(*args, resources=res, date_split=split, supply=100)
        assert prepared.dispatch == TASHU_DISPATCH
        prepared.add(
            day,
            make(at=FIRST.replace(year=day.year, month=day.month, day=day.day)),
            FIXED,
        )
        sim, fleet, _ = prepared.build(day, 42, "C")
        assert fleet.schedule.name == "TRK-01"
        assert res.verify(str(day), sim.input_signature()) == 4
        assert fleet.rostered_trucks(DAY.replace(hour=15)) == {"ST1220": 4}
        with pytest.raises(ValueError, match="T08"):
            IndependentDays(
                *args, dispatch=DispatchSettings(), training=True, date_split=split
            )
