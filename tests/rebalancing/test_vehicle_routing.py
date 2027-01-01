"""FieldOps 연동 설계서 v2.4의 T01~T06과 실제 차량 사건의 제약."""

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import pytest
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    PolicyDecision,
    StationAction,
    StationState,
    TruckIntervention,
)
from ai_backend.rebalancing.engine import Outcome, SimulationEngine, Trip
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.fleet import routed_day, routed_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops import (
    Direction,
    TruckGoal,
    Visit,
    plan_work,
    vehicles,
)
from ai_backend.rebalancing.fieldops.routing import (
    RoutingFailure,
    RoutingSettings,
    Truck,
    search_parameters,
)
from ai_backend.rebalancing.fieldops.routing_settings import (
    DispatchSettings,
    routing_settings,
)
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
from ai_backend.rebalancing.fieldops.workload import TruckWork

AT = datetime(2025, 2, 12, 8, tzinfo=timezone(timedelta(hours=9)))
BASE = (37.5, 127.0)
BOUNDS = InventoryRange(5, 10, 15)
NONE = StationAction(Mileage.NONE, TruckIntervention.NONE)
HALF = StationAction(Mileage.NONE, TruckIntervention.HALF)
A = StationState("101", "C01", 25, 2, True)
B = replace(A, station_no="102", inventory=20)


def setup(
    stations=(A,),
    normal=8,
    damaged=0,
    locations=None,
    trips=(),
    ranges=None,
    **settings,
):
    truck = Truck("T", "C01", BASE, normal, damaged)
    center = CenterState("C01", 1, normal, damaged, truck.space, 0, 0)
    initial = NetworkSnapshot(AT, stations, (center,))
    fleet = VehicleFleet(
        [truck],
        {"C01": BASE},
        locations if locations is not None else {s.station_no: BASE for s in stations},
        RoutingSettings(**settings),
    )
    engine = SimulationEngine(
        initial,
        trips,
        vehicles=fleet,
        operating_ranges=lambda _: ranges or dict.fromkeys(initial.by_station, BOUNDS),
    )
    return engine, fleet, truck


@pytest.mark.parametrize(
    "preset, initial, improvement, full_ms, partial_ms, solutions, candidates",
    [
        ("R01", "PATH_CHEAPEST_ARC", "GUIDED_LOCAL_SEARCH", 10000, 10000, None, None),
        ("R02", "PARALLEL_CHEAPEST_INSERTION", "GREEDY_DESCENT", 100, 50, 5, 36),
        ("R03", "PARALLEL_CHEAPEST_INSERTION", "GREEDY_DESCENT", 300, 100, 5, 36),
        (
            "R04",
            "PARALLEL_CHEAPEST_INSERTION",
            "GUIDED_LOCAL_SEARCH",
            500,
            100,
            None,
            36,
        ),
    ],
)
def test_routing_preset_solver_parameters(
    preset, initial, improvement, full_ms, partial_ms, solutions, candidates
):
    settings = routing_settings(preset)
    assert settings.candidate_limit == candidates
    for full, limit in ((True, full_ms), (False, partial_ms)):
        params = search_parameters(settings, full=full)
        assert params.time_limit.ToMilliseconds() == limit
        assert params.first_solution_strategy == getattr(
            routing_enums_pb2.FirstSolutionStrategy, initial
        )
        assert params.local_search_metaheuristic == getattr(
            routing_enums_pb2.LocalSearchMetaheuristic, improvement
        )
        expected = (
            pywrapcp.DefaultRoutingSearchParameters().solution_limit
            if solutions is None
            else solutions
        )
        assert params.solution_limit == expected


@pytest.mark.parametrize(
    "invalid",
    [
        {"solution_limit": 0},
        {"candidate_limit": False},
        {"partial_candidate_limit": 0},
        {"first_solution_strategy": "unknown"},
        {"local_search_metaheuristic": "unknown"},
        {"previous_visit_penalty": -1},
    ],
)
def test_invalid_search_settings_rejected(invalid):
    with pytest.raises(ValueError):
        RoutingSettings(**invalid)


@pytest.mark.parametrize(
    "preset, limit, ms",
    [
        ("R05", 72, 100),
        ("R06", 144, 100),
        ("R07", 288, 100),
        ("R08", None, 100),
        ("R09", 144, 200),
        ("R10", 144, 300),
        ("R11", 288, 300),
        ("R12", 288, 500),
    ],
)
def test_extended_presets_only_expand_full_rounds(preset, limit, ms):
    settings = DispatchSettings(preset, "R5").routing
    assert settings == RoutingSettings(
        candidate_limit=limit, partial_candidate_limit=36, full_ms=ms
    )
    assert settings.candidate_limit_for(True) == limit
    assert settings.candidate_limit_for(False) == 36
    assert settings.time_limit_ms(False) == 50


@pytest.mark.parametrize("full, expected", [(True, 40), (False, 36)])
def test_solver_applies_partial_candidate_cap_even_for_unlimited_full_round(
    full, expected
):
    from ai_backend.rebalancing.fieldops.snapshot import DispatchInput

    visits = [Visit(str(i), "C01", "101", pickup=1) for i in range(40)]
    settings = routing_settings("R08")
    case = DispatchInput(
        "C01",
        AT,
        full,
        BASE,
        [Truck("T", "C01", BASE)],
        {"T": ()},
        visits,
        {"101": BASE},
        {},
        (),
        settings,
    )
    stats = {}
    restored = DispatchInput.loads(case.dumps())
    restored.plan(restored.settings, stats=stats)
    assert stats["nodes"] == expected
    assert stats["excluded_units"] == len(visits) - expected


@pytest.mark.parametrize("full, cap", [(True, 432), (False, 108)])
@pytest.mark.parametrize("load", [0, 15])
def test_t08_candidate_cap_and_first_feasible_stop(full, cap, load):
    from ai_backend.rebalancing.fieldops.snapshot import DispatchInput

    # 수거 후보로 상한을 채운 뒤 만차 차량만 배치 후보 한 건을 추가한다.
    visits = [Visit(str(i), "C01", "101", pickup=5) for i in range(450)]
    visits.append(Visit("extra", "C01", "102", delivery=1))
    case = DispatchInput(
        "C01",
        AT,
        full,
        BASE,
        [Truck("T", "C01", BASE, load)],
        {"T": ()},
        visits,
        {"101": BASE, "102": (37.501, 127.0)},
        {},
        (),
        DispatchSettings("T08").routing,
    )
    stats = {}
    case.plan(case.settings, stats=stats)
    assert stats["nodes"] == cap + (1 if load == 15 else 0)
    assert stats["excluded_units"] == (450 - cap) * 5 + (0 if load == 15 else 1)


@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("preset", ["R02", "T08"])
def test_locked_pickup_cannot_start_another_truck(full, preset):
    from ai_backend.rebalancing.fieldops.routing import solve

    settings = DispatchSettings(preset, "R1").routing
    cap = settings.candidate_limit_for(full)
    # 두 빈 차량 중 T1은 A에 고정되고 B는 건너뛴 상태다. T2는 B에서만 출발할 수 있다.
    first = Truck("T1", "C01", BASE, skipped_until={"B": AT + timedelta(minutes=30)})
    locked = Visit("A", "C01", "A", pickup=5, imminent=True)
    extra = Visit("B", "C01", "B", pickup=5)
    urgent = [Visit(f"d{i}", "C01", f"s{i}", delivery=5) for i in range(cap - 1)]
    locations = {v.station_no: (37.501, 127.0) for v in urgent + [locked]}
    locations["B"] = (37.499, 127.0)
    stats = {}
    routes = solve(
        [first, Truck("T2", "C01", BASE)],
        urgent + [extra],
        {"T1": (locked,), "T2": ()},
        locations,
        BASE,
        {v.station_no for v in urgent},
        AT,
        full,
        settings,
        stats=stats,
    )
    assert stats["nodes"] == cap + 1
    assert stats["excluded_units"] == 0
    assert routes["T1"][0] == locked
    assert routes["T2"][0] == extra


def test_routing_defaults_and_preset_isolation():
    with pytest.raises(ValueError, match="프리셋"):
        routing_settings("R00")
    assert routing_settings("R02") == RoutingSettings()
    assert asdict(routing_settings("R03")) == asdict(
        RoutingSettings(full_ms=300, partial_ms=100)
    )
    # 제한이 없는 R01의 조건을 바꿔도 다음 호출에 전파되지 않는다.
    params = search_parameters(routing_settings("R01"), full=True)
    params.solution_limit = 1
    assert search_parameters(routing_settings("R01"), full=True).solution_limit != 1


@pytest.fixture
def city_day():
    at = AT.replace(hour=0)
    initial = NetworkSnapshot(
        at, (replace(A, inventory=0),), (CenterState("C01", 1, 0, 0, 15),)
    )
    return CityDay(
        basis_month="2025-01",
        initial=initial,
        locations={"101": BASE},
        trips=(
            Trip(
                "failed",
                at + timedelta(minutes=1),
                at + timedelta(minutes=2),
                "101",
                "101",
            ),
        ),
        carry_in=(),
        external=frozenset(),
        issues={},
        excluded={},
        affected_trips=0,
        missing_history_months=(),
    )


@pytest.mark.parametrize("region, threshold", [("seoul", 400), ("daejeon", 400)])
def test_routing_preset_preserves_regional_settings(city_day, region, threshold):
    data = replace(city_day, region=region)
    experiment = Experiment(speed_kmh=18, service_seconds=45)
    _, default = routed_engine(data, None, experiment=experiment)
    _, fieldops = routed_engine(data, None, experiment=experiment, routing_preset="R01")
    assert default.settings == RoutingSettings(
        speed_kmh=18, service_seconds=45, emergency_percent=threshold
    )
    assert fieldops.settings == replace(
        routing_settings("R01"),
        speed_kmh=18,
        service_seconds=45,
        emergency_percent=threshold,
    )
    legacy = asdict(fieldops.settings)
    del legacy["partial_candidate_limit"]
    assert fieldops.input_signature()["routing"] == legacy
    assert "cadence" not in default.input_signature()
    _, explicit = routed_engine(
        data, None, experiment=experiment, dispatch=DispatchSettings("R02", "R1")
    )
    assert explicit.input_signature() == default.input_signature()
    assert default.input_signature() != fieldops.input_signature()


def test_dispatch_configuration_rejects_ambiguous_or_incompatible_choices(city_day):
    with pytest.raises(ValueError):
        DispatchSettings("R1")
    with pytest.raises(ValueError):
        DispatchSettings(cadence="R01")
    with pytest.raises(ValueError):
        DispatchSettings("R02", routing_override=RoutingSettings())
    config = DispatchSettings("R06", "R4")
    for conflict in (
        {"routing_preset": "R01"},
        {"routing_override": RoutingSettings()},
        {"midpoint_dispatch": True},
    ):
        with pytest.raises(ValueError):
            routed_engine(city_day, None, dispatch=config, **conflict)
    custom = RoutingSettings(full_ms=123)
    _, legacy = routed_engine(city_day, None, routing_override=custom)
    _, fleet = routed_engine(
        city_day, None, dispatch=DispatchSettings(routing_override=custom)
    )
    assert legacy.input_signature() == fleet.input_signature()


@pytest.mark.parametrize(
    "region, scheduled, active", [("seoul", 8, 90), ("daejeon", 12, 144)]
)
def test_routed_day_uses_common_dispatch_settings(city_day, region, scheduled, active):
    data = replace(city_day, region=region)
    config = DispatchSettings("R06", "R4")
    _, fleet = routed_engine(data, None, dispatch=config)
    signature = fleet.input_signature()
    assert signature["cadence"] == "R4"
    assert signature["routing"]["partial_candidate_limit"] == 36
    report = routed_day(data, None, lambda _: None, dispatch=config)
    assert report["routing_preset"] == "R06"
    assert report["dispatch_cadence"] == "R4"
    assert report["settings"] == signature["routing"]
    assert report["dispatch_rounds"] == {
        "scheduled": scheduled,
        "keep": active - scheduled,
    }
    assert not report["balance_error"]


def test_routed_day_scores_same_failure_with_selected_weights(city_day):
    for settings, expected in [
        ({}, -4.88),
        ({"experiment": Experiment(failures=10)}, -13.88),
    ]:
        report = routed_day(city_day, None, lambda _: None, **settings)
        assert report["routing_preset"] == "R02"
        assert report["settings"] == asdict(RoutingSettings())
        reward = report["reward"]
        assert reward["seoul"]["failures"] == 1
        assert reward["seoul"]["score"] == pytest.approx(expected)


def test_midpoint_pickup_is_reported_in_step_and_day_totals():
    # 00:01에 3대가 반납돼 상한 15대를 3대 초과한다. 00:05에 목표 10대까지 8대를 수거한다.
    at = AT.replace(hour=0)
    initial = NetworkSnapshot(
        at, (replace(A, inventory=15),), (CenterState("C01", 1, 0, 0, 15),)
    )
    carry = [
        Trip(str(i), at - timedelta(minutes=1), at + timedelta(minutes=1), "101", "101")
        for i in range(3)
    ]
    fleet = VehicleFleet(
        [Truck("T", "C01", BASE)],
        {"C01": BASE},
        {"101": BASE},
        RoutingSettings(service_seconds=30),
    )
    engine = SimulationEngine(
        initial,
        [],
        carry_in=carry,
        vehicles=fleet,
        midpoint_dispatch=True,
        operating_ranges=lambda _: {"101": BOUNDS},
    )
    steps = []
    report = run_day(engine, mock=False, on_step=steps.append)
    first = steps[0]
    assert not first.plan.new_assignments
    assert first.midpoint_plan is not None
    assert sum(t.pickup for t in first.midpoint_plan.new_assignments) == 8
    assert TruckWork.from_result(first) == TruckWork(
        assigned_pickup=8, completed_pickup=8
    )
    assert report["balance_error"] == 0
    dispatch = report["dispatch"]
    assert dispatch["planned"] == 0
    assert dispatch["planned_at_5min"] == dispatch["planned_total"] == 2
    assert dispatch["assigned_pickup"] == dispatch["picked_up"] == 8
    assert dispatch["fieldops_checks"]["requested_pickup"] == 8
    assert first.midpoint_plan.dispatch_checks[0].at == at + timedelta(minutes=5)


@pytest.mark.parametrize("fail_at_midpoint", [False, True])
def test_dispatch_failure_requires_fresh_engine(monkeypatch, fail_at_midpoint):
    stations = tuple(replace(s, inventory=10) for s in (A, B))
    initial = NetworkSnapshot(AT, stations, (CenterState("C01", 1, 0, 0, 15),))
    ride = Trip(
        "ride", AT + timedelta(minutes=1), AT + timedelta(minutes=2), "101", "102"
    )

    def build():
        fleet = VehicleFleet(
            [Truck("T", "C01", BASE)], {"C01": BASE}, {"101": BASE, "102": BASE}
        )
        return SimulationEngine(
            initial,
            [ride],
            vehicles=fleet,
            midpoint_dispatch=True,
            operating_ranges=lambda _: {"101": BOUNDS, "102": BOUNDS},
        ), fleet

    engine, fleet = build()
    dispatch = fleet.dispatch

    def fail_once(decision, *, checked_at=None):
        if (checked_at is not None) == fail_at_midpoint:
            if checked_at is not None:
                assert checked_at == AT + timedelta(minutes=5)
                assert [
                    s.inventory for s in decision.observation.snapshot.stations
                ] == [9, 11]
            monkeypatch.setattr(fleet, "dispatch", dispatch)
            raise RuntimeError("배차 실패")
        return dispatch(decision, checked_at=checked_at)

    monkeypatch.setattr(fleet, "dispatch", fail_once)
    with pytest.raises(ValueError, match="규칙 배차"):
        engine.step({"101": HALF})
    assert not engine.failed
    with pytest.raises(RuntimeError, match="배차 실패"):
        engine.step()
    assert engine.failed and engine.snapshot.at == AT
    for retry in (engine.observe, engine.plan, engine.step):
        with pytest.raises(RuntimeError, match="새 엔진"):
            retry()

    fresh, _ = build()
    result = fresh.step()
    assert len(result.events) == 2
    assert [s.inventory for s in result.snapshot.stations] == [9, 11]
    assert not fresh.failed


def test_midpoint_retained_visit_does_not_count_as_new_assignment():
    truck = Truck("T", "C01", BASE, 4)
    initial = NetworkSnapshot(AT, (A,), (CenterState("C01", 1, 4, 0, 11),))
    fleet = VehicleFleet(
        [truck], {"C01": BASE}, {"101": BASE}, RoutingSettings(service_seconds=100)
    )
    engine = SimulationEngine(
        initial,
        [],
        vehicles=fleet,
        midpoint_dispatch=True,
        operating_ranges=lambda _: {"101": BOUNDS},
    )
    first = engine.step()
    assert first.midpoint_plan.by_center["C01"]
    assert not first.midpoint_plan.new_assignments
    assert TruckWork.from_result(first) == TruckWork(
        assigned_delivery=4, completed_delivery=4
    )


def test_t01_policy_half_none_and_missing():
    for actions, quantity in [({"101": HALF}, 4), ({"101": NONE}, 0), ({}, 8)]:
        engine, fleet, t = setup()
        plan = engine.plan(actions)
        assert sum(task.delivery for task in plan.by_center["C01"]) == quantity
        assert engine.plan() is plan and len(fleet.reports) == 1
        assert engine.snapshot.by_station["101"].inventory == 2 and t.normal == 8
        assert engine.step().snapshot.by_station["101"].inventory == 2 + quantity
        assert t.normal == 8 - quantity


def test_t02_pickup_remaining_three():
    engine, _, _ = setup((replace(A, inventory=20),))
    decision = engine.plan({"101": HALF}).decision
    need = plan_work(decision, [Visit("v", "C01", "101", pickup=2)]).by_center["C01"][0]
    assert need.need.pickup == 5 and need.add_pickup == 3


def test_invalid_goal_uses_rule_quantity_for_route_and_audit():
    engine, fleet, truck = setup()
    decision = PolicyDecision(engine.observe(), {})
    invalid = TruckGoal(AT, AT, Direction.DELIVERY, 11)
    fleet.dispatch(decision, goals={"101": invalid})
    (check,) = fleet.dispatch_checks
    assert check.override_reason == ("invalid_or_expired_goal", "rule")
    assert check.goal == invalid and check.effective_target == 10
    assert check.requested_quantity == check.assigned_quantity == 8
    assert sum(v.delivery for v in truck.route) == 8


def test_t03_started_work_survives_none_replay_and_stale_goal():
    engine, fleet, t = setup(service_seconds=200)
    first = engine.plan({"101": HALF})
    assert first is engine.plan({"101": HALF})
    assert len(engine.step().events) == 2
    assert t.route[0].started and t.service_left == 0
    with pytest.raises(ValueError, match="건너"):
        fleet.skip("T", "101", engine.snapshot.at)
    second = engine.plan({"101": NONE})
    assert len(second.by_center["C01"]) == 1
    assert len(engine.step().events) == 2
    assert t.normal == 4 and engine.balance.total == 10
    for at, period in [(AT - timedelta(minutes=10), AT), (AT, AT - timedelta(hours=2))]:
        stale = TruckGoal(at, period, Direction.NONE, None)
        assert (
            plan_work(first.decision, goals={"101": stale})
            .by_center["C01"][0]
            .add_delivery
            == 8
        )


def test_work_separates_policy_request_new_assignments_and_late_completion():
    engine, _, _ = setup(
        normal=2, split=2, service_seconds=360, full_ms=1500, partial_ms=1500
    )
    first = TruckWork.from_result(engine.step({"101": HALF}))
    assert first == TruckWork(
        requested_delivery=4, assigned_delivery=2, completed_delivery=1
    )
    # 첫 QR을 마친 방문의 잔량은 다음 구간에 취소 요청이 와도 완료한다.
    second = TruckWork.from_result(engine.step({"101": NONE}))
    assert second == TruckWork(completed_delivery=1)
    assert TruckWork.total([first, second]) == TruckWork(
        requested_delivery=4, assigned_delivery=2, completed_delivery=2
    )


def test_zero_intervention_still_counts_emergency_pickup():
    engine, _, _ = setup((replace(A, inventory=100),), normal=14)
    work = TruckWork.from_result(engine.step({"101": NONE}))
    assert work == TruckWork(assigned_pickup=1, completed_pickup=1)


def test_four_half_interventions_close_gap_with_no_double_counting():
    engine, fleet, truck = setup()
    results = [engine.step({"101": HALF}) for _ in range(4)]
    assert [r.snapshot.by_station["101"].inventory for r in results] == [6, 8, 9, 10]
    assert [r.dispatch_checks[0].requested_quantity for r in results] == [4, 2, 1, 1]
    assert TruckWork.total(map(TruckWork.from_result, results)) == TruckWork(
        requested_delivery=8, assigned_delivery=8, completed_delivery=8
    )
    assert fleet.metrics["completed_visits"] == 4
    assert truck.normal == 0 and {r.balance.total for r in results} == {10}
    events = [e for e in fleet.events if e.operation == "delivery"]
    assert len({(e.visit_id, e.sequence) for e in events}) == len(events) == 8
    assert [e.sequence for e in events[:4]] == [1, 2, 3, 4]


def test_same_target_carries_visit_and_none_cancels_before_first_qr():
    engine, fleet, truck = setup(service_seconds=1300)
    first = engine.step({"101": HALF})
    visit = truck.route[0]
    assert truck.service_left == 700 and not visit.started
    second = engine.step({"101": HALF})
    check = second.dispatch_checks[0]
    assert check.requested_quantity == check.retained_quantity == 4
    assert check.assigned_quantity == check.unassigned_quantity == 0
    assert truck.route[0].visit_id == visit.visit_id and truck.service_left == 100
    last = engine.step({"101": NONE})
    row = last.dispatch_checks[0].record()
    assert row["before"][0]["visit_id"] == visit.visit_id and not row["after"]
    assert row["cancelled_quantity"] == 4 and "imminent" in row["override_reason"]
    assert not truck.route and truck.service_left is None
    assert first.balance == second.balance == last.balance
    assert not any(e.operation for e in fleet.events)


def test_request_and_emergency_assignment_are_separate_from_completion():
    engine, fleet, _ = setup((replace(A, inventory=100),), normal=14)
    result = engine.step({"101": NONE})
    check = result.dispatch_checks[0].record()
    assert check["selected_action"] == 0 and check["truck_target"] is None
    assert check["effective_target"] == 10 and check["inventory"] == 100
    assert check["direction"] == "pickup" and check["requested_quantity"] == 90
    assert check["assigned_quantity"] == 1 and check["unassigned_quantity"] == 89
    assert check["override_reason"] == ("emergency", "unassigned")
    assert fleet.events[0].visit_id == check["after"][0]["visit_id"]
    assert fleet.events[0].operation == "pickup" and result.balance.total == 114


@pytest.mark.parametrize(
    ("meters", "protected"), [(400, True), (499, True), (500, True), (501, False)]
)
def test_arrival_protection_uses_gps_radius_not_road_distance(meters, protected):
    class Road(RoutingSettings):
        def straight_distance(self, a, b):
            return meters if a != b else 0

    dest = (37.5, 127.01)
    engine, fleet, truck = setup(locations={"101": dest})
    fleet.settings = Road()
    truck.route = (Visit("old", "C01", "101", delivery=4),)
    assert fleet.settings.distance(BASE, dest) == round(1.3 * meters)
    assert fleet.pending_work(AT)["101"].arrival_protected is protected
    check = engine.plan({"101": HALF}).dispatch_checks[0]
    assert ("imminent" in check.override_reason) is protected
    assert check.retained_quantity == 4 and check.assigned_quantity == 0


def test_two_km_service_crosses_step_only_completed_units_change_stock():
    class Road(RoutingSettings):
        def straight_distance(self, a, b):
            return 2000 if a != b else 0

    engine, fleet, truck = setup(normal=5, locations={"101": (37.5, 127.01)})
    fleet.settings = Road()
    first = engine.step()
    assert len(first.completed_tasks) == 2 and truck.service_left == 48
    assert first.reward.by_center["C01"].handling_minutes == pytest.approx(2.2)
    assert first.snapshot.by_station["101"].pending_delivery == 3
    second = engine.step({"101": NONE})
    assert "started" in second.dispatch_checks[0].override_reason
    assert len(second.completed_tasks) == 3 and not second.new_assignments
    assert second.events[-1].at == AT + timedelta(seconds=768)
    assert second.reward.seoul.handling_minutes == pytest.approx(2.8)
    assert fleet.metrics["handling_seconds"] == 300
    assert first.balance.total == second.balance.total == 7


def test_reduced_visit_tracks_revision_and_corresponding_qr_in_recording():
    import json
    from io import StringIO
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation.recording import Recorder

    engine, fleet, truck = setup()
    truck.route = (Visit("old", "C01", "101", delivery=5),)
    stream = StringIO()
    data = SimpleNamespace(
        initial=engine.snapshot,
        trips=(),
        locations={"101": BASE},
        districts={},
        carry_in=(),
    )
    record = Recorder(stream, data, fleet)
    result = engine.step({"101": HALF})
    record(result)
    row = json.loads(stream.getvalue().splitlines()[1])
    (check,) = row["truck_decisions"]
    assert check["before"][0]["delivery"] == 5 and check["after"][0]["delivery"] == 4
    assert check["assigned_quantity"] == 0 and check["cancelled_quantity"] == 1
    assert check["after"][0]["revision"] == 1 and "reduced" in check["override_reason"]
    assert (
        fleet.metrics["cancelled_visits"] == 0 and fleet.metrics["revised_visits"] == 1
    )
    assert [
        (x["visit_id"], x["revision"], x["sequence"], x["completed_quantity"])
        for x in row["vehicles"]
    ] == [("old", 1, i, 1) for i in range(1, 5)]


def test_t04_empty_truck_cannot_deliver_or_use_damaged():
    for damaged in (0, 4):
        engine, fleet, t = setup(normal=0, damaged=damaged)
        assert not engine.plan({"101": HALF}).by_center["C01"]
        assert fleet.reports[0].unassigned == 4
        assert engine.step().balance.depots == damaged
        assert t.normal == t.damaged == 0


@pytest.mark.parametrize(("stock", "initial", "change"), [(100, 14, -1), (0, 8, 8)])
def test_t05_emergency_and_capacity(stock, initial, change):
    engine, _, t = setup((replace(A, inventory=stock),), normal=initial)
    engine.step({"101": NONE})
    assert engine.snapshot.by_station["101"].inventory == stock + change
    assert t.normal == initial - change and t.space >= 0


def test_t06_adjust_unstarted_only():
    engine, _, _ = setup((replace(A, inventory=4),))
    decision = engine.plan({"101": HALF}).decision
    for started, expected in [(False, 3), (True, 4)]:
        v = Visit("v", "C01", "101", delivery=4, started=started)
        work = plan_work(decision, [v]).by_center["C01"][0]
        assert work.retained[0].delivery == expected and work.add_delivery == 0


def test_collect_then_deliver_and_never_overload():
    engine, fleet, t = setup((A, B), normal=0, service_seconds=5)
    tasks = engine.plan().by_center["C01"]
    assert tasks[0].pickup and all(max(x.pickup, x.delivery) <= 5 for x in tasks)
    step = engine.step()
    assert step.balance.total == 22 and t.space >= 0
    assert any(e.station_no == "101" for e in step.events)
    assert all(0 <= e.normal <= 15 for e in fleet.events)
    with pytest.raises(ValueError, match="15"):
        Truck("x", "C01", BASE, 14, 2)


def test_damaged_only_moves_to_home_not_rentable():
    engine, fleet, t = setup((replace(A, inventory=10, damaged=3),), normal=12)
    before = engine.balance.total
    result = engine.step()
    assert result.snapshot.by_station["101"].inventory == 10
    assert result.snapshot.by_station["101"].damaged == 0
    assert t.normal == 12 and t.damaged == 0 and result.balance.depots == 3
    assert fleet.metrics["damaged_unloaded"] == 3 and result.balance.total == before


def test_failed_pickup_cannot_use_other_trucks_load():
    # 수거 예정 5대 중 한 대를 시민이 먼저 대여한다.
    origin = replace(B, inventory=5, capacity=5)
    trips = [Trip("ride", AT, AT + timedelta(minutes=30), "102", "101")]
    engine, fleet, t = setup(
        (A, origin),
        normal=0,
        trips=trips,
        ranges={"102": InventoryRange(0, 0, 2), "101": BOUNDS},
    )
    assert engine.plan().by_center["C01"][0].pickup == 5
    result = engine.step()
    assert result.events[5].outcome == Outcome.INSUFFICIENT_STOCK
    work = TruckWork.from_result(result)
    assert work.assigned_pickup == 5 and work.completed_pickup == 4
    assert result.reward.seoul.handling_minutes == 4
    assert result.snapshot.by_station["101"].inventory == 2 and t.normal == 4
    assert fleet.metrics["blocked_units"] > 0 and result.balance.total == 7


def test_skip_cooldown_distance_before_cancel_and_return():
    engine, fleet, t = setup(locations={"101": (37.5, 127.05)}, speed_kmh=10)
    first = engine.step().reward
    assert first.by_center["C01"].distance_km == t.leg_m / 1000
    distance = first.seoul.distance_km
    assert t.leg_m > 0 and not t.route[0].started
    fleet.skip("T", "101", engine.snapshot.at)
    for _ in range(3):
        assert engine.plan().by_center["C01"] == ()
        distance += engine.step().reward.seoul.distance_km
    assert distance == pytest.approx(fleet.metrics["distance_m"] / 1000)
    assert fleet.metrics["cancelled_m"] > 0 and fleet.metrics["return_m"] > 0
    assert t.position == BASE
    assert engine.plan().by_center["C01"]


def test_solver_timeout_keeps_previous_and_discloses_backlog(monkeypatch):
    engine, fleet, t = setup(locations={"101": (37.5, 127.05)}, speed_kmh=10, normal=5)
    engine.step()
    prior = t.route

    def timeout(*args):
        raise RoutingFailure("timeout")

    monkeypatch.setattr(vehicles, "solve", timeout)
    engine.plan()
    report = fleet.reports[-1]
    assert t.route == prior and report.kept_previous and report.status == "timeout"
    assert report.unassigned == 3


@pytest.mark.parametrize("kind", ["pickup", "delivery", "damaged"])
@pytest.mark.parametrize(
    ("mode", "expected"), [("fixed", [5, 5, 3]), ("adaptive", [5, 3, 5])]
)
def test_split_preserves_quantity_and_respects_truck_space(kind, mode, expected):
    from ai_backend.rebalancing.fieldops.goals import Need
    from ai_backend.rebalancing.fieldops.planning import StationWork
    from ai_backend.rebalancing.fieldops.routing import candidates

    truck = Truck("T", "C01", BASE, normal=8 if kind == "delivery" else 7)
    item = StationWork("101", Need("rule"), (), (), **{"add_" + kind: 13})
    visits = candidates("C01", (item,), AT, [truck], RoutingSettings(split_mode=mode))
    assert [getattr(v, kind) for v in visits] == expected


def test_two_trucks_split_remainder_and_never_borrow_load():
    center = CenterState("C01", 2, 8, 0, 22)
    city = NetworkSnapshot(AT, (A,), (center,))
    trucks = [Truck("t1", "C01", BASE, 4), Truck("t2", "C01", BASE, 4)]
    fleet = VehicleFleet(trucks, {"C01": BASE}, {"101": BASE})
    engine = SimulationEngine(
        city, [], vehicles=fleet, operating_ranges=lambda _: {"101": BOUNDS}
    )
    tasks = engine.plan().by_center["C01"]
    assert {t.truck_id: t.delivery for t in tasks} == {"t1": 4, "t2": 4}
    assert engine.step().snapshot.by_station["101"].inventory == 10
    assert all(t.normal == 0 for t in trucks)


def test_skip_only_blocks_one_driver():
    center = CenterState("C01", 2, 8, 0, 22)
    city = NetworkSnapshot(AT, (A,), (center,))
    trucks = [Truck("t1", "C01", BASE, 4), Truck("t2", "C01", BASE, 4)]
    fleet = VehicleFleet(trucks, {"C01": BASE}, {"101": BASE})
    fleet.skip("t1", "101", AT)
    engine = SimulationEngine(
        city, [], vehicles=fleet, operating_ranges=lambda _: {"101": BOUNDS}
    )
    tasks = engine.plan().by_center["C01"]
    assert len(tasks) == 1 and tasks[0].truck_id == "t2"
    assert fleet.reports[0].unassigned == 4


def test_service_at_boundary_only_changes_stock_next_step():
    engine, _, truck = setup(service_seconds=150)
    assert len(engine.step({"101": HALF}).events) == 3
    assert engine.snapshot.by_station["101"].pending_delivery == 1 and truck.normal == 5
    result = engine.step({"101": NONE})
    assert result.events[0].at == AT + timedelta(minutes=10)
    assert truck.normal == 4 and engine.balance.total == 10


def test_partial_plan_protects_imminent_head_and_limits_new_stops():
    stations = tuple(replace(A, station_no=str(i), inventory=0) for i in range(6))
    engine, fleet, t = setup(stations, normal=15, split=2, next_visits=2)
    t.route = (Visit("protected", "C01", "5", delivery=2),)
    # 부분 갱신 시각인 08:10 스냅샷에서 시작한다.
    later = replace(engine.snapshot, at=AT + timedelta(minutes=10))
    engine = SimulationEngine(
        later,
        [],
        vehicles=fleet,
        operating_ranges=lambda _: dict.fromkeys(later.by_station, BOUNDS),
    )
    tasks = engine.plan().by_center["C01"]
    assert t.route[0].visit_id == "protected" and t.route[0].imminent
    assert len(tasks) == 2


def test_driver_returns_with_damaged_bikes_across_steps():
    engine, fleet, t = setup(
        (replace(A, inventory=10, damaged=3),),
        normal=0,
        locations={"101": (37.5, 127.02)},
        speed_kmh=18,
        service_seconds=30,
    )
    first = engine.step()
    assert t.returning and t.damaged == 3 and first.balance.depots == 0
    second = engine.step()
    assert second.balance.total == 13 and second.balance.depots == 3
    assert t.damaged == 0 and t.position == BASE
    assert fleet.metrics["return_m"] > 0 and fleet.metrics["empty_m"] > 0
    assert sum(e.meters for e in fleet.events) == fleet.metrics["distance_m"]


def test_candidate_limit_still_allows_empty_truck_to_collect_first():
    engine, _, _ = setup((replace(A, inventory=0), B), normal=0, candidate_limit=1)
    assert engine.plan().by_center["C01"][0].pickup == 5


def test_fieldops_search_can_pick_up_with_unbounded_candidates():
    # 하나의 수거 작업으로 실제 탐색을 실행하되 10초 탐색을 반복하지 않는다.
    settings = replace(routing_settings("R01"), full_ms=100, solution_limit=1)
    engine, fleet, _ = setup((B,), normal=0, **asdict(settings))
    visits = engine.plan().by_center["C01"]
    assert sum(visit.pickup for visit in visits) == 10
    assert fleet.reports[-1].status == "ok"


def test_centers_do_not_share_trucks():
    other = replace(B, center_id="C02")
    initial = NetworkSnapshot(
        AT,
        (A, other),
        (CenterState("C01", 1, 0, 0, 15), CenterState("C02", 1, 8, 0, 7)),
    )
    fleet = VehicleFleet(
        [Truck("1", "C01", BASE), Truck("2", "C02", BASE, 8)],
        {"C01": BASE, "C02": BASE},
        {"101": BASE, "102": BASE},
    )
    engine = SimulationEngine(
        initial,
        [],
        vehicles=fleet,
        operating_ranges=lambda _: {"101": BOUNDS, "102": BOUNDS},
    )
    steps = engine.plan().by_center
    assert not steps["C01"] and steps["C02"]
    assert all(t.truck_id == "2" and t.station_no == "102" for t in steps["C02"])
    assert engine.step().balance.total == 30


def test_r01_time_objective_and_input_isolation():
    cfg = routing_settings("R01")
    assert cfg.arc_cost(101) == 19
    assert cfg.emergency_penalty > cfg.damaged_penalty > cfg.normal_penalty
    assert cfg.previous_visit_penalty == cfg.leg_span_cost == 0
    assert routing_settings("R02").arc_cost(101) == 101
    with pytest.raises(ValueError):
        replace(cfg, objective="unknown")
    old = Visit("old", "C01", "101", pickup=1)
    new = Visit("new", "C01", "102", pickup=1)
    truck = Truck("T", "C01", BASE, route=(old,))
    pending = [new]
    for protected in (False, True):
        previous = replace(old, imminent=protected)
        routes = vehicles.solve(
            [truck],
            pending,
            {"T": (previous,)},
            {"101": BASE, "102": BASE},
            BASE,
            {"102"},
            AT,
            True,
            replace(cfg, candidate_limit=1, solution_limit=1, full_ms=100),
        )
        assert routes["T"] == ((previous,) if protected else (new,))
        assert pending == [new]


def test_physical_stops_keep_tasks_and_nonconsecutive_visits():
    from ai_backend.rebalancing.fieldops.routing import physical_stops

    a, b, c, d = (
        Visit(str(i), "C01", key, pickup=1)
        for i, key in enumerate(("101", "101", "102", "101"))
    )
    assert physical_stops((a, b, c, d)) == ((a, b), (c,), (d,))


def test_no_implicit_mid_route_unload_and_reassign_after_depot():
    engine, _, truck = setup((B,), normal=8, damaged=7)
    first = engine.step()
    assert first.balance.depots == 7 and truck.normal == 8 and truck.space == 7
    assert first.snapshot.by_station["102"].inventory == 20
    second = engine.step()
    assert second.snapshot.by_station["102"].inventory < 20
    assert first.balance.total == second.balance.total
