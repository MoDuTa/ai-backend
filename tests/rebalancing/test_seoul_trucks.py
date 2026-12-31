from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    InventoryRange,
    NetworkSnapshot,
    StationState,
)
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.evaluation.seoul_trucks import SeoulTruckAudit
from ai_backend.rebalancing.fieldops.supply import FleetPlan

AT = datetime(2025, 3, 1, tzinfo=timezone(timedelta(hours=9)))


def city(stock=5, region="seoul"):
    locations = {str(i): (37.5, 127 + i * 0.01) for i in range(11)}
    return CityDay(
        basis_month="2025-02",
        initial=NetworkSnapshot(
            AT, tuple(StationState(k, None, 10, stock, True) for k in locations)
        ),
        locations=locations,
        trips=(),
        carry_in=(),
        external=frozenset(),
        issues={},
        excluded={},
        affected_trips=0,
        missing_history_months=(),
        region=region,
    )


def test_audit_measures_units_not_plans():
    data = city()
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    audit = SeoulTruckAudit(fleet)
    result = run_day(engine, mock=False, on_step=audit)
    assert len(audit.timeline) == 144
    assert audit.summary()["net_pickup"] == result["dispatch"]["picked_up"] == 5
    assert sum(r["five"] for r in audit.rows()) == 1
    assert audit.summary()["first_delivery"] == 0
    assert audit.timeline[-1]["usable"] == 50
    assert len(list(audit.rows())) == 137
    with pytest.raises(ValueError, match="서울"):
        SeoulTruckAudit(routed_engine(data, None)[1])


@pytest.mark.parametrize("preload,back", [(0, False), (0, True), (5, True), (10, True)])
def test_depot_conserves_normal_bikes(preload, back):
    from ai_backend.rebalancing.experiment_settings import Experiment
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot

    data = city(stock=0)
    plan = FleetPlan.synthetic(data)
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=plan,
        seoul_depot=SeoulDepot(preload, back),
        experiment=Experiment(lead_minutes=2),
        operating_ranges=lambda _: {"0": InventoryRange(5, 6, 8)},
    )
    audit = SeoulTruckAudit(fleet)
    report = run_day(engine, mock=False, on_step=audit)
    assert report["balance_error"] == 0
    assert report["initial"]["depots"] == 1020
    assert fleet.metrics["preloaded"] == 102 * preload
    assert audit.summary()["closing_normal"] == 0
    assert audit.timeline[42]["normal"] == 51 * preload
    assert (audit.summary()["first_delivery"] > 0) == bool(preload)
    assert audit.summary()["closing_depot"] + audit.timeline[-1]["usable"] == 1020
    assert (
        fleet.metrics["returned_normal"]
        == fleet.metrics["preloaded"] - audit.timeline[-1]["usable"]
    )


@pytest.mark.parametrize("setup", [0, 180, 300])
def test_setup_once_per_physical_stop(setup):
    from ai_backend.rebalancing.engine.events import EventQueue
    from ai_backend.rebalancing.fieldops import Visit
    from ai_backend.rebalancing.fieldops.routing import within_shift
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot

    data = city()
    _, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        seoul_depot=SeoulDepot(setup_seconds=setup, split=10),
    )
    assert fleet.settings.split == 10
    t = next(iter(fleet.trucks.values()))
    key = next(iter(data.locations))
    t.position = data.locations[key]
    t.route = tuple(Visit(str(i), t.center_id, key, pickup=1) for i in range(2))
    t.duty_end = AT + timedelta(seconds=setup + 120)
    assert (
        within_shift(t, t.route, AT, data.locations, t.position, fleet.settings)
        == t.route
    )
    t.duty_end -= timedelta(seconds=1)
    assert (
        len(within_shift(t, t.route, AT, data.locations, t.position, fleet.settings))
        == 1
    )
    t.duty_end = None
    from types import SimpleNamespace

    from ai_backend.rebalancing.engine.events import Outcome
    from ai_backend.rebalancing.engine.network import Interval

    queue = EventQueue(())
    stop = AT + timedelta(minutes=10)
    fleet.start(queue, AT, stop)
    times = []
    for _, event in queue.before(stop):
        times.append((event.at - AT).total_seconds())
        fleet.complete(event, SimpleNamespace(outcome=Outcome.APPLIED))
    fleet.finish(Interval(data.initial))
    assert times == [setup + 60, setup + 120]


def test_same_residual_and_missing_neighbors():
    from ai_backend.rebalancing.evaluation.seoul_residuals import (
        Hourly,
        compare,
        magnitude,
    )

    observed = Hourly()
    simulated = Hourly()
    for series in (observed, simulated):
        series.stock = {("1", i): s for i, s in enumerate([1, 1, 11, 11, 1, 1])}
        series.net["1", 1] = -3
    simulated.stock.pop(("1", 5))
    summary, rows = compare(observed, simulated, {"1": "a"})
    assert summary["station_hours"] == 2
    assert summary["observed_delivery"] == summary["simulated_delivery"] == 1
    assert summary["observed_pickup"] == 0
    assert observed.sample("1", 3) == ("pickup", "10-15", True)
    assert len(rows) == 4
    assert [magnitude(-x) for x in (0, 2, 5, 9, 15, 16)] == [
        "0",
        "1-2",
        "3-5",
        "6-9",
        "10-15",
        "16+",
    ]
    observed.missing.add(("1", 1))
    with pytest.raises(ValueError, match="공통 표본"):
        compare(observed, simulated, {"1": "a"})


def test_environment_cases_and_spread():
    from ai_backend.rebalancing.evaluation.seoul_sensitivity import CASES, spread

    assert CASES["staff70"].depot == CASES["L2"].depot == CASES["delay30"].depot
    row = {
        "day": AT.date(),
        "case": "L2",
        "km": 15,
        "rental_failure": None,
        "return_failure": 0.0,
        "simulated_delivery": 3,
        "simulated_pickup": 1,
        "closing_normal": 0,
        "closing_depot": 5,
        "mean_stations": 2,
    }
    assert next(spread([row]))["range"] is None
    assert next(spread([row, {**row, "km": 18}]))["range"] == 3


def test_sensitivity_writes_complete_results(tmp_path):
    import json

    from ai_backend.rebalancing.evaluation.seoul_residuals import Hourly
    from ai_backend.rebalancing.evaluation.seoul_sensitivity import CASES, measure
    from ai_backend.rebalancing.predictors import FixedDemandPredictor

    data = city()
    plan = FleetPlan.synthetic(data)
    obs = Hourly()
    obs.stock = {(k, h): 5 for k in data.locations for h in range(24)}
    out = tmp_path / "sample"
    result = measure(data, FixedDemandPredictor(), plan, obs, CASES["setup3"], 101, out)
    assert result["balance_error"] == 0
    assert result["station_hours"] == 231
    assert (
        len((out / "timeline.csv").read_text(encoding="utf-8-sig").splitlines()) == 145
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    assert manifest["inputs"]["citizen_response"]["retry_profile"] == "distance_v1"
    assert manifest["summary"] == result


def test_region_and_day_isolation(tmp_path):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.evaluation.seoul_sensitivity import run
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot

    data = city(region="daejeon")
    plan = FleetPlan.daejeon(data)
    with pytest.raises(ValueError, match="서울"):
        routed_engine(data, None, fleet_plan=plan, seoul_depot=SeoulDepot(5, True))
    before, fleet = routed_engine(data, None, fleet_plan=plan)
    assert "seoul_depot" not in fleet.input_signature()
    assert "setup_seconds" not in fleet.settings.input_signature()
    assert before.balance.depots == 0
    split = load_registered_split("seoul")
    other = next(row.day for row in split.days if row.role != DateRole.TRAIN)
    with pytest.raises(ValueError):
        run(tmp_path, [other], ["L0"], 1, 101, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize("percent,slots", [(70, 71), (80, 82), (100, 102)])
def test_staffing_preserves_reserve_and_respects_lower_supply(percent, slots):
    from ai_backend.rebalancing.fieldops.routing_settings import routing_settings
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot
    from ai_backend.rebalancing.fieldops.snapshot import DispatchInput

    data = city()
    plan = FleetPlan.synthetic(data, staffing_percent=percent)
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=plan,
        seoul_depot=SeoulDepot(10, True, 3, 180, 10),
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    assert engine.balance.depots == 306
    captured = []

    def capture(raw):
        if not captured:
            captured.append(raw)

    fleet.capture = capture
    audit = SeoulTruckAudit(fleet)
    report = run_day(engine, mock=False, on_step=audit)
    assert fleet.metrics["preloaded"] == slots * 3
    assert (
        fleet.metrics["returned_normal"] == slots * 3 + report["dispatch"]["picked_up"]
    )
    assert report["balance_error"] == 0
    assert audit.summary()["closing_normal"] == 0
    assert audit.summary()["closing_depot"] == 306 + audit.summary()["net_pickup"]
    assert fleet.metrics["depot_seconds"] == (slots * 6 + 5) * 60
    assert (
        fleet.metrics["handling_seconds"]
        == fleet.metrics["depot_seconds"] + 5 * 60 + 180
    )
    restored = DispatchInput.loads(captured[0])
    assert restored.dumps() == captured[0]
    assert restored.strategy(routing_settings("R03")).setup_seconds == 180


def test_reject_invalid_seoul_parameters():
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot

    for kwargs in (
        {"preload": 6},
        {"split": 0},
        {"setup_seconds": True},
        {"reserve_per_slot": -1},
        {"return_normal": 1},
    ):
        with pytest.raises(ValueError):
            SeoulDepot(**kwargs)


def test_count_only_successful_citizen_moves():
    from types import SimpleNamespace

    from ai_backend.rebalancing.engine.events import EventKind, EventResult, Outcome
    from ai_backend.rebalancing.evaluation.seoul_residuals import Hourly

    series = Hourly()
    series.observe(
        SimpleNamespace(
            snapshot=city().initial,
            events=(
                EventResult(AT, EventKind.TRUCK, "visit", "1", 1, 11, Outcome.APPLIED),
                EventResult(AT, EventKind.RENTAL, "trip", "1", 11, 10, Outcome.APPLIED),
                EventResult(AT, EventKind.RENTAL, "other", "1", 0, 0, Outcome.EMPTY),
            ),
        )
    )
    assert series.net["1", 0] == -1


def test_history_rejects_duplicate_and_excludes_missing_ten_minutes(
    monkeypatch, tmp_path
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.rebalancing.evaluation import seoul_residuals as residuals

    monkeypatch.setattr(residuals, "load_hourly_inventory", lambda *_: {})
    monkeypatch.setattr(residuals, "input_path", lambda *_: tmp_path)
    start = AT.replace(tzinfo=None)
    rows = [
        {
            "station_no": "001",
            "bucket_start_kst": start + timedelta(minutes=i * 10),
            "rental_count": 1,
            "return_count": 2,
            "usage_status": "observed",
        }
        for i in range(12)
    ]
    rows.append({**rows[1], "station_no": "2", "usage_status": "estimated_zero"})
    rows.pop(6)
    path = tmp_path / "2025-03.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    result = residuals.historical(tmp_path, AT.date())
    assert 0 not in result.bad_hours and 1 in result.bad_hours
    assert ("2", 0) in result.missing
    assert result.net["1", 0] == 6
    pq.write_table(pa.Table.from_pylist([*rows, {**rows[0], "station_no": "1"}]), path)
    with pytest.raises(ValueError, match="중복"):
        residuals.historical(tmp_path, AT.date())


def test_no_disappearing_load_without_return():
    from ai_backend.rebalancing.fieldops.seoul_depot import SeoulDepot

    data = city()
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        seoul_depot=SeoulDepot(),
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    audit = SeoulTruckAudit(fleet)
    run_day(engine, mock=False, on_step=audit)
    assert audit.summary()["closing_depot"] == 1020
    assert audit.summary()["closing_normal"] == 5
    assert fleet.metrics["depot_seconds"] == 0


def test_depot_transfer_never_uses_damaged_bikes():
    from dataclasses import replace

    from ai_backend.rebalancing.engine.network import Interval

    data = city()
    prepared = FleetPlan.synthetic(data).prepare(data)
    c = replace(prepared.initial.centers[0], damaged_at_depot=10, depot_bikes=1)
    interval = Interval(
        replace(prepared.initial, centers=(c, *prepared.initial.centers[1:]))
    )
    with pytest.raises(ValueError, match="정상"):
        interval.transfer_normal(c.center_id, 2)
    interval.transfer_normal(c.center_id, 1)
    with pytest.raises(ValueError, match="정상"):
        interval.transfer_normal(c.center_id, -2)
    interval.transfer_normal(c.center_id, -1)
    assert interval.finish(AT + timedelta(minutes=10)).centers[0] == c


def test_seoul_cutoff_working_loads_are_distinct_from_owned_and_idle():
    from ai_backend.rebalancing.experiment_settings import Experiment

    data = city()
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        seoul_working_loads=True,
        experiment=Experiment(lead_minutes=2),
    )
    for _ in range(42):
        engine.step()
    opening = engine.observe()
    assert opening.snapshot.at.hour == 7
    assert sum(c.active_trucks for c in opening.snapshot.centers) == 0
    assert sum(opening.rostered_trucks.values()) == 51
    assert sum(c.active_trucks for c in engine.snapshot.centers) == 137
    engine.step()
    cut = engine.observe().snapshot
    assert sum(c.active_trucks for c in cut.centers) == 51
    assert sum(c.free_slots for c in cut.centers) == 51 * 15
    assert all(c.operations_at == cut.observation_cutoff for c in cut.centers)
    assert fleet.metrics["eligible_truck_slots"] == 51
    assert engine.balance.total == 55
    # 같은 센터의 비근무 차량 적재가 다음 정책에 새어 들어가지 않는다.
    key, trucks = next(iter(fleet.groups.items()))
    trucks[-1].normal = 9
    trucks[0].normal = 2
    trucks[0].damaged = 1
    row = next(
        c for c in fleet.working_centers(cut.observation_cutoff) if c.center_id == key
    )
    assert (row.bikes_on_trucks, row.damaged_on_trucks, row.free_slots) == (
        2,
        1,
        15 * row.active_trucks - 3,
    )
    assert sum(c.bikes_on_trucks for c in cut.centers) == 0


def test_intervention_audit_separates_requested_units_from_completions():
    from ai_backend.rebalancing.contracts import (
        Mileage,
        StationAction,
        TruckIntervention,
    )
    from ai_backend.rebalancing.evaluation.seoul_trucks import SeoulInterventionAudit

    data = city()
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        operating_ranges=lambda _: {"0": InventoryRange(1, 3, 3)},
    )
    for _ in range(43):
        engine.step()
    step = engine.step({"0": StationAction(Mileage.NONE, TruckIntervention.FULL)})
    audit = SeoulInterventionAudit()
    audit.observe(step)
    report = audit.summary(fleet, {"picked_up": 1, "delivered": 0})
    assert report["completed_pickup"] == 1
    assert report["duplicate_half_targets"] == report["comparable"] == 1
    row = report["by_percent"]["100"]
    assert row["decisions"] == 1 and row["duplicate_half_selected"] == 0
    assert row["proposed_units"] == row["requested_quantity"] == 2
