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
