"""FieldOps 팀과 공유하는 소형 인수 입력. 각 행을 독립된 한 센터에서 실행한다."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
    StationState,
)
from ai_backend.rebalancing.fieldops import Direction, TruckGoal, Visit, plan_work
from ai_backend.rebalancing.fieldops.routing import (
    CAPACITY,
    RoutingSettings,
    Truck,
    feasible_prefix,
    units,
)
from ai_backend.rebalancing.fieldops.shifts import EMERGENCY_PERCENT
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures/fieldops_v2_4.json").read_bytes()
)
CURRENT = json.loads(
    (Path(__file__).parents[2] / "docs/simulation/fieldops-cases.json").read_bytes()
)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("case", CURRENT["work_generation"], ids=lambda v: v["id"])
def test_current_fieldops_work_generation(region, case):
    at = datetime.fromisoformat(CURRENT["at"])
    bounds = InventoryRange(**CURRENT["bounds"])
    delivery = case["stock"] < bounds.target
    pending = case["pending"]
    visit_qty = {"delivery" if delivery else "pickup": pending}
    visits = (
        (Visit("old", "C", "101", **visit_qty, started=case.get("started", False)),)
        if pending
        else ()
    )
    goals = {}
    if case["goal"] is not None:
        goals["101"] = TruckGoal(at, at, Direction[case["goal"]], case.get("target"))
    station = StationState("101", "C", CURRENT["racks"], case["stock"], True)
    snapshot = NetworkSnapshot(at, (station,), (CenterState("C"),))
    decision = PolicyDecision(
        PolicyInput(snapshot, {}, {"101": bounds}, region=region), {}
    )
    (item,) = plan_work(
        decision, visits, goals=goals, emergency_percent=EMERGENCY_PERCENT[region]
    ).by_center["C"]
    assert item.need.source == case["source"]
    assert (item.need.delivery, item.need.pickup) == (
        (case["quantity"], 0) if delivery else (0, case["quantity"])
    )
    assert (item.add_delivery, item.add_pickup) == (
        (case["add"], 0) if delivery else (0, case["add"])
    )
    assert sum(map(units, item.retained)) == case["retain"]
    assert item.cancelled == (("old",) if pending and not case["retain"] else ())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda v: v["id"])
def test_fieldops_handoff(case):
    at = datetime.fromisoformat("2027-01-09T08:00:00+09:00")
    key = FIXTURE["stationId"]
    center = FIXTURE["centerId"]
    bounds = InventoryRange(
        FIXTURE["minInventory"], FIXTURE["targetInventory"], FIXTURE["maxInventory"]
    )
    load = case["normalLoad"]
    assert CAPACITY == FIXTURE["truckCapacity"]
    delivery = case["pendingDeliveryQty"]
    pickup = case["pendingPickupQty"]
    station = StationState(
        key,
        center,
        FIXTURE["capacity"],
        case["stock"],
        True,
        pending_delivery=delivery,
        pending_pickup=pickup,
    )
    snapshot = NetworkSnapshot(
        at, (station,), (CenterState(center, 1, load, 0, CAPACITY - load),)
    )
    decision = PolicyDecision(PolicyInput(snapshot, {}, {key: bounds}), {})
    goals = {}
    if case["truckAction"]:
        goals[key] = TruckGoal(
            at, at, Direction[case["truckAction"]], case["truckTargetInventory"]
        )
    visits = ()
    if delivery or pickup:
        visits = (
            Visit(
                "previous", center, key, delivery, pickup, started=case["inProgress"]
            ),
        )
    # 기존 Java 대조표는 거치율 100% 기준이다.
    item = plan_work(decision, visits, goals=goals, emergency_percent=100).by_center[
        center
    ][0]
    depot = (37.5, 127.0)
    truck = Truck("T", center, depot, load, route=visits)
    fleet = VehicleFleet(
        [truck], {center: depot}, {key: depot}, RoutingSettings(emergency_percent=100)
    )
    fleet.dispatch(decision, goals=goals)
    assert fleet.reports[0].status == "ok"
    assert feasible_prefix(truck, truck.route) == truck.route
    assert case["expected"] == {
        "delivery": item.need.delivery,
        "pickup": item.need.pickup,
        "addDelivery": item.add_delivery,
        "addPickup": item.add_pickup,
        "retained": sum(map(units, item.retained)),
        "assigned": sum(map(units, truck.route)),
        "unassigned": fleet.reports[0].unassigned,
    }
