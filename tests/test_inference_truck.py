"""실제 배차 없이 운영 회차의 규칙 목표, 최초 권장량과 추가 필요량을 대조한다."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from ai_backend.api.prediction_input import PredictRequest
from ai_backend.inference.stations import parse_table
from ai_backend.inference.truck import TruckInputs, predict_truck_targets
from ai_backend.rebalancing.contracts import Demand, InventoryRange
from ai_backend.rebalancing.fieldops.goals import Direction
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)


def sample(kind="full", region="seoul", stock=2):
    tenant, key = ("001", "101") if region == "seoul" else ("002", "ST0003")
    body = json.loads(json.dumps(SAMPLES[kind]["request"]).replace('"101"', f'"{key}"'))
    body["tenantId"] = tenant
    body["stations"][0]["normalInventory"] = stock
    if kind == "targets":
        body["centers"][0]["currentPlan"]["planId"] = "rule-" + "a" * 32
    req = TypeAdapter(PredictRequest).validate_python(body)
    table = parse_table(
        tenant,
        req.base_time.date(),
        f"stationId,stationNo,centerId,changedAt\nsvc,{key},C01,2027-01-09T01:00:00+09:00\n".encode(),
    )
    return req, SimpleNamespace(region=region, stations=table)


def averages(req, bundle, *, slots=12, first=3):
    at = req.base_time
    # 누적 순변화 0, -3, +3, +3 이므로 20개 거치대의 재고 범위는 5·10·15다.
    predictor = HistoricalAveragePredictor(
        at.date(),
        [
            (
                s.station_id,
                at.isoweekday(),
                48 + i,
                Demand(first if i == 0 else 0, 6 if i == 3 else 0),
            )
            for s in req.stations
            for i in range(slots)
        ],
    )
    return TruckInputs(
        req.tenant_id,
        at,
        bundle.stations.digest,
        "avg1",
        date(2026, 12, 31),
        at - timedelta(minutes=2),
        predictor,
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize(
    ("stock", "direction", "reason", "quantity"),
    [
        (0, Direction.DELIVERY, "emergency", 10),
        (2, Direction.DELIVERY, "rule", 8),
        (3, Direction.NONE, "below_threshold", 0),
        (10, Direction.NONE, "in_range", 0),
        (17, Direction.NONE, "below_threshold", 0),
        (18, Direction.PICKUP, "rule", 8),
        (79, Direction.PICKUP, "rule", 69),
        (80, Direction.PICKUP, "emergency", 70),
        (81, Direction.PICKUP, "emergency", 71),
    ],
)
def test_full_rule_boundaries(region, stock, direction, reason, quantity):
    req, bundle = sample(region=region, stock=stock)
    key = req.stations[0].station_id
    result = predict_truck_targets(req, bundle, averages)
    assert result.average_version == "avg1"
    assert result.ranges == {key: InventoryRange(5, 10, 15)}
    task = result.by_center["C01"][key]
    assert task.goal.direction == direction and task.reason == reason
    assert task.goal.target == (10 if quantity else None)
    assert task.recommended_qty == task.additional_qty == quantity


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize(
    ("stock", "delivery", "pickup", "expected", "additional"),
    [
        (2, 2, 0, 10, 6),
        (2, 12, 0, 10, 0),
        (4, 4, 0, 8, 0),
        (4, 0, 0, None, 0),
        (16, 0, 2, 14, 0),
        (19, 0, 4, 10, 5),
    ],
)
def test_targets_use_current_plan_before_pending(
    region, stock, delivery, pickup, expected, additional
):
    req, bundle = sample("targets", region, stock)
    work = req.centers[0].stations[0]
    work.pending_delivery_qty = delivery
    work.pending_pickup_qty = pickup
    before = req.model_dump()
    provider = Mock(side_effect=AssertionError)
    result = predict_truck_targets(req, bundle, provider)
    provider.assert_not_called()
    assert req.model_dump() == before
    task = result.by_center["C01"][req.stations[0].station_id]
    assert task.goal.target == expected
    assert task.recommended_qty == (
        abs(expected - stock) if expected is not None else 0
    )
    assert task.additional_qty == additional


@pytest.mark.parametrize("plan_id", ["plan-" + "b" * 32, "rule-incomplete"])
def test_unverified_plan_only_withholds_its_own_center(plan_id):
    req, bundle = sample("targets", stock=2)
    other = req.centers[0].model_copy(deep=True)
    other.center_id = "C02"
    other.current_plan.plan_id = plan_id
    other.current_plan.stations[0].station_id = "102"
    other.stations[0].station_id = "102"
    req.centers.append(other)
    req.stations.append(
        req.stations[0].model_copy(update={"station_id": "102", "center_id": "C02"})
    )
    result = predict_truck_targets(req, bundle)
    assert set(result.ranges) == {"101"}
    assert set(result.by_center) == {"C01"}
    assert result.excluded == {"102": "unverified_plan"}


def test_partial_existing_visit_cannot_create_an_invalid_target():
    req, bundle = sample("targets", stock=3)
    req.centers[0].stations[0].pending_delivery_qty = 1
    result = predict_truck_targets(req, bundle)
    assert result.excluded == {"101": "pending_outside_range"}
    assert not result.by_center


@pytest.mark.parametrize("flag", ["arrival_protected", "in_progress"])
def test_no_additional_opposite_work_during_protected_visit(flag):
    req, bundle = sample("targets", stock=20)
    setattr(req.centers[0].stations[0], flag, True)
    task = predict_truck_targets(req, bundle).by_center["C01"]["101"]
    assert task.goal.direction == Direction.PICKUP and task.recommended_qty == 10
    assert task.reason == "protected_opposite" and task.additional_qty == 0


def test_multiple_centers_are_isolated():
    req, bundle = sample()
    station = req.stations[0].model_copy(
        update={"station_id": "102", "center_id": "C02", "normal_inventory": 20}
    )
    req.stations.insert(0, station)
    center = req.centers[0].model_copy(deep=True)
    center.center_id = "C02"
    center.stations[0].station_id = "102"
    req.centers.append(center)
    result = predict_truck_targets(req, bundle, averages)
    assert result.by_center["C01"]["101"].goal.direction == Direction.DELIVERY
    assert result.by_center["C02"]["102"].goal.direction == Direction.PICKUP
    center.stations = []
    partial = predict_truck_targets(req, bundle, averages)
    assert partial.by_center == {"C01": result.by_center["C01"]}
    assert partial.excluded == {"102": "missing_work"}
    assert partial.ranges == result.ranges


def test_received_zero_trucks_and_unavailable_operations():
    req, bundle = sample()
    center = req.centers[0]
    center.active_truck_count = 0
    task = predict_truck_targets(req, bundle, averages).by_center["C01"]["101"]
    assert task.goal.direction == Direction.NONE and task.reason == "no_active_trucks"
    for delay in (1, 10):
        center.snapshot_at = req.base_time - timedelta(minutes=delay)
        result = predict_truck_targets(req, bundle, averages)
        assert result.excluded == {"101": "operations_unavailable"}
        assert not result.by_center and result.ranges["101"].target == 10
    body = req.model_dump(mode="json", by_alias=True)
    body["centers"] = [{"centerId": "C01", "operationsAvailable": False}]
    missing = TypeAdapter(PredictRequest).validate_python(body)
    assert predict_truck_targets(missing, bundle, averages).excluded == {
        "101": "operations_unavailable"
    }


def test_missing_plan_or_invalid_observation_is_not_none_action():
    req, bundle = sample("targets")
    req.centers[0].current_plan.stations[0].station_id = "102"
    assert predict_truck_targets(req, bundle).excluded == {"101": "missing_range"}
    req, bundle = sample()
    station = req.stations[0]
    for minutes in (1, 12):
        station.snapshot_at = req.base_time - timedelta(minutes=minutes)
        result = predict_truck_targets(req, bundle, averages)
        assert result.excluded == {"101": "inventory_unavailable"} and not result.ranges
    station.operating = False
    station.snapshot_at = req.base_time - timedelta(minutes=2)
    assert not predict_truck_targets(req, bundle, averages).by_center


def test_no_fallback_to_model_c_when_average_invalid():
    req, bundle = sample()
    inputs = averages(req, bundle)
    assert predict_truck_targets(req, bundle).status == "missing_average"
    assert (
        predict_truck_targets(req, bundle, Mock(side_effect=OSError)).status == "error"
    )
    for change in (
        {"tenant_id": "002"},
        {"station_sha256": "other"},
        {"version": ""},
        {"base_time": inputs.available_at},
        {"history_through": date(2027, 1, 1)},
        {"available_at": req.base_time},
    ):
        result = predict_truck_targets(
            req, bundle, lambda *_, change=change: replace(inputs, **change)
        )
        assert result.status == "input_mismatch" and not result.by_center
    for kwargs in ({"first": 50}, {"slots": 11}):
        result = predict_truck_targets(
            req, bundle, lambda r, b, kwargs=kwargs: averages(r, b, **kwargs)
        )
        assert result.excluded == {"101": "missing_range"} and not result.ranges
