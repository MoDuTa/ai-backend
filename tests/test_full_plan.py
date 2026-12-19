"""실제 FastAPI 경계에서 엔진의 누적 전망과 정책 목표를 대조한다."""

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_backend.api.full_plan import JointPolicy, PredictionService, TenantModels
from ai_backend.api.main import create_app
from ai_backend.api.seoul import seoul_app
from ai_backend.rebalancing.contracts import (
    Demand,
    Mileage,
    StationAction,
    StationForecast,
    TruckIntervention,
)
from ai_backend.rebalancing.predictors import FixedDemandPredictor

EXAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
DEMAND = StationForecast(Demand(6, 3), Demand(3, 5), Demand(5, 9))


class Joint:
    def __init__(self, truck=TruckIntervention.HALF, mileage=Mileage.RETURN_100):
        self.action = StationAction(mileage, truck)
        self.seen = []

    def decide(self, obs):
        self.seen.append(obs)
        return {k: self.action for k in obs.ranges}


def models(
    policy=None,
    predictor=None,
    *,
    version="forecast-1",
    region="seoul",
    day=None,
    scope=None,
):
    joint = JointPolicy(policy, "F-1", scope or {"101": "C01"}) if policy else None
    return TenantModels(
        region, predictor or FixedDemandPredictor(DEMAND), version, joint, day
    )


def send(body, config):
    service = PredictionService({"001": config})
    with TestClient(create_app(service)) as client:
        response = client.post(f"/api/v1/tenants/{body['tenantId']}/predict", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_full_plan_matches_design_quantities_and_replays():
    pair = EXAMPLES["full"]
    policy = Joint()
    config = models(policy)
    result = send(pair["request"], config)
    assert result["stations"] == pair["response"]["stations"]
    center = result["centers"][0]
    assert center["stations"] == pair["response"]["centers"][0]["stations"]
    assert (
        result["policyVersion"] == "F-1" and result["forecastVersion"] == "forecast-1"
    )
    assert result["policyUntil"] == "2027-01-09T08:10:00+09:00"
    assert center["validUntil"] == "2027-01-09T10:00:00+09:00"
    assert len(policy.seen) == 1
    assert send(pair["request"], config) == result
    changed = send(pair["request"], models(policy, version="forecast-2"))
    assert changed["policyId"] != result["policyId"]
    assert changed["centers"][0]["planId"] != center["planId"]


def test_recovery_has_full_forecast_and_shorter_plan():
    data = EXAMPLES["recovery"]["request"]
    result = send(data, models(Joint()))
    center = result["centers"][0]
    assert center["validFrom"] == data["baseTime"]
    assert center["validUntil"] == "2027-01-09T10:00:00+09:00"
    assert result["policyUntil"] == "2027-01-09T08:20:00+09:00"
    assert result["stations"][0]["predictions"]["120"]["inventory"] == 7


def test_group_once_by_id_with_out_of_scope_stations():
    data = deepcopy(EXAMPLES["full"]["request"])
    s = data["stations"][0]
    c = data["centers"][0]
    data["stations"].extend(
        [
            {**s, "stationId": "102", "centerId": "C02", "normalInventory": 21},
            {**s, "stationId": "00101"},
            {**s, "stationId": "104", "operating": False},
        ]
    )
    data["centers"].append(
        {
            **c,
            "centerId": "C02",
            "stations": [
                {**c["stations"][0], "stationId": "102", "pendingPickupQty": 2}
            ],
        }
    )
    policy = Joint()
    config = models(policy, scope={"101": "C01", "102": "C02", "00101": "other"})
    result = send(data, config)
    assert len(policy.seen) == 1
    assert set(policy.seen[0].snapshot.by_station) == {"101", "102"}
    assert len(result["centers"]) == 2
    assert [r["rlAvailable"] for r in result["stations"]] == [True, True, False, False]
    assert [r["predictionAvailable"] for r in result["stations"]] == [
        True,
        True,
        True,
        False,
    ]
    a, b = result["centers"]
    assert a["planId"] != b["planId"]
    assert "truckAction" not in a["stations"][0]
    task = b["stations"][0]
    # 현재 21, 적정 10 → 50% 수거 6대. 이미 배정된 2대를 다시 빼지 않는다.
    assert (
        task["truckAction"],
        task["truckTargetInventory"],
        task["recommendedQty"],
    ) == ("PICKUP", 15, 6)
    data["stations"].reverse()
    data["centers"].reverse()
    reordered = send(data, config)
    assert reordered["stations"] == result["stations"][::-1]
    assert reordered["centers"] == result["centers"]
    assert reordered["policyId"] == result["policyId"]


def test_mixed_center_and_usage_gaps_do_not_disable_other_stations():
    data = deepcopy(EXAMPLES["full"]["request"])
    station = data["stations"][0]
    data["stations"].extend(
        [
            {**station, "stationId": "102", "centerId": "C02"},
            {**station, "stationId": "103", "rentals": [1, None, None]},
            {**station, "stationId": "104"},
        ]
    )
    data["centers"].append({"centerId": "C02", "operationsAvailable": False})
    work = data["centers"][0]["stations"]
    work.append({**work[0], "stationId": "103"})
    policy = Joint(mileage=Mileage.RENTAL_100)
    scope = {s["stationId"]: s["centerId"] for s in data["stations"]}
    result = send(data, models(policy, scope=scope))
    assert list(policy.seen[0].ranges) == ["101"]
    assert result["stations"][0]["mileage"]["rentalMileage"] == 100
    assert [s["rlAvailable"] for s in result["stations"]] == [True, False, False, False]
    assert all(s["predictionAvailable"] for s in result["stations"])
    assert sum(len(c["stations"]) for c in result["centers"]) == 4


def test_forecast_only_for_missing_operations_or_no_policy():
    policy = Joint()
    result = send(EXAMPLES["missing"]["request"], models(policy))
    assert not policy.seen
    assert result["stations"] == EXAMPLES["missing"]["response"]["stations"]
    assert result["policyVersion"] is None
    assert (
        result["centers"][0]["stations"]
        == EXAMPLES["missing"]["response"]["centers"][0]["stations"]
    )
    result = send(EXAMPLES["full"]["request"], models(region="daejeon"))
    assert result["stations"][0]["mileage"] is None
    assert result["stations"][0]["predictionAvailable"]
    with pytest.raises(ValueError, match="서울"):
        models(policy, region="daejeon")


def test_none_zero_trucks_and_zero_inventory_are_observations():
    data = deepcopy(EXAMPLES["full"]["request"])
    data["stations"][0]["normalInventory"] = 0
    data["centers"][0].update(
        activeTruckCount=0, normalLoad=0, damagedLoad=0, freeCapacity=0
    )
    result = send(data, models(Joint(TruckIntervention.NONE, Mileage.NONE)))
    s = result["stations"][0]
    assert s["predictions"]["30"]["inventory"] == -3
    assert (
        s["rlAvailable"]
        and s["mileage"] == EXAMPLES["none"]["response"]["stations"][0]["mileage"]
    )
    task = result["centers"][0]["stations"][0]
    assert (
        task["truckAction"] == "NONE"
        and task["truckTargetInventory"] is None
        and task["recommendedQty"] == 0
    )


def test_infeasible_range_still_returns_fractional_demand_and_no_policy():
    predictor = FixedDemandPredictor(
        StationForecast(Demand(20.25, 0), Demand(1.5, 0), Demand(0, 1.25))
    )
    result = send(EXAMPLES["full"]["request"], models(Joint(), predictor))
    assert not result["centers"]
    s = result["stations"][0]
    assert s["predictions"]["120"] == {
        "rental": 21.75,
        "return": 1.25,
        "inventory": -18.5,
    }
    assert s["mileage"] is None and not s["rlAvailable"]


def test_no_substitution_across_tenants_dates_or_forecast_lengths():
    body = EXAMPLES["full"]["request"]
    short = FixedDemandPredictor(StationForecast(DEMAND.first_30m, DEMAND.next_30m))
    for data, config in (
        (body, models(predictor=short)),
        (body, models(day=date(2026, 1, 1))),
        ({**body, "tenantId": "002"}, models()),
        (EXAMPLES["targets"]["request"], models()),
    ):
        result = send(data, config)
        assert result["forecastVersion"] is result["policyVersion"] is None
        assert not result["centers"] and result["stations"][0]["predictions"] is None


def test_seoul_loader_requires_explicit_validated_scope(tmp_path):
    with pytest.raises(ValueError, match="함께"):
        seoul_app(
            drive=tmp_path,
            model_c=tmp_path,
            day=date(2025, 7, 2),
            tenant_id="001",
            policy_f="test",
        )
