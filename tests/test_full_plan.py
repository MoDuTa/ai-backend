"""실제 FastAPI 경계에서 엔진의 누적 전망과 정책 목표를 대조한다."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime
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


@pytest.mark.parametrize(
    "offer,rental,returned",
    [
        (Mileage.NONE, 0, 0),
        (Mileage.RENTAL_100, 100, 0),
        (Mileage.RENTAL_200, 200, 0),
        (Mileage.RETURN_100, 0, 100),
        (Mileage.RETURN_200, 0, 200),
    ],
)
def test_full_plan_preserves_direction_and_amount(offer, rental, returned):
    result = send(EXAMPLES["full"]["request"], models(Joint(mileage=offer)))
    assert result["stations"][0]["mileage"] == {
        "rentalMileageEnabled": rental > 0,
        "rentalMileage": rental,
        "returnMileageEnabled": returned > 0,
        "returnMileage": returned,
    }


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
    # 현 API 계약에서 잔액은 미확인 상태이며 제안과 실제 지급은 구분한다.
    assert not hasattr(policy.seen[0], "budget")
    assert result["stations"][0]["mileage"]["returnMileage"] == 100
    assert send(pair["request"], config) == result
    changed = send(pair["request"], models(policy, version="forecast-2"))
    assert changed["policyId"] != result["policyId"]
    assert changed["centers"][0]["planId"] != center["planId"]


def test_long_versions_keep_retry_and_saved_plan_ids():
    long_version = "model/" + "a" * 64
    config = models(Joint(), version=long_version)
    config = replace(config, joint=replace(config.joint, version=long_version))

    full_request = EXAMPLES["full"]["request"]
    full = send(full_request, config)
    assert send(full_request, config) == full
    assert full["forecastVersion"] != full["policyVersion"]
    for field in ("forecastVersion", "policyVersion"):
        assert 0 < len(full[field]) <= 40
    center = full["centers"][0]

    request = deepcopy(EXAMPLES["targets"]["request"])
    request["centers"][0]["currentPlan"] = {
        "planId": center["planId"],
        "validFrom": center["validFrom"],
        "validUntil": center["validUntil"],
        "stations": [
            {
                key: station[key]
                for key in (
                    "stationId",
                    "minInventory",
                    "targetInventory",
                    "maxInventory",
                )
            }
            for station in center["stations"]
        ],
    }
    targets = send(request, config)
    assert send(request, config) == targets
    assert targets["centers"][0]["planId"] == center["planId"]
    for field in ("forecastVersion", "policyVersion"):
        assert targets[field] == full[field]

    revised = send(request, replace(config, forecast_version=long_version + "b"))
    assert revised["forecastVersion"] != targets["forecastVersion"]
    assert revised["policyId"] != targets["policyId"]
    assert revised["centers"][0]["planId"] == center["planId"]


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
    # 최근 대여량 일부만 누락된 103은 유효하다. 센터·작업 미수신은 계속 제외한다.
    assert list(policy.seen[0].ranges) == ["101", "103"]
    assert result["stations"][0]["mileage"]["rentalMileage"] == 100
    assert result["stations"][2]["mileage"]["rentalMileage"] == 100
    assert [s["rlAvailable"] for s in result["stations"]] == [True, False, True, False]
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
        (EXAMPLES["targets"]["request"], models(day=date(2026, 1, 1))),
    ):
        result = send(data, config)
        assert result["forecastVersion"] is result["policyVersion"] is None
        assert not result["centers"] and result["stations"][0]["predictions"] is None


def test_seoul_model_c_reads_both_training_set_layouts(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from test_prediction_horizons import make_month

    from ai_backend.training.prediction_horizons import PredictionHorizon
    from ai_backend.training.train_model_c import Selection, train_model_c

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    horizon = PredictionHorizon(120)
    training = tmp_path / "training"
    for month, last in [(1, 31), (2, 29)]:
        make_month(training, datetime(2024, month, last, 21), horizon.targets)
    model = train_model_c(
        training,
        tmp_path / "models",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02", 120),
        settings={"rounds": 2, "num_threads": 1, "min_data_in_leaf": 2},
        tracking_dir=tmp_path / "tracking",
    )

    # 한쪽 경로만 존재하는 독립된 Drive에서 같은 요청과 월별 피처로 대조한다.
    request = EXAMPLES["full"]["request"]
    at = datetime.fromisoformat(request["baseTime"]).replace(tzinfo=None)
    month = at.strftime("%Y-%m")
    results = []
    for name, layout in (
        ("legacy", "training_sets"),
        ("regional", "regions/seoul/training_sets"),
    ):
        drive = tmp_path / name
        folder = horizon.dataset_root(drive / layout) / "features-base" / month
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps({"month": month, "max_minutes": 120, "dataset_id": "sample"}),
            encoding="utf-8",
        )
        pq.write_table(
            pa.table(
                {
                    "station_no": [request["stations"][0]["stationId"]],
                    "prediction_at_kst": [at],
                    "slot_10min": [at.hour * 6 + at.minute // 10],
                }
            ),
            folder / "features.parquet",
        )
        app = seoul_app(drive=drive, day=at.date(), tenant_id="001", model_c=model)
        with TestClient(app) as client:
            response = client.post("/api/v1/tenants/001/predict", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["forecastVersion"]
        assert result["stations"][0]["predictions"]["120"] is not None
        results.append(result)
    assert results[0] == results[1]


def test_seoul_loader_requires_explicit_validated_scope(tmp_path):
    with pytest.raises(ValueError, match="함께"):
        seoul_app(
            drive=tmp_path,
            model_c=tmp_path,
            day=date(2025, 7, 2),
            tenant_id="001",
            policy_f="test",
        )


@pytest.mark.parametrize(
    "trained, selected, accepted",
    [
        ("model-c:model-1", "average", False),
        ("model-c:model-1", "model-2", False),
        ("model-c:model-1", "model-1", True),
        ("past-avg-v2", "average", True),
        ("past-avg-v1", "average", False),
        ("past-avg-v2", "model-1", False),
        (None, "model-1", False),
    ],
)
def test_seoul_app_matches_policy_to_loaded_predictor(
    tmp_path, monkeypatch, trained, selected, accepted
):
    from types import SimpleNamespace

    import pandas as pd

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.api import seoul
    from ai_backend.rebalancing import policy_checkpoints
    from ai_backend.rebalancing.adapters import seoul as adapter
    from ai_backend.rebalancing.adapters import seoul_average
    from ai_backend.rebalancing.evaluation import supervised

    # 같은 경로에 다른 모델이 있어도 로드한 실물의 식별자를 비교한다.
    forecast = SimpleNamespace(
        metadata={"model": selected, "sha256": "features"},
        profiles_sha256="profile",
        inference_mode="fixed-v1",
    )
    monkeypatch.setattr(
        supervised, "ModelCSource", lambda *args: lambda *a, **kw: forecast
    )
    monkeypatch.setattr(seoul_average, "load_seoul_average", lambda *args: forecast)
    monkeypatch.setattr("torch.set_num_threads", lambda count: None)
    model = SimpleNamespace(
        layout=SimpleNamespace(station_ids=["101"], center_ids=["C01"])
    )
    spec = {
        "policy": {"policy": "F"},
        "inputs": {
            "days": {
                "2025-01-01": {
                    "predictor": "DailyForecast"
                    if selected != "average"
                    else "HistoricalAveragePredictor",
                    "lead_minutes": 0,
                }
            }
        },
    }
    if trained is not None:
        spec["predictor_version"] = trained
    record = {"spec": spec, "steps": 10, "sha256": {"policy.pt": "policy"}}
    monkeypatch.setattr(
        policy_checkpoints,
        "load_recorded_policy",
        lambda run, *, purpose: (model, record),
    )
    points = pd.DataFrame({"latitude": [37.5], "longitude": [127.0]}, index=["101"])
    monkeypatch.setattr(adapter, "_basis", lambda *args: ("2025-07", points))
    monkeypatch.setattr(seoul, "PredictionService", lambda tenants: tenants["001"])
    monkeypatch.setattr(seoul, "create_app", lambda models: models)
    config = {
        "drive": tmp_path,
        "day": date(2025, 7, 2),
        "tenant_id": "001",
        "policy_f": "trial",
        "validated_centers": {"101": "C01"},
    }
    if selected == "average":
        config["predictor"] = "average"
    else:
        config["model_c"] = tmp_path / "same-path"
    if not accepted:
        with pytest.raises(ValueError, match="정책 F 학습"):
            seoul_app(**config)
        return
    loaded = seoul_app(**config)
    assert loaded.joint is not None
    assert loaded.forecast_version == (
        "past-avg-v2/2025-07-02/profile"
        if selected == "average"
        else "model-1/features"
    )


def test_targets_match_spec_with_only_two_periods_and_restore_pending_work():
    pair = EXAMPLES["targets"]
    data = deepcopy(pair["request"])
    work = data["centers"][0]["stations"][0]
    work.update(inProgress=True, arrivalProtected=True, pendingPickupQty=2)
    predictor = FixedDemandPredictor(StationForecast(Demand(5, 3), Demand(4, 5)))
    policy = Joint()
    config = models(policy, predictor)
    result = send(data, config)
    assert result["stations"] == pair["response"]["stations"]
    assert result["centers"] == pair["response"]["centers"]
    assert result["policyUntil"] == pair["response"]["policyUntil"]
    assert (result["forecastVersion"], result["policyVersion"]) == ("forecast-1", "F-1")
    (obs,) = policy.seen
    s = obs.snapshot.by_station["101"]
    assert (s.pending_delivery, s.pending_pickup) == (4, 2)
    assert s.in_progress and s.arrival_protected
    assert s.next_eta.isoformat() == work["nextEta"]
    assert obs.range_status["101"] == "operating"
    assert send(data, config) == result


def test_targets_keep_supplied_bands_and_all_unchanged_actions_by_center():
    data = deepcopy(EXAMPLES["targets"]["request"])
    first = data["centers"][0]
    first["currentPlan"]["stations"][0].update(minInventory=8, targetInventory=14)
    second = deepcopy(first)
    second.update(centerId="C02")
    second["currentPlan"]["planId"] = "another"
    second["currentPlan"]["stations"][0].update(stationId="102", maxInventory=16)
    second["stations"][0].update(stationId="102")
    data["centers"].append(second)
    data["stations"].append(
        {
            **data["stations"][0],
            "stationId": "102",
            "centerId": "C02",
            "normalInventory": 20,
        }
    )
    policy = Joint()
    config = models(policy, scope={"101": "C01", "102": "C02"})
    result = send(data, config)
    (obs,) = policy.seen
    assert all(f.last_60m is None for f in obs.forecasts.values())
    assert all(p.after_120m is None for p in obs.projections.values())
    assert all(set(s["predictions"]) == {"30", "60"} for s in result["stations"])
    # 적정 14대를 기준으로 절반을 이동하고 수거 목표는 최대 16대로 제한한다.
    a, b = result["centers"]
    assert a["stations"] == [
        {"stationId": "101", "truckAction": "DELIVERY", "truckTargetInventory": 9}
    ]
    assert b["stations"] == [
        {"stationId": "102", "truckAction": "PICKUP", "truckTargetInventory": 16}
    ]
    assert [a["planId"], b["planId"]] == ["C01-20270109-0800", "another"]
    data["centers"].reverse()
    data["stations"].reverse()
    assert send(data, config)["policyId"] == result["policyId"]
    data.update(requestId="0820", policySeq=44, baseTime="2027-01-09T08:20:00+09:00")
    for center in data["centers"]:
        center["snapshotAt"] = data["baseTime"]
    latest = send(data, config)
    assert latest["centers"] == result["centers"]
    assert latest["policyId"] != result["policyId"]


def test_targets_keep_current_internal_120_and_age_without_exposing_third_window():
    from ai_backend.rebalancing.observations import encode_observation

    data = deepcopy(EXAMPLES["targets"]["request"])
    data["centers"][0]["snapshotAt"] = "2027-01-09T08:08:00+09:00"
    predictor = FixedDemandPredictor(DEMAND)
    predictor.internal_120m = True
    policy = Joint()
    result = send(data, models(policy, predictor))
    city = encode_observation(policy.seen[0])
    assert city.active.tolist() == [True]
    row = city.joined()[0]
    assert row[20:26].tolist() == [6, 3, 3, 5, 5, 9]
    assert row[31:36].tolist() == [1, 1, 1, 0, 1]
    assert row[48] == pytest.approx(0.2)
    assert set(result["stations"][0]["predictions"]) == {"30", "60"}


def test_targets_none_with_zero_trucks_is_distinct_from_missing_operations():
    data = deepcopy(EXAMPLES["targets"]["request"])
    center = data["centers"][0]
    center.update(activeTruckCount=0, normalLoad=0, damagedLoad=0, freeCapacity=0)
    center["stations"][0].update(pendingDeliveryQty=0, nextEta=None)
    policy = Joint(TruckIntervention.NONE, Mileage.NONE)
    config = models(policy)
    result = send(data, config)
    assert policy.seen[0].snapshot.centers[0].active_trucks == 0
    assert result["stations"][0]["rlAvailable"]
    assert (
        result["stations"][0]["mileage"]
        == EXAMPLES["none"]["response"]["stations"][0]["mileage"]
    )
    assert result["centers"][0]["stations"] == [
        {"stationId": "101", "truckAction": "NONE", "truckTargetInventory": None}
    ]
    data["centers"] = [
        {
            "centerId": "C01",
            "operationsAvailable": False,
            "currentPlan": center["currentPlan"],
        }
    ]
    missing = send(data, config)
    assert len(policy.seen) == 1
    assert missing["centers"] == [] and missing["policyVersion"] is None
    station = missing["stations"][0]
    assert station["predictionAvailable"] and not station["rlAvailable"]
    assert station["mileage"] is None


def test_targets_only_for_observed_stations_with_forecast_and_existing_band():
    data = deepcopy(EXAMPLES["targets"]["request"])
    center = data["centers"][0]
    work = center["stations"]
    bands = center["currentPlan"]["stations"]
    # 102는 신규 관측, 103은 예측 누락, 104는 이번 회차에 재고 미수신이다.
    for key in ("102", "103", "104"):
        work.append({**work[0], "stationId": key})
        if key != "102":
            bands.append({**bands[0], "stationId": key})
        if key != "104":
            data["stations"].append({**data["stations"][0], "stationId": key})
    policy = Joint()
    predictor = FixedDemandPredictor(
        by_station={"101": DEMAND, "102": DEMAND, "104": DEMAND}
    )
    scope = {s["stationId"]: "C01" for s in work}
    result = send(data, models(policy, predictor, scope=scope))
    assert list(policy.seen[0].ranges) == ["101"]
    assert [
        (s["stationId"], s["predictionAvailable"], s["rlAvailable"])
        for s in result["stations"]
    ] == [("101", True, True), ("102", True, False), ("103", False, False)]
    assert [s["stationId"] for s in result["centers"][0]["stations"]] == ["101"]


def test_recovered_plan_updates_until_boundary_then_requires_new_full_plan():
    policy = Joint()
    config = models(policy)
    recovery = send(EXAMPLES["recovery"]["request"], config)
    center = recovery["centers"][0]
    current = {key: center[key] for key in ("planId", "validFrom", "validUntil")}
    current["stations"] = [
        {
            k: s[k]
            for k in ("stationId", "minInventory", "targetInventory", "maxInventory")
        }
        for s in center["stations"]
    ]
    data = deepcopy(EXAMPLES["targets"]["request"])
    data["centers"][0]["currentPlan"] = current
    data.update(baseTime="2027-01-09T09:50:00+09:00", policySeq=53, requestId="0950")
    data["centers"][0]["snapshotAt"] = data["baseTime"]
    result = send(data, config)
    assert result["centers"][0]["planId"] == current["planId"]
    assert result["policyUntil"] == current["validUntil"]
    data.update(baseTime=current["validUntil"], policySeq=54, requestId="1000")
    with TestClient(create_app(PredictionService({"001": config}))) as client:
        invalid = client.post("/api/v1/tenants/001/predict", json=data)
        assert invalid.status_code == 422
        assert len(policy.seen) == 2
        data["planType"] = "FULL_PLAN"
        del data["centers"][0]["currentPlan"]
        response = client.post("/api/v1/tenants/001/predict", json=data)
        assert response.status_code == 200
        new = response.json()["centers"][0]
        assert new["planId"] != current["planId"]
        assert new["validUntil"] == "2027-01-09T12:00:00+09:00"


@pytest.mark.parametrize(
    "change",
    [
        {"predictor": "DynamicForecast"},
        {"forecast_inference": "dynamic-v1"},
        {"predictor": None},
        {"lead_minutes": 2},
        {"lead_minutes": None},
    ],
)
def test_matching_model_id_cannot_hide_incompatible_day(change):
    from ai_backend.api.seoul import _check_forecast_contract
    from ai_backend.rebalancing.evaluation.supervised import DailyForecast

    fixed = DailyForecast(date(2025, 7, 2), [], {})
    row = {
        "predictor": "DailyForecast",
        "lead_minutes": 0,
        "forecast_inference": "fixed-v1",
    }
    spec = {"inputs": {"days": {"2025-01-01": row, "2025-01-02": dict(row)}}}
    _check_forecast_contract(spec, "model-c:model-1", fixed)
    spec["inputs"]["days"]["2025-01-02"].update(change)
    with pytest.raises(ValueError, match="예측 방식|관측 마감"):
        _check_forecast_contract(spec, "model-c:model-1", fixed)


def test_api_rejects_two_minute_cutoff_on_either_side():
    from ai_backend.api.seoul import _check_forecast_contract
    from ai_backend.rebalancing.evaluation.supervised import DailyForecast

    spec = {
        "inputs": {
            "days": {"2025-01-01": {"predictor": "DailyForecast", "lead_minutes": 0}}
        }
    }
    fixed = DailyForecast(date(2025, 7, 2), [], {"feature_period": {"lead_minutes": 2}})
    with pytest.raises(ValueError, match="관측 마감"):
        _check_forecast_contract(spec, "model-c:model-1", fixed)
    spec["experiment"] = {"lead_minutes": 2}
    with pytest.raises(ValueError, match="관측 마감"):
        _check_forecast_contract(spec, "past-avg-v2", None)
