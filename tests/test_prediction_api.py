"""모두타 AI 추론 API v1.0 검토안의 여섯 예시와 지자체 전역 계약."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_backend.api.main import ServiceUnavailable, create_app, unsupported

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
URL = "/api/v1/tenants/001/predict"


def send(payload, provider=None):
    with TestClient(create_app(provider) if provider else create_app()) as client:
        return client.post(URL, json=payload)


@pytest.mark.parametrize("name", SAMPLES)
def test_openapi_examples(name):
    pair = SAMPLES[name]
    result = send(pair["request"], lambda request: pair["response"])
    assert result.status_code == 200
    assert result.json() == pair["response"]


def test_openapi_and_errors():
    with TestClient(create_app()) as client:
        op = client.get("/openapi.json").json()["paths"][
            URL.replace("001", "{tenantId}")
        ]["post"]
        assert op["operationId"] == "predictTenant"
        assert set(op["responses"]) == {"200", "400", "422", "500", "503"}
        assert (
            op["requestBody"]["content"]["application/json"]["schema"]["discriminator"][
                "propertyName"
            ]
            == "planType"
        )
        for raw in (b"{", b"\xff", b""):
            bad = client.post(
                URL, content=raw, headers={"content-type": "application/json"}
            )
            assert bad.status_code == 400
            assert (
                bad.json()["code"] == "INVALID_JSON" and bad.json()["requestId"] is None
            )
        wrong = client.post(URL.replace("001", "1"), json=SAMPLES["full"]["request"])
        assert wrong.status_code == 422
        assert wrong.json()["field"] == "tenantId"


def change(body, path, value):
    fields = path.split(".")
    for key in fields[:-1]:
        body = body[int(key) if isinstance(body, list) else key]
    body[fields[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("requestId", " "),
        ("tenantId", 1),
        ("policySeq", -1),
        ("policySeq", True),
        ("baseTime", "2027-01-09T08:11:00+09:00"),
        ("baseTime", "2027-01-08T23:10:00Z"),
        ("baseTime", "2027-01-09T08:10:00.0000001+09:00"),
        ("stations.0.capacity", 0),
        ("stations.0.normalInventory", None),
        ("stations.0.normalInventory", -1),
        ("stations.0.operating", 1),
        ("stations.0.rentals", [0, 1]),
        ("stations.0.returns", [0, -1, 5]),
        ("stations.0.rentals", [4, None, 2]),
        ("stations.0.centerId", "unknown"),
        ("stations.0.snapshotAt", "2027-01-09T08:10:01+09:00"),
        ("centers", []),
        ("centers.0.operationsAvailable", 1),
        ("centers.0.operationsAvailable", False),
        ("centers.0.activeTruckCount", "0"),
        ("centers.0.planVersion", -3),
        ("centers.0.snapshotAt", "2027-01-09T08:10:01+09:00"),
        ("centers.0.stations.0.pendingPickupQty", -1),
        ("centers.0.currentPlan.validUntil", "2027-01-09T08:10:00+09:00"),
        ("centers.0.currentPlan.validFrom", "2027-01-09T08:20:00+09:00"),
        ("centers.0.currentPlan.stations.0.maxInventory", 21),
        ("centers.0.currentPlan.stations.0.minInventory", 11),
        ("planType", "FULL_PLAN"),
        ("extra", "unexpected"),
    ],
)
def test_invalid_input_not_sent_to_model(path, value):
    data = deepcopy(SAMPLES["targets"]["request"])
    change(data, path, value)
    response = send(data, lambda _: pytest.fail("invalid input reached inference"))
    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_REQUEST"
    assert not response.json()["retryable"]
    if path == "stations.0.rentals":
        assert response.json()["field"] == "stations[0].rentals"


def test_duplicate_and_foreign_center():
    for path in (
        "stations",
        "centers",
        "centers.0.stations",
        "centers.0.currentPlan.stations",
    ):
        data = deepcopy(SAMPLES["targets"]["request"])
        rows = data
        for part in path.split("."):
            rows = rows[0] if part == "0" else rows[part]
        rows.append(rows[0])
        assert send(data).status_code == 422
    data = deepcopy(SAMPLES["targets"]["request"])
    data["centers"].append({**data["centers"][0], "centerId": "C02"})
    assert send(data).status_code == 422
    data["centers"].pop()
    del data["centers"][0]["currentPlan"]
    assert send(data).status_code == 422


def test_unobserved_is_not_zero_and_operations_are_independent_of_plan():
    data = deepcopy(SAMPLES["partial"]["request"])
    data["stations"][1].update(normalInventory=0)
    data["stations"].reverse()
    data["centers"][0].update(
        activeTruckCount=0, normalLoad=0, damagedLoad=0, freeCapacity=0
    )
    seen = []

    def predict(req):
        seen.append(req.snapshot())
        return SAMPLES["partial"]["response"]

    result = send(data, predict)
    assert result.status_code == 200
    assert [s["stationId"] for s in result.json()["stations"]] == ["102", "101"]
    snapshot = seen[0]
    assert list(snapshot.by_station) == ["101", "102"]
    assert snapshot.centers[0].active_trucks == 0
    row = snapshot.by_station["102"]
    assert (
        row.inventory == 0
        and row.recent_10m.rentals == 3
        and row.recent_30m.rentals is None
    )
    assert snapshot.by_station["101"].pending_delivery == 4
    assert snapshot.by_station["101"].recent_60m.rentals == 12
    data["stations"].pop(0)
    data["centers"] = [
        {
            "centerId": "C01",
            "operationsAvailable": False,
            "currentPlan": data["centers"][0]["currentPlan"],
        }
    ]

    def missing(req):
        seen.append(req.snapshot())
        return unsupported(req)

    assert send(data, missing).status_code == 200
    assert seen[-1].centers[0].active_trucks is None
    assert seen[-1].stations[0].pending_delivery is None
    assert "102" not in seen[-1].by_station


@pytest.mark.parametrize(
    ("name", "path", "value"),
    [
        ("full", "policySeq", 99),
        ("full", "requestId", "other"),
        ("full", "tenantId", "1"),
        ("full", "policyUntil", "2027-01-09T10:00:00+09:00"),
        ("full", "centers", []),
        ("full", "stations", []),
        ("full", "stations.0.centerId", "C00"),
        ("full", "centers.0.validUntil", "2027-01-09T09:00:00+09:00"),
        ("full", "centers.0.stations.0.minInventory", 11),
        ("full", "centers.0.stations.0.recommendedQty", 3),
        ("full", "centers.0.stations.0.truckTargetInventory", 14),
        ("full", "stations.0.predictions.30.inventory", 0),
        ("full", "stations.0.mileage.rentalMileage", 100),
        ("full", "stations.0.rlAvailable", False),
        ("full", "stations.0.predictions", None),
        ("full", "policyVersion", None),
        ("none", "centers.0.stations.0.truckTargetInventory", 0),
        ("targets", "centers.0.planId", "other"),
        ("targets", "centers.0.stations.0.recommendedQty", 2),
        ("targets", "stations.0.predictions.120", {}),
    ],
)
def test_malformed_result_is_not_a_success(name, path, value):
    payload = deepcopy(SAMPLES[name]["response"])
    change(payload, path, value)
    response = send(SAMPLES[name]["request"], lambda _: payload)
    assert response.status_code == 500
    assert response.json()["code"] == "INFERENCE_ERROR"


def test_ineligible_and_unavailable():
    payload = deepcopy(SAMPLES["full"]["request"])
    payload["stations"][0]["operating"] = False
    result = SAMPLES["full"]["response"]
    assert send(payload, lambda _: result).status_code == 500
    missing = SAMPLES["missing"]["request"]
    assert (
        send(
            missing, lambda _: {**result, "requestId": missing["requestId"]}
        ).status_code
        == 500
    )

    def unavailable(_):
        raise ServiceUnavailable("internal")

    response = send(payload, unavailable)
    assert response.status_code == 503
    assert response.json()["retryable"] and "internal" not in response.text


def test_citywide_contract_and_duplicate_or_misplaced_results():
    data = deepcopy(SAMPLES["full"]["request"])
    data["centers"] = [
        {"centerId": str(i), "operationsAvailable": False} for i in range(6)
    ]
    data["stations"] = [
        {
            **data["stations"][0],
            "stationId": f"{i:05d}",
            "centerId": str(i % 6),
            "normalInventory": i % 30,
        }
        for i in reversed(range(3000))
    ]
    result = send(data).json()
    assert result == send(data).json()
    assert all(
        not r["predictionAvailable"]
        and not r["rlAvailable"]
        and r["mileage"] is None
        and r["predictions"] is None
        for r in result["stations"]
    )
    assert [(r["stationId"], r["centerId"]) for r in result["stations"]] == [
        (r["stationId"], r["centerId"]) for r in data["stations"]
    ]
    for corrupted in (
        result["stations"][:-1],
        result["stations"] + [result["stations"][0]],
        [{**result["stations"][0], "centerId": "1"}, *result["stations"][1:]],
    ):
        assert (
            send(
                data, lambda _, rows=corrupted: {**result, "stations": rows}
            ).status_code
            == 500
        )
