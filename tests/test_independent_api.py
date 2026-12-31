"""운영 DB를 쓰지 않는 v2 계약 검사. 지자체·시간·장애 경계를 합성한 자료다."""

import secrets
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from ai_backend.api.independent import (
    IndependentRuntime,
    StationRef,
    create_independent_app,
)
from ai_backend.rebalancing.contracts import (
    Demand,
    Mileage,
    StationForecast,
    TruckIntervention,
)
from ai_backend.rebalancing.engine.citizens import OfferNetwork
from ai_backend.rebalancing.engine.network import ReturnLimit

AT = datetime(2024, 2, 29, 8, 0, tzinfo=timezone(timedelta(hours=9)))
SLOT = timedelta(minutes=10)
TOKEN = secrets.token_hex()
URL = "/api/v2/tenants/001/predict"


def body(tenant="001", at=AT, *, seq=1, targets=False):
    observed = (at - timedelta(minutes=4)).isoformat()
    received = (at - timedelta(minutes=3)).isoformat()
    work = {
        "stationId": "service-1",
        "pendingDeliveryQty": 3,
        "pendingPickupQty": 0,
        "inProgress": True,
        "arrivalProtected": True,
        "nextEta": (at + SLOT).isoformat(),
    }
    center = {
        "centerId": "center",
        "operationsAvailable": True,
        "snapshotAt": observed,
        "receivedAt": received,
        "planVersion": 1,
        "activeTruckCount": 1,
        "normalLoad": 3,
        "damagedLoad": 0,
        "freeCapacity": 12,
        "stations": [work],
    }
    if targets:
        center["currentPlan"] = {
            "planId": "keep-this-plan",
            "validFrom": AT.isoformat(),
            "validUntil": (AT + timedelta(hours=2)).isoformat(),
            "stations": [
                {
                    "stationId": "service-1",
                    "minInventory": 1,
                    "targetInventory": 4,
                    "maxInventory": 7,
                }
            ],
        }
    return {
        "tenantId": tenant,
        "requestId": f"req-{seq}",
        "policySeq": seq,
        "bundleVersion": "bundle-1",
        "baseTime": at.isoformat(),
        "planType": "TRUCK_TARGETS" if targets else "FULL_PLAN",
        "stations": [
            {
                "stationId": "service-1",
                "centerId": "center",
                "operating": True,
                "snapshotAt": observed,
                "receivedAt": received,
                "capacity": 10,
                "normalInventory": 0,
                "rentals": [0, 1, None],
                "returns": [0, 1, 2],
            }
        ],
        "centers": [center],
    }


def runtime(tenant="001"):
    source = "101" if tenant == "001" else "ST0003"
    demand = StationForecast(Demand(2, 1), Demand(1, 2), Demand(3, 4))
    forecast, average, mileage = Mock(), Mock(), Mock()
    forecast.predict.return_value = {source: demand}
    average.predict.return_value = {source: StationForecast(*([Demand(1, 1)] * 3))}
    mileage.offers.return_value = {source: Mileage.RETURN_100}
    return IndependentRuntime(
        region="seoul" if tenant == "001" else "daejeon",
        version="bundle-1",
        stations={"service-1": StationRef(source, "center", 10)},
        forecast=forecast,
        average=average,
        mileage=mileage,
        calendar_years=frozenset({AT.year}),
        offer_network=OfferNetwork({}, ReturnLimit.UNLIMITED),
    )


def client_for(bundle, at=AT, *, clock=None):
    def resolve(tenant):
        return bundle

    app = create_independent_app(resolve, token=TOKEN, clock=clock or (lambda: at))
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


def first(client, payload, *, url=URL):
    response = client.post(url, json=payload)
    assert response.status_code == 200, response.text
    return response.json()["stations"][0]


@pytest.mark.parametrize("tenant", ["001", "002"])
@pytest.mark.parametrize("targets", [False, True])
def test_forecast_mileage_truck_independent_results(tenant, targets):
    at = AT + SLOT if targets else AT
    payload = body(tenant, at, targets=targets)
    rt = runtime(tenant)
    with client_for(rt, at) as client:
        station = first(client, payload, url=URL.replace("001", tenant))
    assert station["stationId"] == "service-1"
    for key in ("forecast", "mileage", "truck"):
        item = station[key]
        assert item["available"] is True
        assert item["version"] == rt.version
        assert item["validFrom"] == at.isoformat()
        assert item["validUntil"] == (at + SLOT).isoformat()
    forecast = station["forecast"]["value"]
    assert forecast["30"] == {"rental": 2, "return": 1, "inventory": -1}
    assert forecast["60"] == {"rental": 3, "return": 3, "inventory": 0}
    assert ("120" in forecast) != targets
    assert station["mileage"]["policy"] == "E0-A"
    assert station["mileage"]["value"]["returnMileage"] == 100
    view = rt.mileage.offers.call_args.args[0]
    assert view.cutoff == at - timedelta(minutes=2)
    assert view.stations[0].station_no == rt.stations["service-1"].source_id
    assert view.stations[0].inventory == 0
    assert not hasattr(view.stations[0], "pending_delivery")
    assert not hasattr(view, "forecasts")
    truck = station["truck"]["value"]
    assert station["truck"]["policy"] == "RULE"
    assert truck["interventionPercent"] is None
    assert truck["truckAction"] == "DELIVERY"
    # 이미 배정한 3대는 FieldOps 쪽에서 필요량 계산 시 한 번만 뺀다.
    assert truck["truckTargetInventory"] == (4 if targets else 5)
    if targets:
        assert truck["planId"] == "keep-this-plan"
        assert truck["planUntil"] == (AT + timedelta(hours=2)).isoformat()


@pytest.mark.parametrize("value", [None, False, "late", "omitted"])
def test_truck_status_and_forecast_outage_do_not_leak_to_mileage(value):
    rt = runtime()
    rt.forecast.predict.side_effect = RuntimeError("secret internal path")
    before = body()
    after = body()
    if value is None:
        after.pop("centers")
    elif value is False:
        after["centers"] = [{"centerId": "center", "operationsAvailable": False}]
    elif value == "late":
        after["centers"][0]["receivedAt"] = (AT - timedelta(minutes=2)).isoformat()
    else:
        after["centers"][0]["stations"] = []
    with client_for(rt) as client:
        original = first(client, before)
    with client_for(rt) as client:
        degraded = first(client, after)
    assert not degraded["forecast"]["available"]
    assert not degraded["truck"]["available"]
    assert degraded["truck"]["value"] is None
    assert degraded["mileage"] == original["mileage"]
    assert rt.mileage.offers.call_args_list[0] == rt.mileage.offers.call_args_list[1]


def test_missing_operating_calendar_only_disables_e0a():
    rt = replace(runtime(), calendar_years=frozenset({AT.year - 1}))
    assert rt.missing_at(AT) == ["calendar"]
    with client_for(rt) as client:
        assert client.get("/readyz/001").status_code == 503
        row = first(client, body())
    rt.mileage.offers.assert_not_called()
    assert row["mileage"]["policy"] == "C"
    assert row["truck"]["available"] and row["forecast"]["available"]
    with client_for(replace(rt, average=None)) as client:
        assert not first(client, body())["mileage"]["available"]


def test_mileage_and_truck_fallback_never_read_each_other_or_the_service_forecast():
    rt = runtime()
    rt.mileage.offers.side_effect = ValueError("wrong feature order")
    truck = Mock(side_effect=RuntimeError("unsupported"))
    payload = body()
    with client_for(replace(rt, truck=truck)) as client:
        row = first(client, payload)
    assert row["mileage"]["policy"] == "C"
    assert row["mileage"]["value"]["returnMileage"] == 200
    assert row["truck"]["policy"] == "RULE"
    assert row["truck"]["reason"] == "TRUCK_FALLBACK"
    state = truck.call_args.args[0]
    assert not hasattr(state, "budget")
    assert state.snapshot.by_station["101"].pending_delivery == 3
    assert state.forecasts["101"].first_30m.rentals == 1
    with client_for(replace(rt, average=None)) as client:
        row = first(client, payload)
    assert not row["mileage"]["available"]
    assert not row["truck"]["available"]
    assert row["forecast"]["available"]


def test_explicit_zero_is_not_delegation_or_a_missing_decision():
    rt = runtime()
    rt.mileage.offers.return_value = {"101": Mileage.NONE}
    payload = body()
    payload["stations"][0]["normalInventory"] = 4
    with client_for(
        replace(rt, truck=lambda state: {"101": TruckIntervention.NONE})
    ) as client:
        station = first(client, payload)
    assert station["truck"]["policy"] == "T"
    assert station["truck"]["value"]["interventionPercent"] == 0
    assert station["truck"]["value"]["truckAction"] == "NONE"
    assert station["mileage"]["available"]
    assert station["mileage"]["value"]["rentalMileage"] == 0


@pytest.mark.parametrize("tenant", ["001", "002"])
@pytest.mark.parametrize("remaining", [None, 0, 50, 1000])
def test_legacy_budget_is_ignored_and_mileage_only_proposes(tenant, remaining):
    rt = runtime(tenant)
    payload = body(tenant)
    url = URL.replace("001", tenant)
    with client_for(rt) as client:
        legacy = dict(payload, budget={"month": "2024-01", "remaining": remaining})
        response = client.post(url, json=legacy)
        assert response.status_code == 200
        result = response.json()
        assert client.post(url, json=payload).json() == result
    rt.mileage.offers.assert_called_once()
    assert "budgetStatus" not in result and "budgetVersion" not in result
    row = result["stations"][0]
    assert row["forecast"]["available"] and row["truck"]["available"]
    assert row["mileage"]["available"] and row["mileage"]["policy"] == "E0-A"
    assert row["mileage"]["value"] == {"rentalMileage": 0, "returnMileage": 100}


def test_partial_stale_station_sorted_by_id_preserves_other_inputs():
    rt = runtime()
    rt = replace(
        rt, stations={**rt.stations, "service-2": StationRef("099", "center", 10)}
    )
    payload = body()
    payload["stations"].append(
        {
            **payload["stations"][0],
            "stationId": "service-2",
            "receivedAt": (AT - timedelta(minutes=2)).isoformat(),
        }
    )
    with client_for(rt) as client:
        result = client.post(URL, json=payload).json()["stations"]
    assert [row["stationId"] for row in result] == ["service-2", "service-1"]
    assert not any(
        result[0][key]["available"] for key in ("forecast", "mileage", "truck")
    )
    assert result[1]["mileage"]["available"]
    assert rt.mileage.offers.call_args.args[0].stations[0].inventory is None


def test_expired_plan_stops_truck_only():
    at = AT + timedelta(hours=2)
    with client_for(runtime(), at) as client:
        row = first(client, body(at=at, targets=True))
    assert not row["truck"]["available"]
    assert row["truck"]["reason"] == "PLAN_UNAVAILABLE"
    assert row["forecast"]["available"] and row["mileage"]["available"]


def test_resolved_bundle_and_result_are_pinned_across_concurrent_retries():
    rt = runtime()
    resolve = Mock(return_value=rt)
    app = create_independent_app(resolve, token=TOKEN, clock=lambda: AT)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: first(client, body()), range(4)))
        assert results.count(results[0]) == 4
        rt.mileage.offers.assert_called_once()
        resolve.assert_called_once()
        resolve.return_value = replace(rt, version="new")
        assert first(client, body()) == results[0]
        conflict = body()
        conflict["stations"][0]["normalInventory"] = 1
        assert client.post(URL, json=conflict).status_code == 409
        assert client.post(URL, json=body(seq=2)).status_code == 409
        assert (
            client.post(URL, json=body(seq=2) | {"bundleVersion": "new"}).status_code
            == 409
        )


def test_tenant_order_and_retry_timing():
    now = [AT]
    with client_for(runtime(), clock=lambda: now[0]) as client:
        first(client, body())
        first(client, body(seq=2))
        assert client.post(URL, json=body()).status_code == 409
        assert (
            client.post(URL, json=body(seq=3) | {"requestId": "req-1"}).status_code
            == 409
        )
        now[0] = AT + SLOT
        assert client.post(URL, json=body(seq=2)).status_code == 409
        now[0] = AT - timedelta(minutes=3)
        assert client.post(URL, json=body(seq=4)).status_code == 409


def test_retry_expiring_during_reservation_is_not_returned(monkeypatch):
    from ai_backend.api.independent import _Sequence

    now = [AT]
    original = _Sequence.reserve

    def late_reserve(self, request):
        result = original(self, request)
        now[0] = AT + SLOT
        return result

    with client_for(runtime(), clock=lambda: now[0]) as client:
        first(client, body())
        now[0] = AT + SLOT - timedelta(microseconds=1)
        monkeypatch.setattr(_Sequence, "reserve", late_reserve)
        response = client.post(URL, json=body())
        assert response.status_code == 409
        assert response.json()["detail"] == "INVALID_SLOT"


def test_late_response_is_never_published():
    now = [AT]
    rt = runtime()

    def late(view):
        now[0] = AT + SLOT
        return {"101": Mileage.RENTAL_100}

    rt.mileage.offers.side_effect = late
    with client_for(rt, clock=lambda: now[0]) as client:
        assert client.post(URL, json=body()).status_code == 409


def test_invalid_sequence_does_not_displace_previous_response():
    rt = runtime()
    invalid = body(seq=999)
    invalid["stations"][0]["capacity"] = 1
    with client_for(rt) as client:
        original = first(client, body())
        assert client.post(URL, json=invalid).status_code == 422
        assert first(client, body()) == original
        rt.mileage.offers.assert_called_once()
        assert first(client, body(seq=2))["forecast"]["available"]


def test_explicitly_missing_stock_is_not_treated_as_zero():
    payload = body()
    payload["stations"][0]["normalInventory"] = None
    with client_for(runtime()) as client:
        row = first(client, payload)
    for name in ("forecast", "mileage", "truck"):
        assert row[name]["reason"] == "INVENTORY_UNAVAILABLE"
        assert row[name]["value"] is None


def test_off_shift_keeps_the_plan_but_suppresses_dispatch():
    early = AT.replace(hour=6)
    truck = Mock()
    with client_for(replace(runtime(), truck=truck), early) as client:
        row = first(client, body(at=early))
    assert row["truck"]["reason"] == "OFF_SHIFT"
    assert row["truck"]["value"]["planUntil"] == AT.isoformat()
    assert row["truck"]["value"]["truckAction"] == "NONE"
    assert row["mileage"]["available"]
    truck.assert_not_called()


def test_server_timeout_discards_late_results(monkeypatch):
    rt = runtime()
    timer = [0.0]
    monkeypatch.setattr("ai_backend.api.independent.monotonic", lambda: timer[0])

    def too_slow(view):
        timer[0] += 30
        return {"101": Mileage.NONE}

    rt.mileage.offers.side_effect = too_slow
    with client_for(rt) as client:
        assert client.post(URL, json=body()).status_code == 503
        rt.mileage.offers.side_effect = None
        assert first(client, body())["mileage"]["value"]["returnMileage"] == 100


def test_readiness_rechecks_first_region_after_second_crosses_cutoff():
    now = AT
    seoul = runtime()
    daejeon = runtime("002")
    seoul.forecast.ready_at.side_effect = lambda slot: slot != AT

    def resolve(tenant):
        nonlocal now
        if tenant == "001":
            return seoul
        now = AT + SLOT
        return daejeon

    app = create_independent_app(resolve, token=TOKEN, clock=lambda: now)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        result = client.get("/readyz")
    assert result.status_code == 200
    assert result.json()["tenants"]["001"]["ready"]
    seoul.forecast.ready_at.assert_called_with(AT + SLOT)


def test_readiness_stops_if_retry_also_crosses_cutoff():
    now = AT
    rt = runtime()

    def resolve(tenant):
        nonlocal now
        now += SLOT
        return rt

    app = create_independent_app(resolve, token=TOKEN, clock=lambda: now)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        result = client.get("/readyz/001")
    assert result.status_code == 503
    assert result.json() == {"ready": False, "reason": "TIMEOUT"}
    assert now == AT + 2 * SLOT


def test_liveness_readiness_auth_and_tenant_containment():
    rt = runtime()
    resolve = Mock(return_value=rt)
    with TestClient(
        create_independent_app(resolve, token=TOKEN, clock=lambda: AT)
    ) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 401
        assert client.post(URL, json=body()).status_code == 401
        resolve.assert_not_called()
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        assert client.get("/readyz/001").status_code == 200
        assert client.get("/readyz/002").status_code == 503
        assert client.get("/readyz").status_code == 503
        assert client.post(URL, json=body(tenant="002")).status_code == 422
        assert (
            client.post(URL.replace("001", "002"), json=body(tenant="002")).status_code
            == 503
        )
        resolve.side_effect = RuntimeError(TOKEN)
        result = client.post(URL, json=body())
        assert result.status_code == 503
        assert TOKEN not in result.text
        resolve.side_effect = None
        assert client.post(URL, json=body()).status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stations.0.stationId", "missing"),
        ("stations.0.centerId", "another"),
        ("centers.0.stations.0.stationId", "other"),
        ("stations.0.capacity", 9),
        ("stations.0.snapshotAt", "2024-02-29T08:00:00Z"),
        ("stations.0.rentals", [1, 0, 1]),
        ("centers.0.operationsAvailable", 1),
        ("baseTime", "2024-02-29T08:00:01+09:00"),
    ],
)
def test_invalid_contract(field, value):
    request = deepcopy(body())
    path = field.split(".")
    node = request
    for element in path[:-1]:
        node = node[int(element) if element.isdecimal() else element]
    node[path[-1]] = value
    with client_for(runtime()) as client:
        assert client.post(URL, json=request).status_code == 422


def contract_examples():
    examples = {}
    for tenant, case in (
        ("001", "full"),
        ("001", "targets"),
        ("002", "full"),
        ("002", "targets"),
        ("002", "late_receipt"),
    ):
        targets = case == "targets"
        at = AT + SLOT if targets else AT
        payload = body(tenant, at, targets=targets)
        bundle = runtime(tenant)
        if case == "late_receipt":
            bundle = replace(
                bundle,
                stations={
                    **bundle.stations,
                    "service-2": StationRef("099", "center", 10),
                },
            )
            payload["stations"].append(
                {
                    **payload["stations"][0],
                    "stationId": "service-2",
                    "receivedAt": (at - timedelta(minutes=2)).isoformat(),
                }
            )
        url = URL.replace("001", tenant)
        with client_for(bundle, at) as client:
            response = client.post(url, json=payload)
            assert response.status_code == 200, response.text
            examples[f"{tenant}_{case}"] = {
                "url": url,
                "request": payload,
                "response": response.json(),
            }
    return examples


def test_legacy_budget_is_the_only_ignored_extension():
    rt = runtime()
    with client_for(rt) as client:
        payload = body()
        assert client.post(URL, json={**payload, "extraBudget": 10}).status_code == 422
        expected = client.post(URL, json=payload)
        assert expected.status_code == 200
        for value in (None, 100, "legacy", [], {"balance": 10}):
            retry = client.post(URL, json={**payload, "budget": value})
            assert retry.status_code == 200 and retry.json() == expected.json()
    rt.mileage.offers.assert_called_once()


def test_documented_independent_contract():
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "docs" / "inference"
    schema = create_independent_app(lambda _: None, token=TOKEN).openapi()
    request = schema["components"]["schemas"]["IndependentRequest"]
    assert request["additionalProperties"] is False
    assert "budget" not in request["required"]
    assert request["properties"]["budget"]["deprecated"] is True
    for name, expected in (("openapi", schema), ("examples", contract_examples())):
        doc = (folder / f"{name}-v2.json").read_text(encoding="utf8")
        assert TOKEN not in doc
        assert json.loads(doc) == expected


def test_seoul_full_plan_compromise_is_bounded_and_does_not_replace_current_plan():
    rt = runtime()
    rt.average.predict.return_value = {
        "101": StationForecast(Demand(8, 0), Demand(0, 12), Demand(0, 0))
    }
    with client_for(rt) as client:
        work = first(client, body())["truck"]["value"]
    # L=10, U=4. 양쪽 최대 위반 3대, 완화 폭 1대.
    assert (work["minInventory"], work["targetInventory"], work["maxInventory"]) == (
        6,
        7,
        8,
    )
    with client_for(rt, AT + SLOT) as client:
        work = first(client, body(at=AT + SLOT, targets=True))["truck"]["value"]
    assert (work["minInventory"], work["targetInventory"], work["maxInventory"]) == (
        1,
        4,
        7,
    )
    rt.average.predict.return_value = {
        "101": StationForecast(Demand(8, 0), Demand(0, 12))
    }
    with client_for(rt) as client:
        assert first(client, body())["truck"]["reason"] == "RANGE_UNAVAILABLE"
