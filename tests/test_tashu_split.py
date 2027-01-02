"""운영 묶음을 활성화하지 않는 대전 split-v2 로컬 연동 검산."""

from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import pytest
from test_split_api import AT, deployed, payload

from ai_backend.api.independent_runtime import _forecast
from ai_backend.inference.split import Stations, TruckRequest, mileage_results, respond
from ai_backend.inference.split_truck import TashuComparison, truck_results
from ai_backend.rebalancing.contracts import Mileage, TruckIntervention
from ai_backend.rebalancing.engine.network import ReturnLimit
from ai_backend.rebalancing.engine.operating import operating_basis
from ai_backend.rebalancing.fieldops.routing_settings import DispatchCadence
from ai_backend.rebalancing.fieldops.shifts import tashu_schedule
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.regions import TASHU_DEPOT

SOURCE = "ST0003"
SERVICE = "service-1"


def case(kind="mileage", *, at=AT, stock=0, workers=1, targets=False):
    runtime = replace(
        deployed("002"),
        center_map={"center": TASHU_DEPOT},
        truck=Mock(return_value={SOURCE: TruckIntervention.NONE}),
    )
    runtime.average.internal_120m = False
    row = payload(kind, "002", at=at, targets=targets)
    station = row["stations"][0]
    station["normalInventory"] = stock
    station["snapshotAt"] = (at - timedelta(minutes=2)).isoformat()
    station["receivedAt"] = (at - timedelta(minutes=1)).isoformat()
    if kind == "truck":
        center = row["centers"][0]
        center["activeTruckCount"] = workers
        if not workers:
            center.update(normalLoad=0, damagedLoad=0, freeCapacity=0)
        if targets:
            center["currentPlan"].update(
                validFrom=at.replace(hour=at.hour // 2 * 2, minute=0).isoformat(),
                validUntil=at.replace(hour=at.hour // 2 * 2 + 2, minute=0).isoformat(),
            )
    request = (TruckRequest if kind == "truck" else Stations).model_validate(row)
    inputs = request.bind_runtime(runtime)
    config = TashuComparison(
        tashu_schedule("TRK-02"),
        DispatchCadence.R1,
        "I00",
        operating_basis(inputs.snapshot.stations),
    )
    return runtime, request, inputs, config


@pytest.mark.parametrize(
    ("hour", "stock", "expected"),
    [(1, 11, Mileage.NONE), (1, 0, Mileage.RETURN_200), (5, 11, Mileage.RENTAL_200)],
)
def test_rule_and_fallback_are_distinct(hour, stock, expected):
    runtime, request, inputs, config = case(at=AT.replace(hour=hour), stock=stock)
    assert inputs.snapshot.observation_cutoff == AT.replace(hour=hour) - timedelta(
        minutes=2
    )
    state, error = _forecast(
        inputs, runtime.average, True, runtime, historical=True, operating=config
    )
    assert error is None
    normal = ForecastMileage().decide(config.bind(state))[SOURCE].mileage
    assert normal == expected
    runtime.mileage.offers.return_value = {SOURCE: Mileage.NONE}
    assert mileage_results(runtime, inputs, operating=config)[SERVICE][:2] == (
        "E0-A",
        None,
    )
    runtime.mileage.offers.side_effect = ValueError("synthetic")
    fallback = mileage_results(runtime, inputs, operating=config)
    assert fallback[SERVICE][:2] == ("C", "MILEAGE_FALLBACK")
    value = fallback[SERVICE][2]
    assert (value.rental_mileage, value.return_mileage) == (
        normal.rental_points,
        normal.return_points,
    )
    runtime.average.predict.side_effect = ValueError("synthetic")
    failed = mileage_results(runtime, inputs, operating=config)
    assert not failed
    reply = respond("mileage", request, runtime, inputs, failed)
    assert reply.stations[0].mileage.reason == "NO_MILEAGE_POLICY"


def test_local_tashu_uses_operating_month_for_capacity():
    runtime, _, inputs, config = case(at=AT.replace(day=1, hour=0))
    month = (inputs.snapshot.at - timedelta(hours=1)).strftime("%Y-%m")
    replace(config, basis={month: config.basis}).check(runtime, inputs)
    with pytest.raises(ValueError, match="기준판"):
        replace(
            config, basis={inputs.snapshot.at.strftime("%Y-%m"): config.basis}
        ).check(runtime, inputs)


def test_calendar_only_on_explicit_local_paths():
    rt, _, inputs, c = case(at=AT.replace(hour=1), stock=12)
    rt.mileage.offers.return_value = {SOURCE: Mileage.RENTAL_200}
    assert mileage_results(rt, inputs)[SERVICE][2].rental_mileage == 200
    result = mileage_results(rt, inputs, operating=c)[SERVICE]
    assert result[1] == "MILEAGE_FALLBACK" and result[2].rental_mileage == 0
    rt.mileage.offers.return_value = {SOURCE: Mileage.RETURN_100}
    assert mileage_results(rt, inputs, operating=c)[SERVICE][2].return_mileage == 100
    with pytest.raises(ValueError, match="후보망"):
        mileage_results(
            replace(
                rt, offer_network=replace(rt.offer_network, limit=ReturnLimit.RACKS)
            ),
            inputs,
            operating=c,
        )
    with pytest.raises(ValueError, match="기준판"):
        mileage_results(rt, inputs, operating=replace(c, basis="bad"))


@pytest.mark.parametrize(
    ("hour", "workers", "expected"),
    [(0, 1, 4), (1, 1, 0), (7, 1, 4), (8, 0, 0), (12, 1, 0), (15, 1, 8), (18, 1, 0)],
)
def test_t_schedule_and_active_count(hour, workers, expected):
    rt, req, inputs, c = case(
        "truck", at=AT.replace(hour=hour), workers=workers, targets=hour % 2 == 1
    )
    results = truck_results(req, rt, inputs, operating=c)
    if expected:
        state = rt.truck.call_args.args[0]
        assert state.rostered_trucks[TASHU_DEPOT] == expected
        assert state.snapshot.centers[0].active_trucks == workers
        assert state.offer_network is None and state.tashu_operating
        assert results[SERVICE][:2] == ("T", None)
    else:
        rt.truck.assert_not_called()
        assert results[SERVICE][0] != "T"
        if hour == 1:
            assert results[SERVICE][1] == "OFF_SHIFT"
            assert inputs.bands[SOURCE].target == 4
    rt.mileage.offers.assert_not_called()


def test_intermediate_truck_decision_never_forces_t():
    rt, req, inputs, c = case("truck", at=AT.replace(hour=0, minute=10), targets=True)
    first = replace(c, cadence=DispatchCadence.R4)
    truck_results(req, rt, inputs, operating=first)
    rt.truck.assert_not_called()
    state, _ = _forecast(
        inputs, rt.average, False, rt, historical=True, operating=first
    )
    assert state.ranges[SOURCE].target == 4 and not state.range_plans
    rt.truck.side_effect = RuntimeError("synthetic")
    result = truck_results(req, rt, inputs, operating=c)
    assert result[SERVICE][:2] == ("RULE", "TRUCK_FALLBACK")


@pytest.mark.parametrize("second", [0, 1])
def test_daily_station_publication_separate_from_operating_day(second):
    from io import BytesIO

    from ai_backend.api.independent_artifacts import split_stations
    from ai_backend.inference.stations import StationStore

    at = AT.replace(hour=4)
    previous = at - timedelta(days=1)
    client = Mock()
    items = []
    for when, capacity in ((previous, 10), (at, 12)):
        key = f"stations/002/{when.date()}.csv"
        items.append(
            {
                "Key": key,
                "ETag": str(capacity),
                "LastModified": when.replace(
                    hour=3, minute=50, second=second if when == at else 0
                ),
            }
        )
    client.get_paginator.return_value.paginate.return_value = [{"Contents": items}]

    def read(*, Key, IfMatch, Bucket):
        row = f"stationId,stationNo,centerId,capacity,latitude,longitude,changedAt\n{SERVICE},{SOURCE},center,{IfMatch},36,127,{previous.replace(hour=0).isoformat()}\n"
        raw = row.encode()
        return {"Body": BytesIO(raw), "ContentLength": len(raw)}

    client.get_object.side_effect = read
    store = StationStore("002")
    store.refresh(client, "local", now=at)

    def refs(time):
        table = store.select(time)
        return split_stations(
            table, time - timedelta(minutes=2), {"center": TASHU_DEPOT}, {SOURCE}
        )[0]

    for hour in (0, 1, 3):
        assert refs(at.replace(hour=hour))[SERVICE].capacity == 10
    current = refs(at)
    assert current[SERVICE].capacity == (10 if second else 12)
    rt, req, _, _ = case(at=at)
    mapped = req.bind_runtime(replace(rt, stations=current))
    assert mapped.held == ({} if second else {SERVICE: "CAPACITY_MISMATCH"})


@pytest.mark.parametrize("kind", ["E0-A", "T"])
def test_current_release_cannot_activate_operating_bundle(monkeypatch, kind):
    from ai_backend.api import independent_artifacts as loaders

    # 체크포인트 자체의 검증과 운영 묶음의 승인 범위를 별도로 검사한다.
    validate = Mock()
    monkeypatch.setattr(loaders, "check_checkpoint", validate)
    record = {
        "spec": {"execution": {"calendar": "operating"}, "policy": {"policy": kind}}
    }
    with pytest.raises(ValueError, match="운영 묶음"):
        loaders._check_service_checkpoint(record, "daejeon")
    validate.assert_called_once_with(record, "daejeon", "main")
    record["spec"]["execution"].clear()
    loaders._check_service_checkpoint(record, "daejeon")
    loaders._check_service_checkpoint(record, "seoul")


def test_bad_tashu_observation_is_held_before_next_round():
    rt = deployed("002")
    at = AT.replace(hour=1)
    raw = payload("mileage", "002", at=at)
    raw["stations"][0]["snapshotAt"] = (at - timedelta(minutes=1)).isoformat()
    raw["stations"][0]["receivedAt"] = at.isoformat()
    req = Stations.model_validate(raw)
    inputs = req.bind_runtime(rt)
    assert inputs.snapshot.stations[0].inventory is None
    row = (
        respond("mileage", req, rt, inputs, mileage_results(rt, inputs))
        .stations[0]
        .mileage
    )
    assert not row.available and row.reason == "INVENTORY_UNAVAILABLE"
    raw.update(
        baseTime=(at + timedelta(minutes=10)).isoformat(), policySeq=2, requestId="next"
    )
    next_request = Stations.model_validate(raw)
    assert next_request.bind_runtime(rt).snapshot.stations[0].inventory == 0


def test_replay_separates_normal_rule_and_delegation():
    from ai_backend.rebalancing.evaluation.independent_decisions import DecisionAudit

    rule = {"status": "offer", "action": "return_100", "reason": "rule"}
    zero = {"status": "forced_zero", "action": 0, "reason": "at_target"}
    check = DecisionAudit("T")
    check.replay(AT, {"a": {"C": rule, "T": zero}}, {"a"})
    summary = check.summary()["components"]
    assert summary["C"]["application"]["day"]["success"] == 1
    assert summary["T"]["application"]["day"]["opportunities"] == 0
    for bad in (
        {"C": {**rule, "reason": "MILEAGE_FALLBACK"}, "T": zero},
        {"C": rule, "T": {**zero, "status": "delegated"}},
        {"C": rule, "T": {**zero, "status": "voluntary_zero"}},
        {"C": rule},
    ):
        with pytest.raises(ValueError):
            check.replay(AT, {"a": bad}, {"a"})
    assert check.summary()["components"] == summary


def test_legacy_replay_exception_not_applied_to_operating_environment():
    from ai_backend.rebalancing.evaluation.recording import _event_version

    current = {
        "policy": "T",
        "region": "daejeon",
        "calendar": "operating",
        "environment_version": "daejeon-independent-01h-v1",
    }
    prior = {"environment_version": "city-day-v11"}
    assert _event_version(current, prior) == current
    legacy = {k: v for k, v in current.items() if k != "calendar"}
    assert _event_version(legacy, prior)["environment_version"] == "city-day-v11"
