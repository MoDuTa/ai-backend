from dataclasses import replace
from datetime import date, datetime, time, timedelta

import pytest
from test_vehicle_routing import AT, B, setup

from ai_backend.rebalancing.fieldops.routing_settings import routing_settings
from ai_backend.rebalancing.fieldops.snapshot import DispatchInput, compare_snapshot


def test_repartition_fresh_only_and_replay_preserves_original():
    from ai_backend.rebalancing.evaluation.routing_metrics import replay
    from ai_backend.rebalancing.fieldops.planning import Visit

    engine, fleet, _ = setup((B,), normal=7)
    captured = []
    fleet.capture = captured.append
    engine.step()
    case = DispatchInput.loads(captured[0])
    assert [v.pickup for v in case.pending] == [5, 3, 2]
    fixed = replace(case.settings, split_mode="fixed")
    original = Visit("old", case.center, B.station_no, pickup=1)
    extra = replace(case, pending=[*case.pending, original])
    changed = extra.with_strategy(fixed)
    assert [v.pickup for v in changed.pending] == [5, 5, 1]
    assert changed.pending[-1] == original
    assert changed.with_strategy(case.settings) == extra
    assert case.dumps() == captured[0]
    assert replay(captured[0], fixed)["normal_unassigned"] == 5
    assert replay(captured[0], case.settings)["normal_unassigned"] == 2
    with pytest.raises(ValueError, match="신규 작업"):
        replace(case, generated_count=None).with_strategy(fixed)


def test_split_setting_compatibility_and_mismatch():
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import (
        dispatch_record,
        evaluation_dispatch,
    )
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings

    cfg = DispatchSettings("R06", "R3")
    routes = {"routing": cfg.routing.input_signature(), "cadence": "R3"}
    days = {"2025-01-02": {"routes": routes}}
    record = dispatch_record(days, cfg)
    del record["routing"]["split_mode"], routes["routing"]["split_mode"]
    spec = {"inputs": {"days": days}, "dispatch": record}
    assert evaluation_dispatch(spec)[0] == cfg
    fixed = replace(cfg, split_mode="fixed")
    with pytest.raises(ValueError, match="선택한 배차"):
        dispatch_record(days, fixed)
    routes["routing"]["split_mode"] = "fixed"
    with pytest.raises(ValueError, match="학습 입력"):
        evaluation_dispatch(spec)
    spec["dispatch"] = dispatch_record(days, fixed)
    assert (
        evaluation_dispatch(spec)[0]
        == DispatchSettings.from_training_days(days)
        == fixed
    )
    with pytest.raises(ValueError, match="분할"):
        replace(cfg, split_mode="other")
    with pytest.raises(ValueError, match="5대"):
        replace(fixed.routing, split=3)


def test_t08_preset_is_fixed_in_live_and_saved_dispatch():
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import (
        dispatch_record,
        recorded_dispatch,
    )
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings

    choice = DispatchSettings("T08")
    assert choice.routing == replace(
        routing_settings("R06"),
        candidate_limit=432,
        partial_candidate_limit=108,
        partial_ms=100,
        split_mode="fixed",
    )
    assert choice.cadence.value == "R1"
    with pytest.raises(ValueError, match="고정 5대"):
        DispatchSettings("T08", split_mode="adaptive")
    days = {"day": {"routes": {"routing": choice.routing.input_signature()}}}
    record = dispatch_record(days, None)
    assert (
        recorded_dispatch(record) == DispatchSettings.from_training_days(days) == choice
    )
    record["routing"]["split_mode"] = "adaptive"
    with pytest.raises(ValueError, match="고정 5대"):
        recorded_dispatch(record)


def test_identical_pre_solver_snapshot_and_comparison():
    engine, fleet, truck = setup(service_seconds=45)
    truck.skipped_until["other"] = AT + timedelta(minutes=30)
    captured = []
    fleet.capture = captured.append
    engine.step()
    case = DispatchInput.loads(captured[0])
    assert case.dumps() == captured[0]
    assert case.trucks[0].normal == 8 and truck.normal == 0
    assert case.strategy(routing_settings("R03")).service_seconds == 45
    strategies = {
        key: replace(routing_settings(key), solution_limit=1, full_ms=100)
        for key in ("R01", "R02")
    }
    results = compare_snapshot(captured[0], strategies)
    for routes, status in results.values():
        assert status == "ok"
        assert sum(v.delivery for v in routes["T"]) == 8
    assert case.dumps() == captured[0]
    with pytest.raises(ValueError):
        DispatchInput.loads("{}")


def test_identical_previous_fallback():
    engine, fleet, _ = setup(service_seconds=500)
    captured = []
    fleet.capture = captured.append
    engine.step()
    engine.step()
    case = DispatchInput.loads(captured[-1])

    def fail(*args):
        raise TimeoutError

    routes, status = case.plan(case.settings, fail)
    assert status == "timeout" and routes == case.previous and routes["T"]


def test_live_and_replayed_quality_and_budget():
    from ai_backend.rebalancing.evaluation.routing_metrics import (
        distribution,
        measure,
        replay,
        summarize,
    )

    engine, fleet, _ = setup(normal=3)
    captured = []
    live = []
    fleet.capture = captured.append
    fleet.measure = lambda *args: live.append(measure(*args))
    engine.step()
    row = replay(captured[0], fleet.settings)
    assert row["normal_unassigned"] == live[0]["normal_unassigned"] == 5
    assert row["visits"] == live[0]["visits"]
    assert 0 <= row["search_ms"] <= row["elapsed_ms"]
    assert row["capacity_violations"] == row["protection_violations"] == 0
    assert summarize([row, dict(row, status="timeout")])["timeout_rate"] == 0.5
    assert summarize([])["failure_rate"] is None
    assert distribution(range(1, 21))["p95"] == 19


def test_emergency_delivery_while_opposite_pickup_is_protected():
    from test_vehicle_routing import A

    from ai_backend.rebalancing.contracts import InventoryRange
    from ai_backend.rebalancing.engine import Trip
    from ai_backend.rebalancing.evaluation.routing_metrics import measure, replay
    from ai_backend.rebalancing.fieldops import Direction

    # 10분 경계 직전까지 4대를 수거한 뒤 시민 11명이 나머지를 대여한다.
    trips = tuple(
        Trip(
            str(i),
            AT + timedelta(seconds=580 + i),
            AT + timedelta(hours=1),
            "101",
            "101",
        )
        for i in range(11)
    )
    engine, fleet, truck = setup(
        (replace(A, inventory=15),),
        normal=0,
        locations={"101": (37.5, 127.016)},
        ranges={"101": InventoryRange(5, 10, 12)},
        trips=trips,
    )
    captured, live = [], []
    fleet.capture = captured.append
    fleet.measure = lambda *args: live.append(measure(*args))
    first = engine.step()
    assert first.snapshot.by_station["101"].inventory == 0
    assert truck.route[0].started and truck.route[0].pickup == 1
    check = engine.step().dispatch_checks[0]
    assert check.direction == Direction.DELIVERY
    assert {"emergency", "started", "wait_for_completion"} <= set(check.override_reason)
    assert check.after[0][1].pickup == 1
    for row in (live[-1], replay(captured[-1], fleet.settings)):
        assert row["urgent_requested"] == check.requested_quantity == 10
        assert row["urgent_unassigned"] == check.unassigned_quantity == 10
        assert row["normal_requested"] == 0
        assert row["protection_violations"] == 0


def test_held_visits_cannot_offset_another_station_or_direction():
    from ai_backend.rebalancing.evaluation.routing_metrics import replay
    from ai_backend.rebalancing.fieldops.goals import Need
    from ai_backend.rebalancing.fieldops.planning import Visit

    engine, fleet, _ = setup()
    raw = []
    fleet.capture = raw.append
    engine.step()
    case = replace(
        DispatchInput.loads(raw[0]),
        trucks=[],
        previous={},
        pending=[],
        needs={
            "101": Need("emergency", delivery=1),
            "102": Need("emergency", delivery=5),
        },
        held=(
            Visit("a", "C01", "101", delivery=4),
            Visit("b", "C01", "102", pickup=3),
            Visit("c", "C01", "102", delivery=2),
        ),
    )
    row = replay(case.dumps(), fleet.settings)
    assert row["urgent_requested"] == 6
    assert row["urgent_unassigned"] == 3


def test_fieldops_shared_contract():
    import json
    from datetime import datetime
    from pathlib import Path

    from ai_backend.rebalancing.contracts import InventoryRange, StationState
    from ai_backend.rebalancing.evaluation.routing_metrics import replay
    from ai_backend.rebalancing.fieldops.goals import Direction, TruckGoal, normal_need
    from ai_backend.rebalancing.fieldops.shifts import EMERGENCY_PERCENT

    data = json.loads(
        (
            Path(__file__).resolve().parents[2] / "docs/simulation/fieldops-cases.json"
        ).read_bytes()
    )
    at = datetime.fromisoformat(data["at"])
    for item in data["cases"]:
        station = StationState("101", "C", data["racks"], item["stock"], True)
        need = normal_need(
            station,
            InventoryRange(**data["bounds"]),
            TruckGoal(at, at, Direction[data["goal"]], None),
            at,
            pending_delivery=0,
            pending_pickup=0,
            emergency_percent=EMERGENCY_PERCENT[item["region"]],
        )
        assert (need.source, need.delivery, need.pickup) == (
            item["source"],
            item["delivery"],
            item["pickup"],
        )
    cfg = data["routing"]
    from test_vehicle_routing import A

    engine, fleet, _ = setup(
        (replace(A, inventory=10 + cfg["pickup"]),),
        normal=cfg["normal"],
        damaged=cfg["damaged"],
        locations={"101": tuple(cfg["station"])},
        ranges={"101": InventoryRange(5, 10, 12)},
    )
    fleet.depots["C01"] = tuple(cfg["origin"])
    raw = []
    fleet.capture = raw.append
    engine.step()
    for preset in ("R01", "R02", "R03", "R04"):
        row = replay(
            raw[0], replace(routing_settings(preset), full_ms=100, solution_limit=5)
        )
        expected = cfg["expected"]
        assert row["normal_unassigned"] == expected["unassigned"]
        assert (
            row["normal_requested"] - row["normal_unassigned"] == expected["assigned"]
        )
        assert row["planned_m"] == expected["round_trip_m"]
        assert row["max_duration_s"] == expected["duration_seconds"]


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("version", ["city-day-v10", "city-day-v11"])
def test_prior_emergency_thresholds_replay_only(region, version):
    from ai_backend.rebalancing.evaluation.recording import _event_version
    from ai_backend.rebalancing.version import (
        CHECKPOINT_SCHEMA,
        check_checkpoint,
        execution_version,
    )

    current = execution_version(region, "main", "average", "F")
    previous = dict(current, environment_version=version)
    assert _event_version(current, previous) == previous
    with pytest.raises(ValueError, match="실행 판본"):
        check_checkpoint(
            {
                "schema": CHECKPOINT_SCHEMA,
                "spec": {
                    "region": region,
                    "purpose": "main",
                    "policy": {"policy": "F"},
                    "predictor_version": "average",
                    "execution": previous,
                },
            },
            region,
        )


@pytest.mark.parametrize("kind", ["E", "F"])
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"inputs": None},
        {"inputs": []},
        {"inputs": {}},
        {"inputs": {"days": {}}},
        {"inputs": {"days": {"2026-01-01": None}}},
    ],
)
def test_execution_version_checked_before_invalid_daily_inputs(kind, fields):
    from ai_backend.rebalancing.version import (
        CHECKPOINT_SCHEMA,
        check_checkpoint,
        execution_version,
    )

    current = execution_version("seoul", "main", "average", kind)
    spec = {
        "region": "seoul",
        "purpose": "main",
        "policy": {"policy": kind},
        "predictor_version": "average",
        "execution": dict(current, environment_version="city-day-v11"),
        **fields,
    }
    record = {"schema": CHECKPOINT_SCHEMA, "spec": spec}
    with pytest.raises(ValueError, match="실행 판본"):
        check_checkpoint(record, "seoul")
    spec["execution"] = current
    with pytest.raises(ValueError, match="날짜별 학습 입력"):
        check_checkpoint(record, "seoul")


def _synthetic_area(monkeypatch, region):
    from ai_backend.rebalancing import regions
    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.contracts import (
        Demand,
        NetworkSnapshot,
        StationForecast,
        StationState,
    )
    from ai_backend.rebalancing.predictors import FixedDemandPredictor

    area = regions.get_region(region)
    locations = {str(i): (37.5, 127 + i * 0.001) for i in range(area.centers + 1)}
    stations = tuple(
        StationState(k, None, 20, 80 if k == "0" else 0, True) for k in locations
    )

    def load_day(drive, day, cache):
        start = datetime.combine(day, time(), tzinfo=AT.tzinfo)
        return CityDay(
            day.strftime("%Y-%m"),
            NetworkSnapshot(start, stations),
            locations,
            (),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
            region=region,
        )

    forecast = FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3))
    forecast.profiles_sha256 = "example"
    inputs = regions.RegionalInputs(load_day, lambda *_: forecast, "example")
    monkeypatch.setitem(regions._REGIONS, region, replace(area, inputs=lambda: inputs))
    return area


@pytest.mark.parametrize(
    ("region", "day", "percent"),
    [("seoul", "2025-10-11", 400), ("daejeon", "2026-08-15", 400)],
)
def test_real_solver_roundtrip_on_synthetic_city(
    tmp_path, monkeypatch, region, day, percent
):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.routing_comparison import (
        Comparison,
        compare,
        read_result,
    )
    from ai_backend.rebalancing.evaluation.validation import Settings

    monkeypatch.chdir(tmp_path)
    area = _synthetic_area(monkeypatch, region)
    split = load_registered_split(region)
    publish_date_split(tmp_path, split)
    cfg = Settings("C", date.fromisoformat(day), "average", 10, region=region)
    plan = Comparison(
        cfg, cfg.day, {k: routing_settings(k) for k in ("R02", "R03", "T08")}
    )
    report = compare(tmp_path, plan, progress=lambda _: None)
    assert report["sources"][day]["policy"]["date_split"] == split.identity()
    assert report["sources"][day]["config"]["emergency_percent"] == percent
    assert len(report["rows"]) == 3
    assert all(r["routing"]["attempts"] for r in report["rows"])
    assert read_result(region, report["id"])["count"] == 3
    with pytest.raises(ValueError, match="변경"):
        path = area.directory("routing") / report["id"] / (day + ".jsonl.gz")
        path.write_bytes(b"invalid")
        compare(tmp_path, plan, resume=report["id"])


def test_resume_mixed_validation_and_training_days(tmp_path, monkeypatch):
    from threading import Event

    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.periods import PeriodConflict
    from ai_backend.rebalancing.evaluation.routing_comparison import Comparison, compare
    from ai_backend.rebalancing.evaluation.validation import Settings

    monkeypatch.chdir(tmp_path)
    _synthetic_area(monkeypatch, "seoul")
    publish_date_split(tmp_path, load_registered_split("seoul"))
    start = Settings("C", date(2025, 10, 10), "average", 10)
    plan = Comparison(
        start,
        date(2025, 10, 11),
        {k: routing_settings(k) for k in ("R02", "R03")},
        samples=0,
    )
    for cfg in (
        replace(start, purpose="main"),
        replace(start, preset="E", predictor="model-c"),
    ):
        with pytest.raises(PeriodConflict):
            replace(plan, start=cfg)
    stop = Event()

    def interrupt(message):
        if message.startswith("3/4"):
            stop.set()

    partial = compare(tmp_path, plan, stop=stop, progress=interrupt)
    assert len(partial["rows"]) == 2
    result = compare(tmp_path, plan, resume=partial["id"])
    assert [(r["day"], r["strategy"]) for r in result["rows"]] == [
        (day.isoformat(), key) for day in plan.days for key in plan.strategies
    ]


def test_cut_unreachable_tail_even_without_duty_limit():
    from ai_backend.rebalancing.fieldops.planning import Visit
    from ai_backend.rebalancing.fieldops.routing import within_shift

    _, fleet, truck = setup(normal=3, service_seconds=3600)
    route = tuple(Visit(str(i), "C01", "101", delivery=1) for i in range(3))
    assert (
        within_shift(
            truck, route, AT, fleet.locations, fleet.depots["C01"], fleet.settings
        )
        == route[:2]
    )
