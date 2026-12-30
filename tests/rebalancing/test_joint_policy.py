"""관측 슬롯·센터 연결·공동 정책과 실제 시뮬레이션 경계의 계약 검사."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    PolicyDecision,
    StationAction,
    StationForecast,
    StationState,
    TruckIntervention,
    Usage,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.engine.events import EventKind
from ai_backend.rebalancing.engine.mileage import policy_points
from ai_backend.rebalancing.fieldops import Visit
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
from ai_backend.rebalancing.joint_policy import ActionSpace, BatchedPolicy
from ai_backend.rebalancing.observations import (
    CENTER_COLUMNS,
    STATION_COLUMNS,
    SlotLayout,
    encode_observation,
)
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 16, 8, 30, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
A = StationState(
    "001", "west", 20, 2, True, Usage(2, 1), Usage(4, 3), Usage(8, 5), 0, 0
)
B = replace(A, station_no="002", center_id="east", inventory=10)
WEST = CenterState("west", 1, 4, 1, 10)
EAST = CenterState("east", 0, 0, 0, 0)
CITY = NetworkSnapshot(AT, (B, A), (WEST, EAST))
BOUNDS = InventoryRange(5, 10, 15)
FORECAST = StationForecast(Demand(6, 1), Demand(0, 2))
PREDICTOR = FixedDemandPredictor(FORECAST)
F = ActionSpace.JOINT
E = ActionSpace.MILEAGE
BASE = (37.5, 127.0)


def ranges(snapshot):
    return dict.fromkeys(snapshot.by_station, BOUNDS)


def observe(snapshot=CITY, **kwargs):
    return SimulationEngine(
        snapshot, [], predictor=PREDICTOR, operating_ranges=ranges, **kwargs
    ).observe()


def test_closed_zero_capacity_is_masked_in_observation_and_diagnostics():
    from ai_backend.rebalancing.evaluation.diagnostics import PolicyDiagnostics

    closed = replace(A, operating=False, capacity=0, inventory=None)
    engine = SimulationEngine(replace(CITY, stations=(closed, B)), [])
    assert encode_observation(engine.observe()).inactive_reason[0] == "closed"
    diagnostics = PolicyDiagnostics()
    diagnostics.collect(engine.step())
    assert diagnostics.total["closed"] == 1
    assert diagnostics.total.total() == 2


def test_columns_ratios_and_center_mapping_are_by_id():
    a = replace(
        A,
        neighbor_ids=("002",),
        pending_delivery=3,
        arrival_protected=True,
        next_eta=AT + 90 * M / 60,
    )
    obs = encode_observation(
        observe(replace(CITY, stations=(B, a))), holidays={AT.date()}
    )
    assert obs.at == AT and obs.layout.station_ids == ("001", "002")
    assert obs.layout.center_ids == ("east", "west")
    assert obs.center_index.tolist() == [1, 0]
    assert obs.stations.shape == (2, len(STATION_COLUMNS)) == (2, 43)
    assert obs.centers.shape == (2, len(CENTER_COLUMNS)) == (2, 13)
    assert obs.joined().shape == (2, 56) and obs.joined().dtype == np.float32
    angle = 2 * np.pi * 510 / 1440
    np.testing.assert_allclose(
        obs.joined()[0],
        [
            1,
            1,
            2,
            20,
            0.1,
            1,
            1,
            0,
            0,
            5,
            10,
            15,
            -0.15,
            -0.4,
            -0.65,
            1,
            0,
            0,
            0,
            1,
            6,
            1,
            0,
            2,
            0,
            0,
            -0.15,
            -0.05,
            0,
            0.25,
            0,
            1,
            1,
            0,
            0,
            0,
            0.15,
            0,
            0,
            1,
            1.5 / 120,
            1,
            1,
            1,
            4 / 15,
            1 / 15,
            10 / 15,
            1,
            0,
            1,
            np.sin(angle),
            np.cos(angle),
            1,
            1,
            1,
            0.75,
        ],
    )
    assert obs.joined()[1, 43:50].tolist() == [0, 0, 0, 0, 1, 0, 0]
    assert obs.stations[1, 40:42].tolist() == [0, 0]
    with pytest.raises(ValueError):
        obs.stations[0, 0] = 8


def test_neighbor_candidates_are_not_inputs_to_connection_version():
    rows = [
        replace(B, station_no=str(i), inventory=i, operating=i != 1)
        for i in (1, 2, 3, 4, 19)
    ]
    a = replace(A, neighbor_ids=tuple(s.station_no for s in rows))
    encoded = encode_observation(observe(replace(CITY, stations=(a, *reversed(rows)))))
    np.testing.assert_array_equal(
        encoded.stations[0], encode_observation(observe()).stations[0]
    )


@pytest.mark.parametrize(
    ("hour", "minute", "on"),
    [(0, 0, False), (6, 50, False), (7, 0, True), (21, 50, True), (22, 0, False)],
)
def test_joint_truck_mask_follows_application_time_and_region(hour, minute, on):
    raw = observe(replace(CITY, at=AT.replace(hour=hour, minute=minute)))
    # 07시 회차는 06:58 상태를 보더라도 근무 시작으로 판정한다.
    raw = replace(raw, snapshot=replace(raw.snapshot, lead_minutes=2))
    city = encode_observation(raw)
    assert city.centers[0, 5] == pytest.approx(0.2)
    assert E.masks(city).all()
    allowed = F.masks(city).reshape(2, 15)
    assert np.flatnonzero(allowed[0]).tolist() == (
        list(range(15)) if on else [0, 3, 6, 9, 12]
    )
    assert np.flatnonzero(allowed[1]).tolist() == [0, 3, 6, 9, 12]
    daejeon = encode_observation(replace(raw, region="daejeon"))
    assert F.masks(daejeon).reshape(2, 15)[0].all()


def test_unavailable_operations_and_stale_ranges_are_not_zero_trucks():
    from ai_backend.rebalancing.contracts.decision import RangePlan

    for age in (10, -1):
        raw = observe(
            replace(CITY, centers=(replace(WEST, operations_at=AT - age * M), EAST))
        )
        city = encode_observation(raw)
        assert city.inactive_reason == ("missing_center", None)
        assert not city.joined()[0].any()
        assert city.joined()[1, 47] == 1 and city.joined()[1, 49] == 0
    expired = RangePlan(AT - 120 * M, AT, 120, 0)
    assert encode_observation(
        replace(observe(), range_plans={"001": expired})
    ).inactive_reason == ("missing_range", None)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_overflow_threshold_and_signed_forecast_are_not_clipped(region):
    raw = observe(
        replace(CITY, stations=(replace(A, inventory=50), replace(B, inventory=20)))
    )
    rows = encode_observation(replace(raw, region=region)).joined()
    assert rows[:, 4].tolist() == [2.5, 1]
    assert rows[:, 8].tolist() == [0, 0]
    edge = observe(
        replace(CITY, stations=(replace(A, inventory=79), replace(B, inventory=80)))
    )
    assert encode_observation(replace(edge, region=region)).joined()[:, 8].tolist() == [
        0,
        1,
    ]
    assert rows[0, 30] == pytest.approx(27 / 20)


def test_masks_and_decoding_separate_explicit_none_from_delegation():
    raw = observe()
    city = encode_observation(raw)
    assert F.masks(city).shape == (30,)
    assert F.masks(city).reshape(2, 15)[1].tolist() == [True, False, False] * 5
    assert E.masks(city).shape == (10,) and E.masks(city).all()
    assert E.decode(city, [2, 0])["001"] == StationAction(Mileage.RENTAL_200)
    assert F.decode(city, [0, 0])["001"] == StationAction(
        Mileage.NONE, TruckIntervention.NONE
    )
    for index, pair in enumerate([(0, 0), (100, 0), (200, 0), (0, 100), (0, 200)]):
        delegated = E.decode(city, [index, 0])["001"]
        assert delegated.intervention is None and E.action_id(delegated) == index
        assert (
            policy_points(delegated, EventKind.RENTAL),
            policy_points(delegated, EventKind.RETURN),
        ) == pair
        with pytest.raises(ValueError):
            F.action_id(delegated)
        for truck, percent in enumerate([0, 50, 100]):
            i = index * 3 + truck
            action = F.decode(city, np.array([i, 0], dtype=np.int32))["001"]
            assert F.action_id(action) == i
            assert action.mileage == delegated.mileage
            assert action.intervention.value == percent
            with pytest.raises(ValueError):
                E.action_id(action)
    assert policy_goals(PolicyDecision(raw, F.decode(city, [7, 6])))["001"].target == 6
    for bad in (
        [1, 1],
        [1],
        [0, 15],
        [-1, 0],
        [0.0, 0.0],
        [True, False],
        [True, 0],
        [[1, 0]],
    ):
        with pytest.raises(ValueError):
            F.decode(city, bad)


@pytest.mark.parametrize(
    ("inventory", "bounds", "target"),
    [
        (2, InventoryRange(8, 10, 15), 8),
        (20, InventoryRange(5, 10, 11), 11),
        (20, BOUNDS, 15),
    ],
)
def test_half_intervention_clamps_to_operating_range(inventory, bounds, target):
    snap = replace(CITY, stations=(replace(A, inventory=inventory),))
    raw = SimulationEngine(
        snap, [], predictor=PREDICTOR, operating_ranges=lambda _: {"001": bounds}
    ).observe()
    assert (
        policy_goals(PolicyDecision(raw, F.decode(encode_observation(raw), [4])))[
            "001"
        ].target
        == target
    )


def test_union_keeps_empty_missing_and_new_station_slots_separate():
    old = replace(CITY, stations=(A, replace(B, inventory=None)))
    new = replace(
        CITY,
        stations=(
            replace(A, operating=False),
            replace(B, station_no="new", inventory=0),
        ),
    )
    layout = SlotLayout.union([new, old])
    first = encode_observation(observe(old), layout=layout)
    second = encode_observation(observe(new), layout=layout)
    assert first.inactive_reason == (None, "missing_inventory", "absent")
    assert second.inactive_reason == ("closed", "absent", None)
    assert second.center_index.tolist() == [1, -1, 0]
    assert not second.joined()[:2].any()
    assert F.masks(second).reshape(3, 15).sum(axis=1).tolist() == [1, 1, 15]
    assert list(F.decode(second, [0, 0, 0])) == ["new"]
    with pytest.raises(ValueError):
        F.decode(second, [0, 2, 0])
    with pytest.raises(ValueError, match="신규"):
        encode_observation(observe(new), layout=SlotLayout.union([old]))
    with pytest.raises(ValueError, match="중복"):
        SlotLayout(("x", "x"), ())


def test_missing_inputs_do_not_leak_or_look_like_observed_zeroes():
    variants = [
        (replace(A, center_id=None), "missing_center"),
        (replace(A, inventory=None), "missing_inventory"),
        (replace(A, pending_pickup=None), "missing_work"),
    ]
    for station, reason in variants:
        city = encode_observation(observe(replace(CITY, stations=(station, B))))
        assert city.inactive_reason == (reason, None)
        assert list(E.decode(city, [0, 0])) == ["002"]
    missing = replace(CITY, centers=(replace(WEST, free_slots=None), EAST))
    assert encode_observation(observe(missing)).inactive_reason == (
        "missing_center",
        None,
    )
    raw = observe()
    assert (
        encode_observation(replace(raw, forecasts={})).inactive_reason
        == ("missing_forecast",) * 2
    )
    assert (
        encode_observation(replace(raw, ranges={})).inactive_reason
        == ("missing_range",) * 2
    )
    with pytest.raises(ValueError, match="수용량"):
        encode_observation(observe(replace(CITY, stations=(replace(A, capacity=0),))))


def test_all_five_amounts_preserve_truck_choices():
    assert (
        "budget_remaining" not in CENTER_COLUMNS
        and "budget_known" not in CENTER_COLUMNS
    )
    city = encode_observation(observe())
    ids = list(range(5))
    assert np.flatnonzero(E.masks(city).reshape(2, 5)[0]).tolist() == ids
    allowed = F.masks(city).reshape(2, 15)
    assert np.flatnonzero(allowed[0]).tolist() == [
        3 * m + t for m in ids for t in range(3)
    ]
    assert np.flatnonzero(allowed[1]).tolist() == [3 * m for m in ids]


def score(rows):
    # 재고율로 지점별 선호 행동을 다르게 하고 적정 재고일 때는 마스크로 10을 차단한다.
    scores = np.zeros((len(rows), F.width))
    scores[:, 10] = 10
    scores[:, 4] = 11 * (rows[:, 4] > 0.5)
    scores[:, 9] = 1
    return scores


def test_single_global_decision_is_stable_across_layout_order_and_batch_size():
    rows = tuple(
        replace(
            A, station_no=str(i), inventory=i % 21, center_id=("west", "east")[i % 2]
        )
        for i in range(3000)
    )
    city = replace(CITY, stations=rows)
    reverse = replace(city, stations=rows[::-1], centers=city.centers[::-1])
    layout = SlotLayout(tuple(s.station_no for s in rows[::-1]), ("west", "east"))
    expected = BatchedPolicy(score, batch_size=3000).decide(observe(city))
    calls = []

    def record(features):
        calls.append(len(features))
        return score(features)

    sim = SimulationEngine(
        reverse,
        [],
        predictor=PREDICTOR,
        operating_ranges=ranges,
        policy=BatchedPolicy(record, batch_size=37, layout=layout),
    )
    plan = sim.plan()
    assert sim.plan(expected) is plan
    assert (
        len(plan.decision.actions) == 3000 and sum(calls) == 3000 and max(calls) == 37
    )
    assert expected["10"].intervention == TruckIntervention.NONE
    assert sim.snapshot.at == AT and sim.step().snapshot.at == AT + 10 * M
    assert sum(calls) == 3000


def test_incomplete_or_nonfinite_score_batch_rejected_before_commit():
    for bad in (
        lambda x: np.zeros((len(x), 3)),
        lambda x: np.zeros((len(x), 9)),
        lambda x: np.full((len(x), F.width), np.nan),
    ):
        sim = SimulationEngine(
            CITY,
            [],
            predictor=PREDICTOR,
            operating_ranges=ranges,
            policy=BatchedPolicy(bad),
        )
        with pytest.raises(ValueError, match="점수"):
            sim.plan()
        assert sim.snapshot.at == AT
        sim.plan({})


def test_previous_route_eta_includes_work_remaining_and_damaged_stops():
    truck = Truck(
        "T",
        "west",
        BASE,
        4,
        route=(
            Visit("head", "west", "001", delivery=1, started=True),
            Visit("damaged", "west", "002", damaged=2),
            Visit("next", "west", "002", delivery=2),
        ),
        service_left=45,
    )
    fleet = VehicleFleet([truck], {"west": BASE}, {"001": BASE, "002": BASE})
    work = fleet.pending_work(AT)
    assert work["001"].in_progress and work["001"].arrival_protected
    assert work["001"].next_eta is None
    assert work["002"].delivery == 2 and work["002"].pickup == 0
    assert work["002"].next_eta == AT + timedelta(seconds=165)


def test_omitted_counts_mean_zero_only_when_routes_are_confirmed():
    station = replace(A, pending_delivery=None, pending_pickup=None)
    city = NetworkSnapshot(AT, (station,), (CenterState("west", 1, 2, 0, 13),))
    assert encode_observation(observe(city)).inactive_reason == ("missing_work",)
    fleet = VehicleFleet([Truck("T", "west", BASE, 2)], {"west": BASE}, {"001": BASE})
    sim = SimulationEngine(
        city, [], vehicles=fleet, predictor=PREDICTOR, operating_ranges=ranges
    )
    encoded = encode_observation(sim.observe())
    assert encoded.active[0] and not encoded.stations[0, 36:43].any()
    assert sim.snapshot.by_station["001"].pending_delivery is None


def test_partial_completion_unassigned_and_pending_in_next_observation():
    # 초기 배치 목표는 4대. 2대만 배정 가능하며 1대씩 각 6분 걸린다.
    truck = Truck("T", "west", BASE, 2)
    fleet = VehicleFleet(
        [truck],
        {"west": BASE},
        {"001": BASE},
        RoutingSettings(split=1, service_seconds=360, full_ms=1500, partial_ms=1500),
    )
    station = replace(A, usage_history=(Usage(0, 0),) * 6)
    city = NetworkSnapshot(AT, (station,), (CenterState("west", 1, 2, 0, 13),))
    sim = SimulationEngine(
        city,
        [],
        vehicles=fleet,
        predictor=PREDICTOR,
        operating_ranges=ranges,
        policy=BatchedPolicy(score),
    )
    plan = sim.plan()
    assert sim.plan(plan.decision.actions) is plan and len(fleet.reports) == 1
    assert fleet.reports[0].unassigned == 2
    result = sim.step()
    assert len(result.events) == 1
    station = sim.snapshot.by_station["001"]
    assert station.inventory == 3 and station.pending_delivery == 1
    np.testing.assert_allclose(
        encode_observation(sim.observe()).stations[0, 36:43], [1 / 20, 0, 0, 1, 0, 1, 1]
    )
    sim.step({"001": StationAction(Mileage.NONE, TruckIntervention.NONE)})
    assert sim.snapshot.by_station["001"].pending_delivery == 0
    assert not sim.snapshot.by_station["001"].in_progress


def test_same_second_return_precedes_rental_and_repeated_message_is_idempotent():
    ride = Trip("a", AT, AT + 10 * M, "001", "002")
    next_ride = Trip("b", AT + 10 * M, AT + 15 * M, "002", "001")
    start = replace(
        CITY, stations=(A, replace(B, inventory=0, usage_history=(Usage(0, 0),) * 6))
    )
    sim = SimulationEngine(
        start, [ride, next_ride, ride], predictor=PREDICTOR, operating_ranges=ranges
    )
    initial = sim.balance.total
    sim.step({})
    obs = encode_observation(sim.observe())
    assert obs.active[1] and obs.stations[1, 2] == 0
    events = sim.step({}).events
    assert [(e.event_id, e.before, e.after) for e in events[:2]] == [
        ("a", 0, 1),
        ("b", 1, 0),
    ]
    assert sim.balance.total == initial and sim.balance.stations == 2


def test_inactive_only_skips_scorer_and_center_index_never_wraps():
    raw = observe(NetworkSnapshot(AT, (replace(A, center_id=None),)))
    city = encode_observation(raw)
    assert city.centers.shape == (0, 13) and not city.joined().any()
    assert BatchedPolicy(lambda _: pytest.fail("비활성 입력")).decide(raw) == {}


def test_mileage_only_delegates_truck_and_time_features_reset_at_midnight():
    midnight = replace(CITY, at=AT.replace(hour=0, minute=0))
    raw = observe(midnight)
    policy = BatchedPolicy(
        lambda rows: np.tile([0, 1, 2, 3, 3], (len(rows), 1)), space=E, batch_size=1
    )
    assert policy.decide(raw) == dict.fromkeys(
        ("001", "002"), StationAction(Mileage.RETURN_100)
    )
    assert encode_observation(raw).centers[0, -6:].tolist() == [0, 1, 1, 1, 0, 1]
