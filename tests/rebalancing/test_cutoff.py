"""2분 선행 시각의 상태·예측·마스크와 실제 사건·보상을 분리한다."""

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
    StationAction,
    StationForecast,
    StationState,
    TruckTask,
    Usage,
)
from ai_backend.rebalancing.engine import (
    EventKind,
    MileageLimits,
    Opening,
    Outcome,
    PriorTrade,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import encode_observation
from ai_backend.rebalancing.predictors import FixedDemandPredictor

T = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)
C = CenterState("c", 1, 0, 0, 15)
A = StationState("a", "c", 10, 5, True, pending_delivery=0, pending_pickup=0)
ZERO = StationForecast(*[Demand(0, 0)] * 3)


def prior(offset, kind=EventKind.RENTAL, late=0):
    at = T + offset * M
    return PriorTrade("a", kind, at, at + late * M)


def test_first_cutoff_and_shifted_windows():
    opening = Opening(
        trades=(
            prior(-63),
            prior(-62),
            prior(-32),
            prior(-12),
            prior(-3, late=2),
            prior(-2, EventKind.RETURN),
            prior(-1),
            prior(0),
        ),
        covered=frozenset({"a"}),
        observed_at=T - 2 * M,
        received_at=T - 2 * M,
        stations=(replace(A, inventory=8),),
        centers=(C,),
    )
    initial = NetworkSnapshot(
        T, (replace(A, usage_history=(Usage(99, 99),) * 6),), (C,)
    )
    engine = SimulationEngine(
        initial,
        [Trip("new", T, T + 8 * M, "a", "a")],
        predictor=FixedDemandPredictor(ZERO),
        lead_minutes=2,
        opening=opening,
    )
    assert engine.observation_cutoff == T - 2 * M
    first = engine.observe()
    assert first.snapshot.at == T and first.snapshot.stations[0].inventory == 8
    assert first.snapshot.stations[0].recent_counts == (1, 0, 2, 0, 3, 0)
    assert first.projections["a"].after_30m == 8
    assert engine.snapshot.stations[0].inventory == 5
    engine.step()
    row = engine.observe().snapshot.stations[0]
    assert row.inventory == 4 and row.recent_10m == Usage(2, 1)
    assert row.recent_30m == Usage(4, 1)
    assert first.snapshot.stations[0].recent_30m == Usage(2, 0)
    assert engine.snapshot.stations[0].inventory == 5
    engine.step()
    assert engine.observe().snapshot.stations[0].recent_10m == Usage(0, 1)
    for _ in range(5):
        engine.step()
    assert engine.observe().snapshot.stations[0].recent_60m == Usage(0, 1)
    with pytest.raises(ValueError, match="수신"):
        SimulationEngine(
            initial, (), lead_minutes=2, opening=replace(opening, received_at=T)
        )


def test_hidden_events_do_not_change_masks_center_neighbor_forecast_or_budget():
    start = T + 500 * M  # 08:20

    class Probe(FixedDemandPredictor):
        def predict(self, snapshot, *, full_plan):
            self.seen = snapshot
            return super().predict(snapshot, full_plan=full_plan)

    def run(change):
        initial = NetworkSnapshot(
            start,
            (
                replace(A, neighbor_ids=("b",)),
                replace(A, station_no="b", neighbor_ids=("a",)),
            ),
            (C,),
        )
        probe = Probe(ZERO)
        trip = Trip("t", start + 9 * M, start + 16 * M, "b", "a")
        engine = SimulationEngine(
            initial,
            [trip] if change else [],
            lead_minutes=2,
            predictor=probe,
            mileage_limits=MileageLimits(city_monthly=100),
            operating_ranges=lambda s: dict.fromkeys(
                s.by_station, InventoryRange(5, 5, 6)
            ),
        )
        engine.step()
        return engine, probe

    # 첫 관측이 없는 시작점에서는 직접 행동을 주지 않는다.
    def paired(change):
        engine, probe = run(False)
        if change:
            engine.schedule_completion(
                TruckCompletion(
                    "truck", start + 19 * M, TruckTask("truck", "a", pickup=1)
                )
            )
        return engine, probe

    idle, p0 = run(False)
    busy, p1 = run(True)
    assert idle.observe() == busy.observe()
    assert p0.seen == p1.seen and p1.seen.at == T + 510 * M
    assert p1.seen.observation_cutoff == T + 508 * M
    assert busy.snapshot.by_station["b"].inventory == 4
    assert busy.observe().snapshot.by_station["b"].inventory == 5
    assert busy.observe().snapshot.neighbor_10m["a"] == Usage()
    assert busy.step().reward.seoul.imbalance_minutes == 10
    assert busy.observe().snapshot.neighbor_10m["a"] == Usage(1, 0)
    assert busy.observe().snapshot.by_station["a"].recent_10m == Usage(0, 1)

    left, _ = paired(False)
    right, _ = paired(True)
    for engine in (left, right):
        engine.step()
    assert right.snapshot.centers[0].bikes_on_trucks == 1
    assert right.observe().snapshot.centers[0].bikes_on_trucks == 0
    a, b = (encode_observation(e.observe()) for e in (left, right))
    np.testing.assert_array_equal(a.joined(), b.joined())
    np.testing.assert_array_equal(a.city_stats, b.city_stats)
    np.testing.assert_array_equal(
        ActionSpace.JOINT.masks(a), ActionSpace.JOINT.masks(b)
    )
    right.step()
    assert right.observe().snapshot.centers[0].bikes_on_trucks == 1
    assert right.observe().snapshot.by_station["a"].recent_10m == Usage(0, 0)


def test_actual_trade_and_budget_after_cutoff():
    initial = NetworkSnapshot(T, (replace(A, inventory=1),), (C,))
    engine = SimulationEngine(
        initial,
        [Trip(str(i), T + i * M, T + 50 * M, "a", "a") for i in (19, 20)],
        lead_minutes=2,
        predictor=FixedDemandPredictor(ZERO),
        mileage_limits=MileageLimits(city_monthly=100),
    )
    assert engine.observe().snapshot.stations[0].inventory is None
    assert not encode_observation(engine.observe()).active.any()
    engine.step()
    assert encode_observation(engine.observe()).active.all()
    assert engine.step({"a": StationAction(Mileage.RENTAL_100)}).approved_points == 0
    assert (
        not hasattr(engine.observe(), "budget") and "19" in engine.mileage_state.pending
    )
    assert engine.observe().snapshot.stations[0].inventory == 1
    assert engine.step().events[0].outcome is Outcome.EMPTY
    assert not hasattr(engine.observe(), "budget")
    assert engine.observe().snapshot.stations[0].recent_10m == Usage(1, 0)


@pytest.mark.parametrize("midpoint", [False, True])
def test_routed_work_at_ninth_minute_is_still_pending_at_cutoff(midpoint):
    place = (37.5, 127.0)
    truck = Truck("t", "c", place)
    fleet = VehicleFleet(
        [truck],
        {"c": place},
        {"a": place},
        RoutingSettings(service_seconds=108, emergency_percent=100),
    )
    engine = SimulationEngine(
        NetworkSnapshot(T, (replace(A, inventory=10),), (C,)),
        [],
        vehicles=fleet,
        midpoint_dispatch=midpoint,
        lead_minutes=2,
        predictor=FixedDemandPredictor(ZERO),
    )
    engine.step()
    result = engine.step()
    assert result.events[4].at == T + 19 * M
    assert result.reward.seoul.handling_minutes == 9
    assert engine.snapshot.stations[0].inventory == 5
    seen = engine.observe().snapshot
    assert seen.stations[0].inventory == 6 and seen.stations[0].pending_pickup == 1
    assert seen.stations[0].in_progress and seen.centers[0].bikes_on_trucks == 4
    engine.step()
    assert engine.observe().snapshot.stations[0].pending_pickup == 0
    assert engine.balance.total == 10


def test_explicit_modes_and_signatures():
    initial = NetworkSnapshot(T, (A,), (C,))
    assert (
        SimulationEngine(initial, []).input_signature()
        != SimulationEngine(initial, [], lead_minutes=2).input_signature()
    )
    for invalid in (-2, True, 1, 2.0):
        with pytest.raises(ValueError, match="선행"):
            Experiment(lead_minutes=invalid)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_previous_day_events_do_not_import_future_returns(region, monkeypatch):
    import pandas as pd

    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.adapters.opening import with_opening
    from ai_backend.simulation import DAY, EPOCH

    end = (T.date() - EPOCH).days * DAY

    def previous(drive, day, cache, **kwargs):
        assert day == (T - M).date()
        return pd.DataFrame(
            {
                "origin": ["a", "a"],
                "destination": ["a", "a"],
                "start": [end - 3720, end - 60],
                "end": [end - 120, end + 120],
            }
        )

    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.daily_trips"
        if region == "seoul"
        else "ai_backend.simulation.daejeon.daily_events",
        previous,
    )
    initial = NetworkSnapshot(T, (A,), (C,))
    raw = CityDay("2024-12", initial, {}, (), (), frozenset(), {}, {}, 0, ())
    opening = with_opening(raw, None, None, region, 2).opening
    assert opening.assumed_receipt and len(opening.trades) == 3
    engine = SimulationEngine(initial, [], lead_minutes=2, opening=opening)
    first = engine.observe().snapshot.stations[0]
    assert first.inventory is None and first.recent_60m == Usage()
    assert first.usage_history[0] == Usage(1, 0)
    engine.step()
    assert engine.observe().snapshot.stations[0].recent_10m == Usage(1, 1)

    # 과거 본 실험도 전날의 사건만 가져온다. 자정의 실제 재고는 환경만 사용한다.
    from ai_backend.rebalancing.engine.cutoff import opening_issues

    replay = with_opening(raw, None, None, region, 2, historical=True).opening
    evidence = replay.evidence()
    assert opening_issues(evidence, T - 2 * M)
    assert not opening_issues(evidence, T - 2 * M, historical=True)
    assert opening_issues(evidence, T - 3 * M, historical=True)
    engine = SimulationEngine(
        initial,
        [],
        lead_minutes=2,
        opening=replay,
        predictor=FixedDemandPredictor(ZERO),
    )
    assert engine.snapshot.by_station["a"].inventory == 5
    assert engine.observe().snapshot.by_station["a"].inventory is None
    assert not engine.observe().projections
    assert engine.input_signature()["opening_evidence"] == evidence
    engine.step()
    assert engine.observation_cutoff == T + 8 * M
    assert engine.full_plan
    assert engine.observe().snapshot.by_station["a"].inventory == 5
    assert engine.observe().snapshot.by_station["a"].recent_10m == Usage(1, 1)
    for change in (
        {"stations": (A,)},
        {"trades": ()},
        {"trades": (prior(-2, late=1),)},
        {"observed_at": T},
        {"trades": (prior(0),)},
    ):
        with pytest.raises(ValueError, match="과거 실험"):
            replace(replay, **change)


def test_model_and_saved_forecast_must_be_available_at_cutoff():
    from ai_backend.rebalancing.evaluation.periods import (
        PeriodConflict,
        check_model_period,
    )
    from ai_backend.rebalancing.evaluation.supervised import DailyForecast

    metadata = {
        "training_months": ["2024-09"],
        "validation_months": ["2024-10"],
        "period_evidence": {"available_at": (T - M).isoformat()},
    }
    check_model_period(metadata, T.date(), "검증")
    with pytest.raises(PeriodConflict, match="사용 가능"):
        check_model_period(metadata, T.date(), "검증", lead_minutes=2)
    saved = DailyForecast(T.date(), [{"a": ZERO}], {})
    with pytest.raises(PeriodConflict, match="관측 마감"):
        saved.predict(NetworkSnapshot(T, (A,), (C,), lead_minutes=2), full_plan=True)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_absent_previous_month_is_unknown_but_damage_is_fatal(region, monkeypatch):
    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.adapters.opening import with_opening
    from ai_backend.simulation import MissingTripMonth

    raw = CityDay(
        "2024-12",
        NetworkSnapshot(T, (A,), (C,)),
        {},
        (),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )

    def read(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.daily_trips"
        if region == "seoul"
        else "ai_backend.simulation.daejeon.daily_events",
        read,
    )
    error = MissingTripMonth("2024-12")
    result = with_opening(raw, None, None, region, 2)
    assert result.opening == Opening(assumed_receipt=True)
    assert result.missing_history_months == ("2024-12",)
    assert (
        with_opening(raw, None, None, region, 2, historical=True).opening.replay_cutoff
        is None
    )
    error = ValueError("체크섬 불일치")
    with pytest.raises(ValueError, match="체크섬"):
        with_opening(raw, None, None, region, 2)


@pytest.mark.parametrize("delay", [8, 12])
def test_received_tail_preserves_simulated_usage(delay):
    engine = SimulationEngine(
        NetworkSnapshot(T, (A,), (C,)),
        [Trip("today", T + M, T + 24 * M, "a", "a")],
        opening=Opening(trades=(prior(-1, late=delay),)),
        lead_minutes=2,
    )
    engine.step()
    first = engine.observe().snapshot.stations[0]
    engine.step()
    assert engine.observe().snapshot.stations[0].usage_history[-2] == Usage(2, 0)
    assert first.recent_10m == (Usage() if delay == 12 else Usage(2, 0))


@pytest.mark.parametrize("lead, counts", [(0, (144, 12)), (2, (143, 11))])
def test_month_start_average_coverage(lead, counts):
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation.preflight import forecast_coverage
    from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

    average = HistoricalAveragePredictor(
        T.date(),
        (
            ("a", day, slot, Demand(1, 1))
            for day in (T.isoweekday(), (T + 1440 * M).isoweekday())
            for slot in range(144)
        ),
    )
    data = SimpleNamespace(initial=NetworkSnapshot(T, (A,), (C,)))
    report = forecast_coverage(data, average, lead_minutes=lead)
    assert (report["through_60m"]["count"], report["full_120m"]["count"]) == counts


@pytest.mark.parametrize(("offset", "decision"), [(-3, 0), (-1, 10), (-1, 20)])
@pytest.mark.parametrize("before_cutoff", [False, True])
def test_receipt_exactly_at_cutoff_waits_for_next_observation(
    offset, decision, before_cutoff
):
    # 첫 마감(23:58), 자정이 걸친 칸(00:08), 이후 지연 수신(00:18)을 같은 기준으로 본다.
    cutoff = T + (decision - 2) * M
    received = cutoff - timedelta(microseconds=int(before_cutoff))
    trade = replace(prior(offset), received_at=received)
    engine = SimulationEngine(
        NetworkSnapshot(T, (A,), (C,)),
        [Trip("today", T + M, T + 40 * M, "a", "a")],
        opening=Opening(trades=(trade,), covered=frozenset({"a"})),
        lead_minutes=2,
    )
    for _ in range(decision // 10):
        engine.step()
    row = engine.observe().snapshot.stations[0]
    # 23:59 거래는 00:01의 모의 대여와 같은 칸에 귀속한다.
    slot = -2 if decision == 20 else -1
    simulated = int(offset == -1)
    assert row.usage_history[slot] == Usage(simulated + int(before_cutoff), 0)
    for shift in (1, 2):
        engine.step()
        updated = engine.observe().snapshot.stations[0]
        assert updated.usage_history[slot - shift] == Usage(simulated + 1, 0)
    assert row.usage_history[slot] == Usage(simulated + int(before_cutoff), 0)
