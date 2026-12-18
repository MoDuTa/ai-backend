"""서울 전역 재배치 계약은 실제 모델이나 Drive 없이도 사용할 수 있어야 한다."""

import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    DemandPredictor,
    DispatchPolicy,
    InventoryRange,
    Mileage,
    MileagePolicy,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
    SimulationRepository,
    StationAction,
    StationForecast,
    StationState,
    TruckIntervention,
    TruckTask,
    Usage,
)

AT = datetime(2025, 6, 1, tzinfo=timezone(timedelta(hours=9)))
STATION = StationState("001", "east", 10, 0, True)
CENTERS = (CenterState("east"), CenterState("west"))
FORECAST = StationForecast(Demand(1.25, 0), Demand(0, 3.5))


def test_contracts_import_without_site_packages_or_platform():
    src = Path(__file__).resolve().parents[2] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(src)!r})
import ai_backend.rebalancing.contracts
assert not [m for m in sys.modules if m.startswith('ai_backend.')
            and m.split('.')[1] != 'rebalancing']
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True)


def test_citywide_batch_uses_station_numbers_not_row_positions():
    rows = tuple(
        replace(STATION, station_no=f"{n:04}", center_id=CENTERS[n % 2].center_id)
        for n in range(3000)
    )
    snapshot = NetworkSnapshot(AT, rows, CENTERS)
    forecasts = {s.station_no: FORECAST for s in reversed(rows[1:])}
    observation = PolicyInput(snapshot, forecasts)
    forecasts.clear()
    assert len(snapshot.by_station) == 3000
    assert len(observation.forecasts) == 2999
    assert "0000" not in observation.forecasts
    assert observation.forecasts["0001"].last_60m is None
    assert snapshot.by_station["0001"].center_id == "west"
    with pytest.raises(TypeError):
        observation.forecasts["0001"] = FORECAST
    with pytest.raises(FrozenInstanceError):
        rows[0].inventory = 1


def test_missing_observation_and_explicit_zero_are_distinct():
    missing = StationState("002", None, 10, None, True)
    closed = replace(STATION, station_no="003", operating=False)
    over = replace(STATION, station_no="004", inventory=23)
    snapshot = NetworkSnapshot(AT, (STATION, missing, closed, over), CENTERS)
    observation = PolicyInput(snapshot, {})
    delegated = StationAction(Mileage.NONE)
    explicit = StationAction(Mileage.NONE, TruckIntervention.NONE)
    actions = {"001": delegated, "004": explicit}
    decision = PolicyDecision(observation, actions)
    actions.clear()
    assert decision.actions["001"].intervention is None
    assert decision.actions["004"].intervention.value == 0
    assert snapshot.by_station["004"].inventory == 23
    assert Usage(0, 0) != Usage()
    for key in ("002", "003", "unknown"):
        assert key not in decision.actions
        with pytest.raises(ValueError, match="행동"):
            PolicyDecision(observation, {key: explicit})


def test_rejects_ambiguous_ids_unknown_centers_and_bad_bindings():
    with pytest.raises(ValueError, match="대여소 번호"):
        NetworkSnapshot(AT, (STATION, STATION), CENTERS)
    with pytest.raises(ValueError, match="센터 ID"):
        NetworkSnapshot(AT, (STATION,), CENTERS * 2)
    with pytest.raises(ValueError, match="등록되지 않은 센터"):
        NetworkSnapshot(AT, (STATION,))
    snapshot = NetworkSnapshot(AT, (STATION,), CENTERS)
    with pytest.raises(ValueError, match="미등록"):
        PolicyInput(snapshot, {"1": FORECAST})
    with pytest.raises(ValueError, match="미등록"):
        PolicyInput(snapshot, {}, {"1": InventoryRange(1, 3, 5)})
    with pytest.raises(TypeError, match="StationForecast"):
        PolicyInput(snapshot, {"001": None})
    with pytest.raises(TypeError, match="행동"):
        PolicyDecision(PolicyInput(snapshot, {}), {"001": None})


@pytest.mark.parametrize(
    "at", [AT.replace(tzinfo=None), AT.replace(minute=1), AT.replace(second=1)]
)
def test_only_accept_kst_decision_times(at):
    with pytest.raises(ValueError, match="10분"):
        NetworkSnapshot(at, (STATION,), CENTERS)


def test_rejects_invalid_quantities_and_actions():
    with pytest.raises(ValueError):
        replace(STATION, inventory=-1)
    with pytest.raises(ValueError):
        Demand(float("nan"), 0)
    with pytest.raises(ValueError):
        InventoryRange(5, 4, 10)
    with pytest.raises(TypeError):
        StationAction(Mileage.RENTAL_100, 25)
    with pytest.raises(ValueError):
        TruckTask("T", "001", pickup=-1)


def test_interfaces_compose_without_external_services():
    saved = {}

    class MemoryRepository:
        def load_initial(self, day: date):
            assert day == AT.date()
            return NetworkSnapshot(AT, (STATION,), CENTERS)

        def save_snapshot(self, run_id, snapshot):
            saved[run_id, snapshot.at] = snapshot

    class Predictor:
        def predict(self, snapshot, *, full_plan):
            forecast = (
                replace(FORECAST, last_60m=Demand(2, 1)) if full_plan else FORECAST
            )
            return {s.station_no: forecast for s in snapshot.stations}

    class JointPolicy:
        def decide(self, observation):
            return {
                key: StationAction(Mileage.RETURN_100, TruckIntervention.HALF)
                for key in observation.forecasts
            }

    class Dispatcher:
        def plan(self, center_id, decision):
            stations = decision.observation.snapshot.by_station
            return tuple(
                TruckTask("T", key, delivery=2)
                for key, action in decision.actions.items()
                if stations[key].center_id == center_id
                and action.intervention is TruckIntervention.HALF
            )

    repo: SimulationRepository = MemoryRepository()
    predictor: DemandPredictor = Predictor()
    policy: MileagePolicy = JointPolicy()
    dispatcher: DispatchPolicy = Dispatcher()
    snapshot = repo.load_initial(AT.date())
    forecasts = predictor.predict(snapshot, full_plan=True)
    observation = PolicyInput(snapshot, forecasts, {"001": InventoryRange(1, 4, 8)})
    decision = PolicyDecision(observation, policy.decide(observation))
    assert observation.forecasts["001"].last_60m == Demand(2, 1)
    assert dispatcher.plan("east", decision) == (TruckTask("T", "001", delivery=2),)
    assert dispatcher.plan("west", decision) == ()
    repo.save_snapshot("run-1", snapshot)
    assert saved["run-1", AT].by_station["001"].inventory == 0
