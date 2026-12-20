"""자전거는 장소만 바뀌며, 서울 경계를 통과할 때만 총량이 변한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    NetworkSnapshot,
    StationState,
    TruckTask,
)
from ai_backend.rebalancing.engine import (
    BikeBalance,
    ConservationError,
    EventKind,
    Outcome,
    ReturnOption,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.engine.network import Interval

T = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=9)))
M = timedelta(minutes=1)


def start(a=1, b=0):
    return NetworkSnapshot(
        T,
        (
            StationState("A", "east", 2, a, True),
            StationState("B", "west", 2, b, True),
        ),
        (CenterState("east", 1, 2, 1, 2, 4, 2), CenterState("west")),
    )


def test_carry_in_precedes_midnight_rental_and_cross_center_is_internal():
    existing = Trip("previous", T - M, T, "A", "B")
    ride = Trip("today", T, T + 11 * M, "B", "A")
    engine = SimulationEngine(start(), [ride], carry_in=[existing])
    assert engine.balance == BikeBalance(1, 1, 3, 6, 0, 0, 0)
    first = engine.step()
    assert list(engine.in_transit) == ["today"]
    assert [e.kind for e in first.events] == [EventKind.RETURN, EventKind.RENTAL]
    assert first.balance.riding == 1
    last = engine.step()
    assert last.balance == BikeBalance(2, 0, 3, 6, 0, 0, 0)
    assert not engine.in_transit


def test_input_signature_includes_incoming_destination_and_time():
    incoming = Trip("incoming", T - M, T + M, "X", "A")
    local = Trip("local", T + 15 * M, T + 20 * M, "A", "B")

    def signature(*trips):
        engine = SimulationEngine(start(), iter(trips), external_stations={"X"})
        return engine.input_signature()["trips_sha256"]

    original = signature(incoming, local)
    assert original == signature(local, incoming, incoming)
    assert original != signature(local)
    assert original != signature(replace(incoming, destination="B"), local)
    assert original != signature(replace(incoming, end=T + 2 * M), local)


def test_cross_boundary_only_on_success_and_explicit_external_station():
    trips = [
        Trip("incoming", T - M, T + M, "X", "A"),
        Trip("failed", T, T + M, "B", "X"),
        Trip("out", T + 12 * M, T + 31 * M, "A", "X"),
    ]
    engine = SimulationEngine(start(), trips, external_stations={"X"})
    initial = engine.balance.total
    first = engine.step()
    assert first.balance.total == initial + 1
    assert first.balance.incoming == 1 and first.balance.outgoing == 0
    assert not engine.in_transit
    assert engine.step().balance.total == initial
    assert engine.balance.incoming == engine.balance.outgoing == 1
    assert not engine.step().events
    with pytest.raises(ValueError, match="미등록"):
        SimulationEngine(start(), [trips[1]])
    with pytest.raises(ValueError, match="외부"):
        SimulationEngine(start(), [], external_stations={"B"})


def test_retry_changes_center_without_creating_another_incoming_bike():
    engine = SimulationEngine(
        start(a=2),
        [Trip("1", T, T + 9 * M, "X", "A")],
        external_stations={"X"},
        return_options={"A": [ReturnOption("B", 2 * M)]},
    )
    first = engine.step()
    assert first.events[0].outcome is Outcome.FULL
    assert first.balance.riding == first.balance.incoming == 1
    second = engine.step()
    assert second.events[0].retry and second.events[0].station_no == "B"
    assert second.balance.riding == 0 and second.balance.incoming == 1
    assert second.balance.total == first.balance.total
    assert second.snapshot.by_station["B"].inventory == 1


def test_retry_loses_last_space_and_becomes_held_only_once():
    trips = [
        Trip("one", T, T + M, "B", "A"),
        Trip("other", T, T + 2 * M, "X", "B"),
        Trip("free", T + 3 * M, T + 6 * M, "A", "X"),
    ]
    engine = SimulationEngine(
        start(2, 2),
        trips,
        external_stations={"X"},
        return_options={"A": [ReturnOption("B", 4 * M)], "B": [ReturnOption("A", M)]},
    )
    before = engine.balance.total
    step = engine.step()
    attempts = [
        e for e in step.events if e.kind is EventKind.RETURN and e.event_id == "one"
    ]
    assert [(e.retry, e.outcome) for e in attempts] == [
        (False, Outcome.FULL),
        (True, Outcome.FULL),
    ]
    assert set(engine.held) == {"one"}
    assert step.balance.held == 1 and step.balance.total == before
    assert not engine.step().events


def test_missing_inventory_cannot_absorb_a_bike_or_act_as_outside():
    engine = SimulationEngine(start(b=None), [Trip("missing", T, T + M, "A", "B")])
    step = engine.step()
    assert step.events[-1].outcome is Outcome.UNKNOWN_INVENTORY
    assert step.balance == BikeBalance(0, 0, 3, 6, 1, 0, 0)
    assert step.snapshot.by_station["B"].inventory is None


def test_depot_and_truck_stock_preserved_and_missing_load_is_not_zero():
    engine = SimulationEngine(start(), [])
    engine.schedule_completion(TruckCompletion("a", T, TruckTask("t", "A", delivery=1)))
    engine.schedule_completion(TruckCompletion("b", T, TruckTask("u", "B", delivery=1)))
    first = engine.step()
    assert first.events[1].outcome is Outcome.UNKNOWN_LOAD
    assert first.balance == BikeBalance(2, 0, 2, 6, 0, 0, 0)
    engine.schedule_completion(
        TruckCompletion("c", T + 10 * M, TruckTask("t", "A", pickup=2))
    )
    assert engine.step().balance == BikeBalance(0, 0, 4, 6, 0, 0, 0)


def test_no_double_initialization_or_old_completed_trips():
    active = Trip("x", T - M, T, "A", "B")
    with pytest.raises(ValueError, match="중복"):
        SimulationEngine(start(), [replace(active, start=T)], carry_in=[active])
    with pytest.raises(ValueError, match="이동 중"):
        SimulationEngine(start(), [], carry_in=[replace(active, end=T - M)])


def test_midnight_keeps_rider_held_and_unfinished_trips_separate():
    midnight = T + timedelta(days=1)
    initial = replace(start(a=2, b=1), at=midnight - 10 * M)
    trips = [
        Trip("held", midnight - 9 * M, midnight - M, "B", "A"),
        Trip("rider", midnight - M, midnight + M, "A", "B"),
    ]
    engine = SimulationEngine(initial, trips)
    first = engine.step()
    assert first.snapshot.at == midnight
    assert set(engine.held) == {"held"} and set(engine.in_transit) == {"rider"}
    assert first.balance == BikeBalance(1, 1, 3, 6, 1, 0, 0)
    assert engine.step().balance == BikeBalance(2, 0, 3, 6, 1, 0, 0)


def test_bad_event_delta_fails_on_the_first_event(monkeypatch):
    original = Interval.apply

    def corrupt(self, kind, event):
        return replace(original(self, kind, event), after=99)

    monkeypatch.setattr(Interval, "apply", corrupt)
    engine = SimulationEngine(start(), [Trip("first", T, T + M, "A", "B")])
    with pytest.raises(ConservationError, match="first"):
        engine.step()


def test_imbalance_stops_execution_before_publishing_wrong_snapshot(monkeypatch):
    original = Interval.finish

    def corrupt(self, stop):
        target = original(self, stop)
        return replace(
            target,
            stations=(replace(target.stations[0], inventory=2), target.stations[1]),
        )

    monkeypatch.setattr(Interval, "finish", corrupt)
    initial = start()
    engine = SimulationEngine(initial, [])
    with pytest.raises(ConservationError, match="전역"):
        engine.step()
    assert engine.snapshot is initial
    with pytest.raises(ConservationError, match="중단"):
        engine.step()
