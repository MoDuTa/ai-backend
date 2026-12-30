"""P46 · 독립일의 자정, 승인 원장, 미완료 차량과 기한 경계를 확인한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
    TruckTask,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    MileageLimits,
    MileageState,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.evaluation.comparison import _totals
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.fieldops import Visit
from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet

M = timedelta(minutes=1)
AT = datetime(2025, 1, 31, tzinfo=timezone(timedelta(hours=9)))
END = AT + timedelta(days=1)
A = StationState("A", "west", 10, 2, True)
B = StationState("B", "east", 10, 0, True)
CITY = NetworkSnapshot(AT, (A, B), (CenterState("west"), CenterState("east")))
RIDE = Trip("late", END - 5 * M, END + 20 * M, "A", "B")
ACTIONS = {
    "A": StationAction(Mileage.RENTAL_200),
    "B": StationAction(Mileage.RETURN_200),
}


def test_month_end_loads_settlement_plan_and_charges_next_month(tmp_path, monkeypatch):
    from ai_backend.rebalancing import independent_run
    from ai_backend.rebalancing.engine.budget import allocate_month, save_plan
    from ai_backend.rebalancing.engine.mileage import planned_limits
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.setattr(independent_run, "_holidays", lambda *_: (set(), True))
    root = tmp_path / "config" / "rebalancing" / "budgets"
    area = get_region("seoul")

    def prepare(day):
        return independent_run.IndependentDays(
            tmp_path, area, [day], "development", None, None
        )

    def publish(at):
        plan = allocate_month(
            at.strftime("%Y-%m"), {"seoul": 1}, source="fixture", as_of=at
        )
        save_plan(root, plan)
        return plan

    january = publish(AT.replace(day=1))
    assert prepare(AT.date().replace(day=30)).plans == (january,)
    with pytest.raises(FileNotFoundError):
        prepare(AT.date())
    february = publish(END)
    days = prepare(AT.date())
    assert days.plans == (january, february)
    sim = SimulationEngine(
        replace(CITY, at=END - 10 * M),
        [replace(RIDE, end=END + 5 * M)],
        mileage_limits=planned_limits(area.id, AT, days.plans),
    )
    sim.step(ACTIONS)
    closed = sim.settle_day()
    assert closed.final.ledger.city_potential == closed.final.ledger.city_spent == 200
    assert closed.reward.seoul.approved_points == 200


@pytest.mark.parametrize("cross_month", [True, False])
def test_settlement_exhaustion_belongs_to_payment_month(cross_month):
    class Policy:
        def decide(self, observation):
            return ACTIONS

    shift = timedelta(days=0 if cross_month else 1)
    trip = replace(RIDE, start=RIDE.start - shift, end=RIDE.end - shift)
    sim = SimulationEngine(
        replace(CITY, at=AT - shift),
        [trip],
        policy=Policy(),
        mileage_limits=MileageLimits(city_monthly=200),
        mileage_opening=MileageState(AT - shift, {}),
    )
    report = run_day(sim, mock=False)["mileage"]
    assert report["episode_approved_points"] == 200
    assert report["budget"]["closing_remaining"] == 200
    assert report["budget"]["exhausted_at"] == (
        None if cross_month else trip.end.isoformat()
    )


def test_month_end_payment_no_new_requests_and_no_next_day_denominators():
    class Policy:
        calls = 0

        def decide(self, observation):
            self.calls += 1
            assert observation.snapshot.at < END
            return ACTIONS

    policy = Policy()
    tomorrow = Trip("next", END, END + M, "A", "B")
    external = Trip("new", END, END + M, "outside", "B")
    sim = SimulationEngine(
        CITY,
        [RIDE, tomorrow, external],
        external_stations=["outside"],
        policy=policy,
        mileage_limits=MileageLimits(city_monthly=200, daily=200, monthly=200),
        mileage_opening=MileageState(AT, {"r": 200}, {"r": 200}, city_spent=200),
        rider_ids={"late": "r", "next": "r", "new": "r"},
    )
    steps = []
    report = run_day(sim, mock=False, on_step=steps.append)
    assert len(steps) == policy.calls == report["steps"] == 144
    assert report["final"]["riding"] == 1
    assert report["first_return"]["attempts"] == 0
    assert report["mileage"]["approved_points"] == 0
    assert report["mileage"]["budget"]["closing_remaining"] == 0
    assert report["mileage"]["episode_approved_points"] == 200
    assert report["mileage"]["potential_points"] == 0
    assert report["mileage"]["settlement_potential"] == 200
    assert report["mileage"]["episode_potential_points"] == 200
    assert report["reward"]["seoul"]["empty_minutes"] == 1440
    assert report["reward"]["seoul"]["empty_coverage_minutes"] == 2880
    extra = report["settlement"]
    assert extra["reward"]["score"] == pytest.approx(-0.04)
    assert extra["reward"]["empty_coverage_minutes"] == 0
    assert extra["midnight"]["unsettled_points"] == 200
    assert extra["final"]["unsettled_points"] == 0
    assert extra["final"]["balance"]["total"] == 2
    assert report["reward"]["seoul"]["score"] == pytest.approx(
        sum(s.reward.seoul.score() for s in steps) - 0.04
    )
    assert {
        r["center_id"]: r["approved_points"] for r in report["reward"]["by_center"]
    } == {"west": 200, "east": 0}
    settled = sim.settle_day()
    assert sim.settle_day() is settled
    assert settled.midnight.ledger.city_spent == settled.final.ledger.city_spent == 200
    assert settled.final.ledger.daily == {"r": 200}
    assert settled.final.ledger.finished == {"late"}
    assert [(p.kind, p.approved, p.at) for p in settled.payments] == [
        (EventKind.RENTAL, 200, RIDE.end)
    ]
    assert [e.event_id for e in settled.events] == ["late"]
    assert settled.midnight.snapshot.by_station["B"].inventory == 0
    assert settled.final.snapshot.by_station["B"].inventory == 1
    with pytest.raises(RuntimeError, match="정산"):
        sim.step()


@pytest.mark.parametrize("minute", [0, 19, 20, 21])
def test_deadline_is_exclusive_and_pending_cost_is_not_prepaid(minute):
    sim = SimulationEngine(
        replace(CITY, at=END - 10 * M),
        [replace(RIDE, end=END + minute * M)],
        settlement_minutes=20,
    )
    with pytest.raises(ValueError, match="자정"):
        sim.settle_day()
    sim.step(ACTIONS)
    closed = sim.settle_day()
    late = minute >= 20
    assert closed.final.balance.riding == late
    assert closed.final.summary()["unsettled_points"] == 200 * late
    assert closed.reward.seoul.approved_points == 200 * (not late)
    assert closed.reward.seoul.failures == closed.reward.seoul.abandonments == 0
    assert closed.final.balance.total == closed.midnight.balance.total


def test_held_return_is_separate_from_day_service_and_abandonment():
    sim = SimulationEngine(
        replace(CITY, stations=(A, replace(B, inventory=10))), [RIDE]
    )
    report = run_day(sim, mock=False)
    assert report["first_return"]["attempts"] == 0
    assert report["settlement"]["returns"] == {"full": 1}
    assert report["settlement"]["final"]["balance"]["held"] == 1
    assert report["reward"]["seoul"]["abandonments"] == 0
    stats = _totals(
        {
            **report,
            "operations": dict.fromkeys(
                ("unassigned_units", "cancellations", "cancelled_m", "distance_m"), 0
            ),
        }
    )
    assert stats["return_failed"] == stats["failures"] == 0
    assert stats["settlement_failures"] == 1


def test_daejeon_same_month_keeps_city_spend_and_checks_available_budget():
    start = AT - 20 * M
    sim = SimulationEngine(
        replace(CITY, at=start),
        [replace(RIDE, start=AT - 5 * M, end=AT + 20 * M)],
        lead_minutes=2,
        response=CitizenResponse(region="daejeon"),
        mileage_limits=MileageLimits(city_monthly=250),
        mileage_opening=MileageState(start, {}, city_spent=100, region="daejeon"),
    )
    sim.step()  # 첫 선행 재고는 미확인이므로 다음 회차부터 적용한다.
    sim.step(ACTIONS)
    settled = sim.settle_day()
    assert settled.final.ledger.region == "daejeon"
    assert settled.final.ledger.city_spent == 100
    assert settled.payments[0].reason == "city_monthly"
    assert settled.reward.seoul.approved_points == 0


def test_intermediate_midnight_carries_payment_into_next_day_once():
    class Policy:
        def decide(self, observation):
            return ACTIONS

    sim = SimulationEngine(CITY, [RIDE], policy=Policy())
    first = run_day(sim, mock=False, terminal=False)
    assert first["mileage"]["settlement_potential"] == 0
    assert first["mileage"]["episode_potential_points"] == 0
    assert (
        first["settlement"] is None and first["mileage"]["episode_approved_points"] == 0
    )
    assert sim.snapshot.at == END and sim.balance.riding == 1
    second = run_day(sim, mock=False)
    assert (
        second["mileage"]["approved_points"]
        == second["reward"]["seoul"]["approved_points"]
        == 300
    )
    assert second["first_return"]["attempts"] == 1
    assert second["settlement"]["reward"]["score"] == 0
    assert not sim.settle_day().payments


def test_replayed_finished_trip_moves_bike_without_second_award():
    sim = SimulationEngine(replace(CITY, at=END - 10 * M), [RIDE])
    sim.step(ACTIONS)
    closed = sim.settle_day()
    # 독립 대조용으로 동일 이월 ID를 확정 원장에 재생한다. 재고만 이동해야 한다.
    at = closed.final.snapshot.at
    replay = SimulationEngine(
        replace(CITY, at=at),
        [],
        carry_in=[replace(RIDE, end=at)],
        mileage_opening=closed.final.ledger,
    )
    result = replay.step(ACTIONS)
    assert result.snapshot.by_station["B"].inventory == 1
    assert result.balance.riding == 0 and result.balance.total == 3
    assert not result.payments
    assert result.reward.seoul.approved_points == 0
    assert replay.mileage_state.city_spent == 200


def test_manual_completion_is_idempotent_and_deadline_preserves_work():
    center = CenterState("west", 1, 0, 0, 15)
    sim = SimulationEngine(
        NetworkSnapshot(END - 10 * M, (A,), (center,)), [], settlement_minutes=10
    )
    job = TruckCompletion("x/1", END, TruckTask("T", "A", pickup=1))
    sim.schedule_completion(job)
    sim.schedule_completion(job)
    sim.schedule_completion(replace(job, completion_id="x/2", at=END + 10 * M))
    sim.step()
    extra = sim.settle_day()
    assert extra.completed_tasks == (job.task,)
    assert extra.midnight.summary()["pending_units"] == 2
    assert extra.final.summary()["pending_units"] == 1
    assert extra.final.balance.trucks == 1
    assert sim.settle_day() is extra


def test_vehicle_finishes_partial_service_and_returns_without_dispatch(monkeypatch):
    depot, station = (37.5, 127.0), (37.51, 127.0)
    truck = Truck(
        "T",
        "west",
        station,
        route=(
            Visit("v", "west", "A", pickup=1, started=True),
            Visit("later", "west", "A", pickup=1),
        ),
    )
    fleet = VehicleFleet(
        [truck], {"west": depot}, {"A": station}, RoutingSettings(service_seconds=720)
    )
    # 이미 진행 중인 방문만 둔다. 정산에서 다시 배차하면 실패한다.
    calls = []

    def dispatch(decision):
        calls.append(decision)
        return {}

    monkeypatch.setattr(fleet, "dispatch", dispatch)
    initial = NetworkSnapshot(END - 10 * M, (A,), (CenterState("west", 1, 0, 0, 15),))
    sim = SimulationEngine(initial, [], vehicles=fleet)
    step = sim.step()
    assert step.reward.seoul.handling_minutes == 10
    extra = sim.settle_day()
    assert extra.reward.seoul.handling_minutes == 2
    assert (
        extra.reward.seoul.distance_km == fleet.settings.distance(station, depot) / 1000
    )
    assert extra.midnight.trucks["T"]["service_left_seconds"] == 120
    assert extra.final.trucks["T"]["position"] == depot
    assert extra.summary()["deferred_units"] == 1
    assert [e.event_id for e in extra.events] == ["v/qr/1"]
    assert len(calls) == 1
    assert sim.settle_day() is extra
    assert fleet.metrics["handling_seconds"] == 720
    assert fleet.metrics["distance_m"] == fleet.metrics["return_m"] > 0
    assert extra.final.balance.trucks == 1
