"""대전 01시 운영일. 원자료·공유 폴더 없이 두 달의 합성 사건만 사용한다."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    Demand,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    RangeStatus,
    StationAction,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    EventResult,
    MileageLedger,
    MileageState,
    Opening,
    Outcome,
    ReturnLimit,
    Trip,
)
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.engine.inventory import InventoryPlanner
from ai_backend.rebalancing.engine.mileage import PlannedLimits, TrainingLimits
from ai_backend.rebalancing.engine.operating import TashuDay
from ai_backend.rebalancing.evaluation.calibrate import budget_evidence
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.seoul_continuity import TashuContinuation
from ai_backend.rebalancing.policies import rule_offer
from ai_backend.rebalancing.predictors import FixedDemandPredictor

M = timedelta(minutes=1)
D = timedelta(days=1)
MID = datetime(2026, 5, 1, tzinfo=KST)
FIRST = MID + 60 * M
END = FIRST + D
ZERO = Demand(0, 0)
FIXED = FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO))
ACTIONS = {
    "A": StationAction(Mileage.RENTAL_200),
    "B": StationAction(Mileage.RETURN_100),
}
REGION = "daejeon"
SPEC = TashuDay("week-1", "C")


def limits(at, amount=310000, *, daily=True, next_amount=600000):
    month = at.strftime("%Y-%m")
    next_month = (at.replace(day=1) + 32 * D).strftime("%Y-%m")
    return PlannedLimits(
        region=REGION,
        month=month,
        city_monthly=amount,
        city_daily=daily,
        schedule=((month, amount, "a" * 64), (next_month, next_amount, "b" * 64)),
    )


def make(at=FIRST, trips=(), stock=(5, 5)):
    rows = tuple(
        StationState(k, None, 10, v, True) for k, v in zip("AB", stock, strict=True)
    )
    return CityDay(
        "2026-04",
        NetworkSnapshot(at, rows),
        {"A": (36.3, 127.3), "B": (36.4, 127.4)},
        trips,
        (),
        frozenset(),
        {},
        {},
        0,
        (),
        region=REGION,
        return_limit=ReturnLimit.UNLIMITED,
    )


class Pay:
    def decide(self, observation):
        return {
            k: v
            for k, v in ACTIONS.items()
            if observation.snapshot.by_station[k].inventory is not None
        }


def engine(data, spec=SPEC, *, carry=None, cap=None, **kwargs):
    options = {}
    if carry:
        data = carry.prepare(data, None)
        ledger, walks, _ = carry.carry
        options.update(mileage_opening=ledger, walk_opening=walks)
        cap = ledger.limits
    sim = data.engine(
        lead_minutes=2,
        predictor=FIXED,
        operating_day=spec,
        policy=Pay(),
        response=CitizenResponse(region=REGION, intercept=None),
        mileage_limits=cap or limits(data.initial.at),
        **options,
        **kwargs,
    )
    if carry:
        carry.restore(sim)
    return sim


def ride(key, at, end=None):
    return Trip(key, at, end or at + 5 * M, "A", "B")


def event(at, key, kind=EventKind.RENTAL):
    return EventResult(at, kind, key, "A", 1, 0, Outcome.APPLIED)


def book(at=MID, *, opening=None, cap=None):
    return MileageLedger(
        at,
        ["ride", "pending", "new"],
        limits=cap or limits(at),
        region=REGION,
        opening=opening,
        operating=True,
    )


def restore(state):
    restored = MileageState.from_dict(json.loads(json.dumps(state.to_dict())))
    return book(state.at, opening=restored, cap=state.limits)


@pytest.mark.parametrize(("dj", "target"), [(3, 3), (5, 5), (7, 7)])
def test_dj_adjustment_and_all_carry(dj, target):
    spec = replace(SPEC, mode="full", dj=dj)
    state = make(stock=(0, 12)).initial
    first, _ = spec.adjust(state, first=True)
    assert [s.inventory for s in first.stations] == [target, target]
    same, audit = spec.adjust(state, first=False)
    assert same == state and audit["gross"] == 0
    rows = tuple(
        StationState(k, None, 10, n, True)
        for k, n in zip("ABC", (0, 3, 8), strict=True)
    )
    _, audit = replace(spec, mode="basic", dj=5).adjust(
        NetworkSnapshot(FIRST, rows), first=False
    )
    assert [audit[k] for k in ("added", "removed", "net", "gross")] == [7, 3, 4, 10]


@pytest.mark.parametrize("conflict", ["I00", "I02"])
def test_inventory_conflict_only_when_inputs_complete(conflict):
    planner = InventoryPlanner(2, 2, None, tashu_conflict=conflict)

    def view(f, stock=5):
        return planner.observe(
            make(MID, stock=(stock, 0)).initial, {"A": f}, full_plan=True, region=REGION
        )

    bad = view(StationForecast(Demand(6, 0), Demand(0, 10), ZERO))
    assert planner.conflicts["A"] == (8, 4)
    assert bad.range_plans["A"].conflict == 4
    if conflict == "I02":
        assert bad.ranges["A"] == InventoryRange(5, 6, 7)
        assert (
            view(StationForecast(Demand(6, 0), Demand(0, 9), ZERO)).ranges["A"].target
            == 6
        )
    else:
        assert bad.range_status["A"] == RangeStatus.INFEASIBLE
    assert view(StationForecast(Demand(6, 0), ZERO, ZERO)).ranges[
        "A"
    ] == InventoryRange(8, 8, 8)
    assert (
        view(StationForecast(ZERO, ZERO)).range_status["A"] == RangeStatus.MISSING_120M
    )
    assert not view(StationForecast(ZERO, ZERO, ZERO), None).ranges
    assert rule_offer(1.5, 2, 1, 3) == Mileage.RETURN_100


def test_real_cutoff_for_midnight_plan_and_no_01_refresh():
    data = make()
    at = FIRST - 2 * M
    opening = Opening(stations=data.initial.stations, observed_at=at, received_at=at)
    midnight = replace(data.initial, at=MID, lead_minutes=2)
    sim = engine(replace(data, opening=opening), midnight_snapshot=midnight)
    assert not sim.full_plan and sim.observe().range_plans["A"].calculated_at == MID
    for _ in range(6):
        sim.step()
    assert (
        sim.full_plan and sim.observe().range_plans["A"].calculated_at == MID + 120 * M
    )
    with pytest.raises(ValueError, match="자정"):
        engine(data, midnight_snapshot=replace(midnight, at=FIRST))


def test_u0_and_u2_opening_difference():
    at = MID + 8 * D
    cap = limits(at, 2314921)
    old = MileageLedger(at, [], limits=cap, region=REGION)
    new = book(at, cap=cap)
    assert old.budget.remaining == 1717523 and new.budget.remaining == 1717621
    assert sum(new.snapshot().monthly.values()) == 597300
    assert max(new.snapshot().monthly.values()) <= 4800
    assert new.snapshot().monthly == book(at, cap=cap).snapshot().monthly
    training = book(at, cap=TrainingLimits(region=REGION, month="2026-05"))
    assert (
        not training.snapshot().monthly
        and training.budget is None
        and training.daily_budget is None
    )
    with pytest.raises(ValueError, match="배분"):
        book(at, cap=limits(at, 2000000000))


def transact(ledger, at):
    ledger.settle(event(at, "ride"), 200)
    paid = ledger.settle(event(at + 5 * M, "ride", EventKind.RETURN), 100)
    assert sum(p.approved for p in paid) == 300
    return paid


def test_pending_cancel_is_not_restoration():
    ledger = book()
    assert ledger.daily_budget.remaining == 10000
    transact(ledger, MID + M)
    ledger.settle(event(MID + 7 * M, "pending"), 100)
    assert ledger.cancel_pending("pending", MID + 8 * M)
    assert not ledger.cancel_pending("pending", MID + 9 * M)
    ledger.advance(FIRST)
    copied = restore(ledger.snapshot())
    assert copied.daily_budget.remaining == 9700 and copied.budget.remaining == 309700
    with pytest.raises(ValueError, match="자정"):
        restore(replace(ledger.snapshot(), city_day_opening_spent=None))
    with pytest.raises(ValueError):
        book(
            FIRST,
            cap=replace(ledger.limits, city_daily=False),
            opening=ledger.snapshot(),
        )


def synthetic_reconstruction(state, approved, events):
    # 합성 근거를 검산하는 테스트 전용 계산. 원장 API에는 환불 동작을 만들지 않는다.
    paid = {(p.trip_id, p.kind): (p.rider_id, p.approved) for p in approved}
    seen = set()
    for key, source, at, amount in events:
        if (
            key in seen
            or source not in paid
            or at.date() != state.at.date()
            or paid[source][1] != amount
        ):
            raise ValueError("복원 근거")
        seen.add(key)
        del paid[source]
    assert len({r for r, _ in paid.values()}) == 1
    rider = next(iter(paid.values()))[0]
    net = sum(n for _, n in paid.values())
    return replace(
        state, paid=paid, daily={rider: net}, monthly={rider: net}, city_spent=net
    ), seen


def test_approved_100_restored_once_at_u2_and_u4():
    ledger = book()
    approved = transact(ledger, MID + M)
    ledger.advance(FIRST)
    state = ledger.snapshot()
    evidence = ("restore-1", ("ride", EventKind.RETURN), MID + 9 * M, 100)
    rebuilt, keys = synthetic_reconstruction(state, approved, [evidence])
    rider = approved[0].rider_id
    saved = replace(
        state,
        monthly={rider: 200},
        daily={rider: 200},
        city_spent=200,
        paid={("ride", EventKind.RENTAL): (rider, 200)},
    )
    assert saved == rebuilt and keys == {"restore-1"}
    for base in [saved, rebuilt]:
        restored = restore(base)
        assert (
            restored.daily_budget.remaining == 9800
            and restored.budget.remaining == 309800
        )
        assert restored.snapshot().finished == frozenset({"ride"})
        assert not restored.settle(event(FIRST, "ride"), 100)
        restored.advance(MID + D)
        assert restored.daily_budget.remaining == 10326
        restored.settle(event(MID + D + 5 * M, "new"), 200)
        restored.settle(event(MID + D + 10 * M, "new", EventKind.RETURN), 0)
        restored.advance(END)
        assert restore(restored.snapshot()).daily_budget.remaining == 10126
    for invalid in [
        [evidence, evidence],
        [(*evidence[:2], MID + D, 100)],
        [(*evidence[:3], 200)],
    ]:
        with pytest.raises(ValueError, match="복원"):
            synthetic_reconstruction(state, approved, invalid)


@pytest.mark.parametrize("daily", [False, True])
def test_month_boundary_and_settlement(daily):
    first = FIRST - D
    trips = (
        ride("old", MID - 6 * M),
        ride("new", MID),
        ride("edge", FIRST - 5 * M, FIRST),
        ride("remain", FIRST - 2 * M, FIRST + 120 * M),
    )
    sim = engine(
        make(first, trips), cap=limits(first, 300000, daily=daily, next_amount=310000)
    )
    report = run_day(sim, mock=False)
    assert report["steps"] == 144 and report["coverage"]["full_plans"] == 12
    assert report["mileage"]["episode_approved_points"] == 800
    assert report["mileage"]["approved_points"] == 600
    assert report["reward"]["seoul"]["approved_points"] == 800
    budget = report["mileage"]["budget"]
    before, after = budget["calendar_days"]
    assert [before["approved_points"], after["approved_points"]] == [300, 500]
    assert after["opening_remaining"] == 310000 and after["closing_remaining"] == 309500
    assert budget_evidence(first.date(), budget)["preparation_spent"] == 0
    if daily:
        assert after["daily"]["closing_remaining"] == 9500
    else:
        assert before["daily"] is after["daily"] is None
    settlement = sim.settle_day()
    assert sim.settle_day() is settlement and sim.snapshot.at == FIRST + 120 * M
    assert [p.approved for p in settlement.payments] == [200]
    assert set(sim.in_transit) == {"remain"}
    assert report["settlement"]["operating_end"]["at"] == FIRST.isoformat()
    assert report["balance_error"] == 0


@pytest.mark.parametrize("mode", ["basic", "full"])
def test_intermediate_01_carries_cutoff_tail_plan_and_ledger(mode):
    spec = replace(SPEC, mode=mode, terminal=False)
    sim = engine(
        make(
            trips=(
                ride("early", END - 50 * M),
                ride("last", END - 5 * M, END),
                ride("tail", END - M, END + 15 * M),
            )
        ),
        spec,
    )
    for _ in range(138):
        sim.step()
    assert sim.snapshot.at == MID + D and sim.daily_budget.remaining == 10333
    with pytest.raises(ValueError):
        sim.settle_day()
    for _ in range(6):
        sim.step()
    assert sim.daily_budget.remaining == 10033
    with pytest.raises(ValueError):
        sim.step()
    link = TashuContinuation(sim)
    nxt = engine(make(END), replace(spec, terminal=True), carry=link)
    assert nxt._window.snapshot.by_station["A"].inventory == 3
    assert nxt.snapshot.by_station["A"].inventory == (5 if mode == "basic" else 2)
    assert link.audit["gross"] == (4 if mode == "basic" else 0)
    assert nxt.balance.riding == 2 and nxt.daily_budget.remaining == 10033
    assert nxt.observe().range_plans["A"].calculated_at == MID + D
    assert nxt.step().approved_points == 300 and nxt.daily_budget.remaining == 9733
    assert nxt.observe().snapshot.by_station["A"].recent_10m == Usage(1, 0)
    assert nxt.step().approved_points == 300
    assert nxt.step().approved_points == 0
    with pytest.raises(ValueError, match="정책"):
        engine(make(END), replace(spec, policy="B"), carry=link)


def test_six_preparation_slots_do_not_enter_score():
    prep = engine(
        make(MID, (ride("prep", MID + 11 * M),)), replace(SPEC, preparing=True)
    )
    for _ in range(6):
        prep.step()
    assert prep.daily_budget.remaining == 9700
    prepared = TashuContinuation(prep)
    with pytest.raises(ValueError):
        prep.settle_day()
    sim = engine(make(), carry=prepared)
    assert sim.mileage_assumptions["history"] == "U2"
    report = run_day(sim, mock=False)
    assert report["mileage"]["episode_approved_points"] == 0
    assert report["reward"]["seoul"]["approved_points"] == 0
    assert (
        budget_evidence(FIRST.date(), report["mileage"]["budget"])["preparation_spent"]
        == 300
    )


@pytest.mark.parametrize("preparation", [True, False])
def test_net_approval_through_01_boundary(preparation):
    start = MID if preparation else FIRST - D
    cap = limits(start, 310000 if preparation else 300000, next_amount=310000)
    spec = replace(SPEC, mode="basic", terminal=False, preparing=preparation)
    sim = engine(make(start, (ride("ride", MID + 11 * M),)), spec, cap=cap)
    payments = [
        p for _ in range(2 if preparation else 140) for p in sim.step().payments
    ]
    assert sim.snapshot.at == MID + 20 * M and sim.daily_budget.remaining == 9700
    # 테스트에서만 같은 날 확정 복원된 원장을 주입하고 나머지 4칸과 01시 인계를 실행한다.
    evidence = ("restore-1", ("ride", EventKind.RETURN), MID + 19 * M, 100)
    rebuilt, _ = synthetic_reconstruction(sim.mileage_state, payments, [evidence])
    sim._ledger = restore(rebuilt)
    for _ in range(4):
        sim.step()
    following = engine(
        make(),
        replace(spec, terminal=True, preparing=False),
        carry=TashuContinuation(sim),
    )
    assert following.mileage_assumptions["history"] == ("U2" if preparation else "U4")
    assert following.mileage_state == sim.mileage_state
    assert (
        following.daily_budget.remaining == 9800
        and following.budget.remaining == 309800
    )
    assert following.mileage_state.finished == frozenset({"ride"})


@pytest.mark.parametrize("amount", [0, 200, 300, 310000])
def test_daily_off_matches_monthly_only(amount):
    cap = limits(MID, amount, daily=False)
    ids = ["ride", "pending", "new"]
    old = MileageLedger(MID, ids, limits=cap, region=REGION)
    new = book(cap=cap)
    for i, k in enumerate(ids):
        for shift, kind, points in [
            (0, EventKind.RENTAL, 200),
            (5, EventKind.RETURN, 100),
        ]:
            row = event(MID + (10 * i + shift) * M, k, kind)
            assert old.settle(row, points) == new.settle(row, points)
            assert new.daily_budget is None and old.budget == new.budget
    assert new.snapshot().paid == old.snapshot().paid


def test_year_rollover_and_invalid_saved_total():
    at = datetime(2026, 12, 31, tzinfo=KST)
    ledger = book(at, cap=limits(at, next_amount=620000))
    ledger.advance(at + D)
    assert ledger.daily_budget.remaining == 20000 and ledger.budget.remaining == 620000
    assert not ledger.snapshot().monthly
    with pytest.raises(ValueError, match="합계"):
        restore(replace(ledger.snapshot(), city_spent=100))


@pytest.mark.parametrize("mode", ["basic", "full"])
def test_regional_days_preserve_fleet_and_clock(tmp_path, monkeypatch, mode):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.experiment_settings import Experiment
    from ai_backend.rebalancing.independent_run import IndependentDays
    from ai_backend.rebalancing.regions import get_region

    fixture_inputs(monkeypatch, tmp_path, REGION)
    area = get_region(REGION)
    inputs = area.inputs()
    split = load_registered_split(REGION, "v002")
    days = split.comparison_days()
    with DayCache(days) as store:
        prepared = IndependentDays(
            tmp_path,
            area,
            days,
            "development",
            store,
            Experiment(lead_minutes=2),
            date_split=split,
            daily_budget=True,
        )
        for day in days:
            raw = inputs.load_day(tmp_path, day, tmp_path)
            start = raw.initial.at + 60 * M
            trip = replace(raw.trips[0], start=start + 300 * M, end=start + 308 * M)
            data = replace(
                raw,
                initial=replace(raw.initial, at=start),
                trips=(trip,),
                return_limit=ReturnLimit.UNLIMITED,
                opening=Opening(observed_slots=frozenset()),
            )
            prepared.add(day, data, FIXED)
        spec = TashuDay("jan", "B", mode=mode, terminal=False)
        prev, _, _ = prepared.build(days[0], 42, "B", operating=spec)
        report = run_day(prev, mock=False, terminal=False)
        assert report["balance_error"] == 0
        link = TashuContinuation(prev)
        nxt, _, _ = prepared.build(
            days[1], 42, "B", continuation=link, operating=replace(spec, terminal=True)
        )
        assert link.audit["gross"] == (2 if mode == "basic" else 0)
        assert nxt.mileage_assumptions["history"] == "U4"
        assert nxt.daily_budget == prev.daily_budget
        assert run_day(nxt, mock=False)["balance_error"] == 0
        from ai_backend.rebalancing.evaluation import (
            independent_comparison as compare,
        )
        from ai_backend.rebalancing.evaluation import (
            recording,
        )

        monkeypatch.setattr(compare, "root", lambda region: tmp_path / "replays")
        monkeypatch.setattr(recording, "root", lambda region: tmp_path / "replays")
        initial = prepared.build(days[0], 42, "B", operating=spec)[0]
        meta = {
            "region": REGION,
            "calendar": split.calendar,
            "split": split.identity(),
            "dispatch": compare.dispatch_record(
                {str(days[0]): initial.input_signature()}, prepared.dispatch
            ),
            "forecast": {"version": inputs.average_version},
            "carry_mode": mode,
        }
        results = list(
            compare._sample_days(
                prepared,
                days,
                42,
                "baseline",
                None,
                meta,
                lambda msg: None,
                ("B", "C"),
                {},
            )
        )
        assert len(results) == 14
        for i, (_, items, _) in enumerate(results):
            for policy in ("B", "C"):
                row = items[policy]
                op = row["operating_day"]
                assert op["mode"] == mode and op["terminal"] == (i % 7 == 6)
                assert op["history"] == ("U2" if i % 7 == 0 else "U4")
                assert op["block"] == str(days[i - i % 7])
                assert len(row["calendar_days"]) == 2
                if i % 7:
                    assert op["handover"]["error"] == 0
                    assert (
                        row["opening_remaining"]
                        == results[i - 1][1][policy]["remaining_after_settlement"]
                    )
                else:
                    assert op["handover"] is None


def test_latest_midnight_plan_or_verified_reconstruction():
    from ai_backend.rebalancing.engine.operating import MidnightPlan

    data = make()
    at = FIRST - 2 * M
    opened = replace(
        data,
        opening=Opening(stations=data.initial.stations, observed_at=at, received_at=at),
    )
    target = InventoryRange(1, 2, 3)
    plan = MidnightPlan(
        "saved", "v4", "I00", MID, MID + 120 * M, at, (("A", None, 10, target),)
    )
    snap = replace(data.initial, at=MID, lead_minutes=2)
    sim = engine(
        opened, midnight_snapshot=snap, midnight_plan=plan, midnight_input_id="v4"
    )
    assert sim.observe().ranges == {"A": target} and not sim.full_plan
    for _ in range(6):
        sim.step()
    assert sim.observe().ranges["A"] != target
    for bad in (
        replace(plan, received_at=at + M),
        replace(plan, valid_until=FIRST),
        replace(plan, input_id="other"),
        replace(plan, conflict="I02"),
        replace(plan, rows=plan.rows * 2),
        replace(plan, rows=(("A", None, 11, target),)),
        replace(plan, rows=(("A", "x", 10, target),)),
    ):
        blocked = engine(opened, midnight_plan=bad, midnight_input_id="v4")
        assert not blocked.observe().ranges
        rebuilt = engine(
            opened, midnight_snapshot=snap, midnight_plan=bad, midnight_input_id="v4"
        )
        assert rebuilt.observe().ranges["A"] != target
        assert rebuilt.plan_source == {"reconstructed": "v4"}


def test_winter_requests_and_offers_only_rentals_closed():
    first = FIRST.replace(month=2)
    open_at = first + 240 * M
    sim = engine(make(first, (ride("closed", open_at - M), ride("allowed", open_at))))
    for _ in range(23):
        sim.step()
    closed = sim.step()
    assert not closed.events
    actions = closed.plan.decision.actions
    assert (
        actions["A"].mileage == Mileage.NONE
        and actions["B"].mileage == Mileage.RETURN_100
    )
    assert sim.step().approved_points == 300
    assert sim.mileage_state.finished == frozenset({"allowed"})


def test_cross_month_u0_has_no_city_limit():
    at = FIRST - D
    sim = engine(
        make(at, (ride("old", MID - 6 * M), ride("new", MID))),
        cap=TrainingLimits(region=REGION, month="2026-04"),
    )
    report = run_day(sim, mock=False)
    assert (
        report["mileage"]["budget"] is None
        and report["mileage"]["episode_approved_points"] == 600
    )
    assert sim.mileage_state.limits.month == "2026-05"
    assert sum(sim.mileage_state.monthly.values()) == 300


def test_calendar_tampering_rejected():
    from ai_backend.rebalancing.evaluation.operating_budget import check_calendar_budget

    report = run_day(engine(make(trips=(ride("a", FIRST + 30 * M),))), mock=False)
    budget = report["mileage"]["budget"]
    budget["calendar_days"][-1]["daily"]["opening_remaining"] -= 100
    with pytest.raises(ValueError, match="일 한도"):
        check_calendar_budget(budget, 300)


def test_missing_month_does_not_partially_reset():
    at = MID - D
    cap = limits(at, 300000)
    ledger = book(at, cap=replace(cap, schedule=cap.schedule[:1]))
    before = ledger.snapshot()
    with pytest.raises(ValueError, match="배정"):
        ledger.advance(MID)
    assert ledger.snapshot() == before


def test_u2_zero_preparation_and_corrupt_daily_amount():
    ledger = book()
    ledger.advance(FIRST)
    assert restore(ledger.snapshot()).daily_budget.remaining == 10000
    with pytest.raises(ValueError, match="일 합계"):
        restore(replace(ledger.snapshot(), city_spent=100, monthly={"sim-1": 100}))
    with pytest.raises(ValueError):
        restore(
            replace(
                ledger.snapshot(),
                city_spent=10100,
                monthly={f"sim-{i}": 100 for i in range(101)},
                daily={f"sim-{i}": 100 for i in range(101)},
            )
        )


def test_common_basis_keeps_station_and_fleet_conditions():
    from ai_backend.rebalancing.evaluation.independent_comparison import _common

    first = engine(make()).input_signature()
    first.update(
        routes={"network_sha256": "truck-position-1", "schedule": "shift"},
        fleet_basis_sha256="fixed",
    )
    other = {
        **first,
        "routes": {**first["routes"], "network_sha256": "truck-position-2"},
        "ledger_sha256": "spent",
    }
    assert _common(first, None) != _common(other, None)
    assert _common(first, "previous") == _common(other, "previous")
    for k in ("fleet_basis_sha256", "operating_basis_sha256", "trips_sha256"):
        assert _common(first, "previous") != _common(
            {**other, k: "changed"}, "previous"
        )
