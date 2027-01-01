"""A05 · 같은 지역 예산으로 비교하되 정책별로 독립된 승인·잠재액을 이어 간다."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from ai_backend.rebalancing.contracts import (
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    EventResult,
    MileageLedger,
    MileageState,
    Outcome,
    ReturnOption,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.budget import KST, allocate_month
from ai_backend.rebalancing.engine.mileage import planned_limits

JAN = datetime(2025, 1, 1, tzinfo=KST)
FEB = JAN.replace(month=2)
MIN = timedelta(minutes=1)
ACTIONS = {
    "A": StationAction(Mileage.RENTAL_200),
    "B": StationAction(Mileage.RETURN_200),
}


def plan(at=JAN, *, amount=10_000, source="EV-PRD-01 synthetic"):
    return allocate_month(
        at.strftime("%Y-%m"),
        {"seoul": 1, "daejeon": 1},
        source=source,
        as_of=at,
        annual_budget=240_000,
        paid_ytd=240_000 - amount * 2 * (13 - at.month),
    )


def city(at):
    return NetworkSnapshot(
        at, tuple(StationState(name, None, 10, 5, True) for name in ("A", "B", "C"))
    )


def roundtrip(state):
    return MileageState.from_dict(json.loads(json.dumps(state.to_dict())))


def event(t, key="ride", kind=EventKind.RENTAL):
    return EventResult(t, kind, key, "A", 1, 0, Outcome.APPLIED)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_seven_days_independent_policies_and_personal_limits(region):
    # 첫날 원장만 제공한다. 매일 900P의 자격은 있지만 같은 시민의 하루 한도는 600P다.
    # 5,200P에서 시작하므로 두 번째 날엔 월 한도가 먼저 걸린다.
    plans = [plan()]
    at = JAN.replace(day=13)
    state = MileageState(at, {"user": 5200}, city_spent=4100)
    approvals = []
    for day in range(7):
        rides = [
            Trip(f"{day}-{i}", at + 10 * MIN * i, at + 10 * MIN * i + 6 * MIN, "A", "B")
            for i in range(3)
        ]
        engine = SimulationEngine(
            city(at),
            rides,
            response=CitizenResponse(region=region),
            rider_ids={ride.trip_id: "user" for ride in rides},
            mileage_limits=planned_limits(region, at, plans),
            mileage_opening=state,
        )
        approvals.append(sum(engine.step(ACTIONS).approved_points for _ in range(144)))
        state = roundtrip(engine.mileage_state)
        at += timedelta(days=1)
        assert state.at == at
        assert state.city_spent == 4100 + sum(approvals)
        assert engine.budget.remaining == 10_000 - state.city_spent
        assert state.city_potential == 900 * (day + 1)
        assert state.daily == {}
    assert approvals == [600, 200, 0, 0, 0, 0, 0]
    assert state.monthly == {"user": 6000}
    assert state.city_spent == 4900 and state.city_potential == 6300
    # 다른 정책은 앞서 소비한 예산을 이어받지 않는다. 독립일의 시작 잔액만 경과일로 추정한다.
    other = SimulationEngine(
        city(at),
        [],
        response=CitizenResponse(region=region),
        mileage_limits=planned_limits(region, at, plans),
    )
    assert other.mileage_state.city_spent == 10_000 * 19 // 31
    assert other.mileage_state.city_potential == 0


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_r2_display_hidden_on_exhaustion_but_nominal_still_settled(region):
    def run(spent):
        # 실제 R2 난수로 대체 지점을 고르는 첫 운행을 찾는다.
        response = CitizenResponse(region=region)
        assert response.intercept == -1.5 and response.awareness_rate == 0.30
        key = next(
            str(i)
            for i in range(1000)
            if response.draw(JAN, str(i), EventKind.RENTAL, "aware") < 0.3
            and response.draw(JAN, str(i), EventKind.RENTAL)
            < response.probability(200, 50)
        )
        sim = SimulationEngine(
            city(JAN),
            [Trip(key, JAN, JAN + 6 * MIN, "A", "B")],
            response=response,
            return_options={"A": [ReturnOption.from_meters("C", 50)]},
            mileage_limits=planned_limits(region, JAN, [plan()]),
            mileage_opening=MileageState(JAN, {}, city_spent=spent),
        )
        result = sim.step({"C": StationAction(Mileage.RENTAL_200), "B": ACTIONS["B"]})
        return result, sim.mileage_state

    active, granted = run(0)
    exhausted, denied = run(10_000)
    assert active.choices[0].accepted and active.choices[0].offered_points == 200
    assert (
        active.opportunities[0].awareness_draw
        == exhausted.opportunities[0].awareness_draw
    )
    assert granted.city_spent == granted.city_potential == 300
    assert not exhausted.choices and exhausted.approved_points == 0
    assert denied.city_potential == 200
    assert exhausted.payments[0].reason == "city_monthly"


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_municipal_daily_cap_only_debits_approved_and_survives_restore(region):
    limits = planned_limits(region, JAN, [plan(), plan(FEB, amount=2800)])
    original = MileageLedger(JAN, ["ride"], limits=limits, region=region)
    assert original.daily_budget is None
    assert "city_daily" not in original.snapshot().to_dict()["limits"]
    limits = replace(limits, city_daily=True)
    book = MileageLedger(JAN, ["ride"], limits=limits, region=region)
    assert book.daily_budget.limit == 10000 // 31
    book.settle(event(JAN), 200)
    paid = book.settle(event(JAN + 6 * MIN, kind=EventKind.RETURN), 200)
    assert [(p.approved, p.reason) for p in paid] == [
        (200, "approved"),
        (0, "city_daily"),
    ]
    saved = roundtrip(book.snapshot())
    assert saved.city_potential == 300 and saved.city_spent == 200
    book = MileageLedger(
        saved.at, ["ride"], limits=limits, region=region, opening=saved
    )
    assert book.budget.remaining == 9800 and book.daily_budget.remaining == 122
    assert book.quote("ride", EventKind.RENTAL, "A", saved.at, 200) == 0
    assert book.quote("ride", EventKind.RENTAL, "A", saved.at, 100) == 100
    with pytest.raises(ValueError, match="자정"):
        MileageLedger(
            saved.at,
            ["ride"],
            limits=limits,
            region=region,
            opening=replace(saved, city_day_opening_spent=None),
        )
    book.advance(JAN + timedelta(days=1))
    assert book.daily_budget.remaining == 9800 // 30
    book.advance(FEB - MIN)
    assert book.daily_budget.remaining == 9800
    book.advance(FEB)
    assert book.daily_budget.remaining == 100
    book.advance(FEB.replace(month=3))
    assert book.daily_budget is None and book.limits.allocation_pending


def test_midnight_approval_uses_next_day_cap():
    late = FEB - 6 * MIN
    limits = replace(
        planned_limits("seoul", late, [plan(), plan(FEB, amount=2800)]), city_daily=True
    )
    book = MileageLedger(late, ["ride"], limits=limits)
    book.settle(event(late), 200)
    paid = book.settle(event(FEB, kind=EventKind.RETURN), 100)
    assert [p.approved for p in paid] == [0, 100]
    assert book.budget.remaining == 2700 and book.daily_budget.remaining == 0


def test_midnight_uses_new_allocation_and_discards_previous_balance():
    plans = [plan(FEB, amount=300), plan()]
    late = FEB - 5 * MIN
    book = MileageLedger(
        late,
        ["ride"],
        limits=planned_limits("seoul", late, plans),
        rider_ids={"ride": "r"},
        opening=MileageState(late, {"r": 6000}, city_spent=9500),
    )
    book.settle(event(late), 200)
    book.advance(FEB)
    assert book.budget.remaining == book.budget.limit == 300
    restored = MileageLedger(
        FEB,
        ["ride"],
        limits=planned_limits("seoul", FEB, reversed(plans)),
        rider_ids={"ride": "r"},
        opening=roundtrip(book.snapshot()),
    )
    paid = restored.settle(event(FEB, kind=EventKind.RETURN), 200)
    assert [p.approved for p in paid] == [200, 0]
    assert restored.snapshot().city_spent == 200
    assert restored.snapshot().city_potential == 300
    assert not restored.settle(event(FEB, kind=EventKind.RETURN), 200)


def test_missing_month_is_pending_and_zero_allocation_is_valid():
    book = MileageLedger(JAN, ["ride"], limits=planned_limits("seoul", JAN, [plan()]))
    book.advance(FEB)
    assert book.budget is None and book.limits.allocation_pending
    assert book.quote("ride", EventKind.RENTAL, "A", FEB, 100) == 0
    with pytest.raises(TypeError, match="고정"):
        book.allocate(FEB, 300)
    zero = MileageLedger(
        FEB, ["ride"], limits=planned_limits("seoul", FEB, [plan(FEB, amount=0)])
    )
    assert zero.budget.remaining == 0 and not zero.limits.allocation_pending
    zero.settle(event(FEB), 200)
    zero.settle(event(FEB + 5 * MIN, kind=EventKind.RETURN), 200)
    assert zero.snapshot().city_potential == 300 and not zero.snapshot().city_spent


def test_frozen_digest_cancellation_and_restore():
    limits = planned_limits("seoul", JAN, [plan()])
    book = MileageLedger(JAN, ["ride"], limits=limits)
    book.settle(event(JAN), 200)
    returned = event(JAN + 6 * MIN, kind=EventKind.RETURN)
    assert not book.settle(returned, 200, operating=None)
    assert book.cancel_pending("ride", book.at)
    assert not book.cancel_pending("ride", book.at)
    state = roundtrip(book.snapshot())
    restored = MileageLedger(state.at, ["ride"], limits=limits, opening=state)
    assert not restored.resolve("ride", state.at, operating=(True, True))
    assert not restored.settle(returned, 200)
    assert restored.snapshot().city_spent == restored.snapshot().city_potential == 0
    with pytest.raises(ValueError, match="한도 설정"):
        MileageLedger(
            state.at,
            ["ride"],
            limits=planned_limits("seoul", JAN, [plan(source="other")]),
            opening=state,
        )
    with pytest.raises(ValueError, match="월 예산표"):
        MileageLedger(JAN, [], limits=limits, region="daejeon")
    with pytest.raises(ValueError, match="월 예산표"):
        MileageLedger(FEB, [], limits=limits)
    with pytest.raises(ValueError, match="중복"):
        planned_limits("seoul", JAN, [plan(), plan()])
    with pytest.raises(ValueError, match="배정이 없습니다"):
        planned_limits("seoul", FEB, [plan()])
