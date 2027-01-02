"""서울시 재배치 C0. 기존 규칙 C와 지급·심사 경계를 분리한다."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from ai_backend.rebalancing.adapters import seoul_campaign as sources
from ai_backend.rebalancing.contracts import (
    Mileage,
    NetworkSnapshot,
    PolicyInput,
    StationState,
)
from ai_backend.rebalancing.engine import (
    EventKind,
    EventResult,
    MileageState,
    Outcome,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.seoul_campaign import (
    KST,
    SeoulCampaign,
    SeoulLedger,
    campaign_period,
)

AT = datetime(2025, 8, 11, 7, tzinfo=KST)
M = timedelta(minutes=1)
STATIONS = tuple(StationState(k, None, 10, 4, True) for k in ("1", "2", "3"))


def campaign(at=AT, holiday=False, **options):
    return SeoulCampaign(
        at.date(), holiday, frozenset({"1"}), frozenset({"2"}), "test", **options
    )


@pytest.mark.parametrize(
    "hour, minute, active",
    [
        (6, 50, False),
        (7, 0, True),
        (8, 50, True),
        (9, 0, False),
        (17, 0, True),
        (19, 0, False),
    ],
)
def test_direction_and_peak(hour, minute, active):
    now = AT.replace(hour=hour, minute=minute)
    obs = PolicyInput(NetworkSnapshot(now, STATIONS), {})
    actions = campaign().decide(obs)
    assert [a.mileage for a in actions.values()] == (
        [Mileage.RENTAL_100, Mileage.RETURN_100, Mileage.NONE]
        if active
        else [Mileage.NONE] * 3
    )
    assert all(a.intervention is None for a in actions.values())


def test_period_and_holidays():
    assert campaign_period(date(2026, 5, 3)) is None
    assert campaign_period(date(2026, 5, 4))[0] == date(2026, 5, 4)
    assert campaign_period(date(2026, 11, 30))[1] == date(2026, 11, 30)
    assert campaign_period(date(2026, 12, 1)) is None
    assert not campaign(holiday=True).active(AT)
    saturday = AT.replace(day=16)
    assert not campaign(saturday).active(saturday)
    with pytest.raises(ValueError, match="지역"):
        campaign().decide(
            PolicyInput(NetworkSnapshot(AT, STATIONS), {}, region="daejeon")
        )


def simulate(trips, at=AT, **options):
    sim = SimulationEngine(
        NetworkSnapshot(at, STATIONS),
        trips,
        rider_ids={t.trip_id: "r" for t in trips},
        policy=campaign(at, **options),
    )
    assert sim.input_signature()["seoul_campaign"]["policy"] == "C0-seoul-v1"
    return [p for _ in range(10) for p in sim.step().payments]


@pytest.mark.parametrize(
    "a,b,total", [("1", "2", 200), ("1", "3", 100), ("3", "2", 100), ("3", "1", 0)]
)
def test_short_trip_is_not_rerental(a, b, total):
    payments = simulate([Trip("a", AT, AT + 3 * M, a, b)])
    assert sum(p.approved for p in payments) == total


@pytest.mark.parametrize("seconds,expected", [(299, 0), (300, 0), (301, 200)])
def test_actual_rerental_across_step(seconds, expected):
    end = AT + 8 * M
    start = end + timedelta(seconds=seconds)
    trips = [Trip("a", AT, end, "1", "2"), Trip("b", start, start + M, "2", "3")]
    payments = simulate(trips)
    assert sum(p.approved for p in payments) == expected
    if not expected:
        assert {p.reason for p in payments} == {"rerental_5min"}


def test_rental_and_return_at_different_windows_and_fee():
    at = AT.replace(hour=8, minute=50)
    payments = simulate([Trip("a", at, at + 10 * M, "1", "2")], at)
    assert [p.approved for p in payments] == [100]
    denied = simulate([Trip("a", AT, AT + 61 * M, "1", "2")], pass_minutes=60)
    assert all(p.approved == 0 for p in denied) and {p.reason for p in denied} == {
        "extra_fee"
    }


@pytest.mark.parametrize(
    "monthly,daily,prior,reason",
    [(300, 300, 0, "daily"), (4900, 0, 0, "monthly"), (100, 0, 29800, "annual")],
)
def test_combined_caps(monthly, daily, prior, reason):
    ledger = SeoulLedger(
        AT,
        ["t"],
        campaign=campaign(),
        rider_ids={"t": "r"},
        opening=MileageState(AT, {"r": monthly}, {"r": daily}),
        prior_months={"r": prior},
    )
    ledger.settle(
        EventResult(AT, EventKind.RENTAL, "t", "1", 3, 2, Outcome.APPLIED), 100
    )
    ledger.settle(
        EventResult(AT + M, EventKind.RETURN, "t", "2", 3, 4, Outcome.APPLIED), 100
    )
    first, last = ledger.release_before(AT + 7 * M)
    assert (first.approved, last.approved, last.reason) == (100, 0, reason)
    assert not ledger.release_before(AT + 8 * M)


def test_supplied_station_file_and_no_silent_fallback(tmp_path):
    path = tmp_path / "targets.csv"
    content = "valid_from,valid_until,station_no,kind\n2025-08-01,2025-10-31,001,excess\n2025-08-01,2025-10-31,2,shortage\n"
    path.write_text(content, encoding="utf-8-sig")
    policy = sources.load_campaign(tmp_path, AT.date(), set(), path=path)
    assert (
        policy.source == "supplied-list"
        and policy.excess == {"1"}
        and policy.shortage == {"2"}
    )
    with pytest.raises(ValueError):
        sources.load_campaign(tmp_path, AT.date(), set())
    with pytest.raises(ValueError):
        sources.read_targets(path, date(2025, 11, 3))
    path.write_text(content + "2025-08-01,2025-10-31,1,shortage\n")
    with pytest.raises(ValueError, match="중복"):
        sources.read_targets(path, AT.date())


def test_prior_year_filter_and_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sources, "_holidays", lambda drive, year: ({date(2024, 8, 15)}, True)
    )
    monkeypatch.setattr(sources, "input_path", lambda drive, key: tmp_path)
    monkeypatch.setattr(
        sources,
        "_basis",
        lambda drive, day: (
            "2024-06",
            pd.DataFrame({"capacity": [10, 10, 10]}, index=["1", "2", "3"]),
        ),
    )
    for month in (8, 9, 10):
        days = pd.date_range(f"2024-{month:02d}-01", periods=20)
        rows = [
            (
                str(k),
                date_ + pd.Timedelta(hours=h),
                v
                if date_.weekday() < 5 and date_.date() != date(2024, 8, 15) and h != 11
                else 10,
            )
            for date_ in days
            for h in (7, 8, 11, 17, 18)
            for k, v in [(1, 20), (2, 3), (3, 4)]
        ]
        pd.DataFrame(
            rows, columns=["station_no", "observed_at_kst", "stock_count"]
        ).to_parquet(tmp_path / f"2024-{month:02d}.parquet")
    policy = sources.load_campaign(tmp_path, AT.date(), set(), estimate=True)
    assert policy.excess == {"1"} and policy.shortage == {"2"}


def test_c0_deferred_approval_at_midnight_is_counted_once():
    from ai_backend.rebalancing.engine.settlement import check_seoul_settlement

    start = AT.replace(hour=0)
    trip = Trip("late", AT.replace(hour=18), AT.replace(hour=23, minute=58), "1", "2")
    engine = SimulationEngine(
        NetworkSnapshot(start, STATIONS), [trip], policy=campaign()
    )
    assert not [payment for _ in range(144) for payment in engine.step().payments]
    closing = engine.settle_day()
    [payment] = closing.payments
    assert payment.approved == 100 and payment.at == trip.end + 5 * M
    assert not closing.final.ledger.pending
    check_seoul_settlement(closing, campaign=True)
    with pytest.raises(ValueError, match="미등록"):
        check_seoul_settlement(closing)
    with pytest.raises(ValueError, match="중복"):
        check_seoul_settlement(
            replace(closing, payments=(payment, payment)), campaign=True
        )


def test_c0_only_accepts_one_seoul_evaluation_day(tmp_path, monkeypatch):
    from ai_backend.rebalancing import independent_run
    from ai_backend.rebalancing.experiment_settings import Experiment
    from ai_backend.rebalancing.regions import get_region

    day = AT.date()
    monkeypatch.setattr(independent_run, "_holidays", lambda *_: (set(), True))

    def prepare(region="seoul", days=(day,), training=False):
        return independent_run.IndependentDays(
            tmp_path,
            get_region(region),
            days,
            "main",
            None,
            Experiment(),
            training=training,
            campaign=campaign(),
        )

    with pytest.raises(ValueError, match="서울 지정일"):
        prepare(region="daejeon")
    with pytest.raises(ValueError, match="서울 지정일"):
        prepare(training=True)
    with pytest.raises(ValueError, match="서울 지정일"):
        prepare(days=(day, day + timedelta(days=1)))
    prepared = prepare()
    assert not prepared.plans
    with pytest.raises(ValueError, match="독립일"):
        prepared.build(day, 42, "C")
    with pytest.raises(ValueError, match="독립일"):
        prepared.build(day, 42, "C0", carry=())
    with pytest.raises(ValueError, match="독립일"):
        prepared.build(day, 42, "C0", continuation=object())


def test_c0_validation_day_with_seoul_riders_and_rules(tmp_path, monkeypatch):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing import regions
    from ai_backend.rebalancing.engine.cutoff import Opening, PriorTrade
    from ai_backend.rebalancing.evaluation import seoul_campaign as runner
    from ai_backend.rebalancing.fieldops.supply import FleetPlan

    monkeypatch.chdir(tmp_path)
    fixture_inputs(monkeypatch, tmp_path, "seoul")
    area = regions.get_region("seoul")
    inputs = area.inputs()

    def load_day(root, day, cache):
        data = inputs.load_day(root, day, cache)
        cutoff = data.initial.at - 2 * M
        opening = Opening(
            trades=(PriorTrade("1", EventKind.RENTAL, cutoff - M, cutoff - M),),
            assumed_receipt=True,
            replay_cutoff=cutoff,
        )
        return replace(
            data, trips=(Trip("ride", AT, AT + 8 * M, "1", "2"),), opening=opening
        )

    monkeypatch.setitem(
        regions._REGIONS,
        "seoul",
        replace(area, inputs=lambda: replace(inputs, load_day=load_day)),
    )
    monkeypatch.setattr(runner, "_holidays", lambda *_: (set(), True))
    monkeypatch.setattr(
        FleetPlan,
        "from_manifest",
        lambda data, path, **kw: FleetPlan.synthetic(data, **kw),
    )
    targets = tmp_path / "stations.csv"
    targets.write_text(
        "valid_from,valid_until,station_no,kind\n"
        "2025-08-01,2025-10-31,1,excess\n2025-08-01,2025-10-31,2,shortage\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="검증"):
        runner.evaluate(tmp_path, date(2025, 11, 3), targets=targets)
    report = runner.evaluate(tmp_path, AT.date(), targets=targets)
    result = report["result"]
    assert result["steps"] == 144 and result["balance_error"] == 0
    assert result["lead_minutes"] == 2
    assert report["signature"]["seoul_campaign"]["source"] == "supplied-list"
    assert result["mileage"]["assumptions"]["seoul"]["history"] == "U1"
    assert result["mileage"]["episode_approved_points"] == 200
    assert result["mileage"]["budget"] is None
    json.dumps(report, allow_nan=False)


def test_truck_keeps_campaign_offers_and_ledger():
    from ai_backend.rebalancing.contracts import StationAction, TruckIntervention

    sim = SimulationEngine(
        NetworkSnapshot(AT, STATIONS),
        [Trip("a", AT, AT + 6 * M, "1", "2")],
        rider_ids={"a": "user"},
        policy=campaign(),
    )
    action = {"1": StationAction(Mileage.RETURN_200, TruckIntervention.HALF)}
    with pytest.raises(ValueError, match="외부 행동"):
        sim.step(action)
    result = sim.step_campaign_truck(action)
    assert result.plan.decision.actions["1"] == StationAction(
        Mileage.RENTAL_100, TruckIntervention.HALF
    )
    assert result.plan.decision.actions["2"].mileage is Mileage.RETURN_100
    assert (
        sum(
            p.approved
            for p in (*result.payments, *sim.step_campaign_truck({}).payments)
        )
        == 200
    )
