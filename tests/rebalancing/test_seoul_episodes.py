"""서울 독립일 학습·연속 검증의 경계 검산."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.engine.settlement import check_seoul_settlement
from ai_backend.rebalancing.evaluation.seoul_horizon import check_inputs

START = datetime(2025, 1, 12, tzinfo=KST)
END = START + timedelta(days=1)


def snapshot():
    return NetworkSnapshot(START, (StationState("a", None, 10, 4, True),))


@pytest.mark.parametrize("enabled", [True, False, None])
def test_episode_ledger_separates_daily_and_monthly_balances(enabled):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui.independent_workspace import _episodes_report

    # 첫날 일일 100P를 다 써도 월 잔액은 3,000P다. 월 소진 시각은 비어 있어야 한다.
    at = "2025-01-01T08:10:00+09:00"
    budget = {
        "opening_remaining": 3100,
        "potential_points": 200,
        "below_100_at": None,
        "zero_at": None,
    }
    row = {
        "day": "2025-01-01",
        "policy": "C",
        "mode": "V2",
        "budget": budget,
        "approved_points": 100,
        "boundary_change": None,
        "boundary": {"day": {"error": 0}},
        "pending_trips": 0,
    }
    batch = {"length": 3, "model_id": "test", "seed": 42, "summary": [], "rows": [row]}
    if enabled is not None:
        batch["daily_budget"] = enabled
    if enabled:
        batch["rows"].extend(
            [
                dict(row, policy="C0", budget=dict(budget, opening_remaining=None)),
                dict(row, mode="V0", budget=budget.copy()),
            ]
        )
        budget["daily"] = {
            "limit": 100,
            "closing_remaining": 0,
            "below_100_at": at,
            "denied": 2,
        }

    async def check():
        async with user_simulation(lambda: _episodes_report(batch)) as user:
            await user.open("/")
            [table] = [t for t in user.find(kind=ui.table).elements if t.rows]
            labels = {col["name"]: col["label"] for col in table.columns}
            assert labels["low"] == "월 잔액 100P 미만 시각"
            assert labels["stop"] == "월 잔액 0P 시각"
            first = table.rows[0]
            assert first["low"] == first["stop"] == "—"
            if enabled:
                assert labels["day_below_100_at"] == "일일 잔액 100P 미만 시각"
                assert first["day_limit"] == 100 and first["day_remaining"] == 0
                assert first["day_below_100_at"] == at and first["day_denied"] == 2
                assert table.rows[1]["day_remaining"] == "해당 없음"
                assert table.rows[2]["day_remaining"] == "미기록"
            else:
                assert not any(k.startswith("day_") for k in labels)

    asyncio.run(check())


def test_request_boundaries():
    trip = Trip(
        "ride", END - timedelta(minutes=40), END + timedelta(minutes=100), "a", "a"
    )
    data = SimpleNamespace(initial=snapshot(), trips=(trip,), carry_in=(), external=())
    check_inputs(START.date(), data)
    data.trips = (replace(trip, start=END),)
    with pytest.raises(ValueError, match="원 요청"):
        check_inputs(START.date(), data)
    data.trips = (trip, trip)
    with pytest.raises(ValueError, match="중복"):
        check_inputs(START.date(), data)


def test_half_open_settlement_and_double_count():
    trips = [
        Trip(str(m), END - timedelta(minutes=40), END + timedelta(minutes=m), "a", "a")
        for m in (100, 120)
    ]
    engine = SimulationEngine(snapshot(), trips)
    for _ in range(144):
        engine.step({})
    result = engine.settle_day()
    check_seoul_settlement(result)
    assert engine.settle_day() is result
    assert [t.trip_id for t in result.final.riding] == ["120"]
    assert len(result.events) == 1
    p = SimpleNamespace(trip_id="100", kind=result.events[0].kind)
    with pytest.raises(ValueError, match="중복 반납"):
        check_seoul_settlement(replace(result, events=result.events * 2))
    with pytest.raises(ValueError, match="중복 지급"):
        check_seoul_settlement(replace(result, payments=(p, p)))


def test_midnight_mass_accounting():
    from ai_backend.rebalancing.engine.balance import BikeBalance
    from ai_backend.rebalancing.evaluation.seoul_boundary import movement

    start = BikeBalance(10, 1, 2, 3, 1, 0, 0)
    end = BikeBalance(11, 1, 2, 3, 1, 2, 1)
    assert movement(start, end)["net_flow"] == 1
    new = replace(start, stations=14)
    assert movement(end, new, reset=True)["reset_delta"] == 3
    assert movement(end, new, rollover=True, registered=4, retired=1)["error"] == 0
    with pytest.raises(ValueError, match="수량"):
        movement(end, new, rollover=True)


def test_seoul_midnight_transfers_the_simulated_stock(monkeypatch, tmp_path):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.evaluation.day import run_day
    from ai_backend.rebalancing.evaluation.seoul_continuity import SeoulContinuation
    from ai_backend.rebalancing.independent_run import IndependentDays
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    area = get_region("seoul")
    days = (START.date(), END.date())
    inputs = area.inputs()
    with DayCache(days) as store:
        prepared = IndependentDays(
            tmp_path, area, days, "development", store, req.experiment
        )
        for day in days:
            raw = inputs.load_day(tmp_path, day, tmp_path)
            if day == days[0]:
                raw = replace(
                    raw,
                    trips=(
                        Trip(
                            "night",
                            END - timedelta(seconds=20),
                            END + timedelta(minutes=7),
                            "0",
                            "1",
                        ),
                    ),
                )
            prepared.add(day, raw, inputs.load_average(tmp_path, day))
        prev, _, _ = prepared.build(days[0], 42, "B")
        run_day(prev, mock=False, terminal=False)
        assert prev.balance.riding == 1
        link = SeoulContinuation(prev)
        nxt, _, _ = prepared.build(days[1], 42, "B", continuation=link)
        assert nxt.snapshot.by_station["0"].inventory == 4
        assert nxt._window.snapshot.by_station["0"].inventory == 5
        assert nxt._window.tail["0"].rentals == 1
        assert nxt.balance.riding == 1 and nxt.balance.total == 55
        assert link.audit["error"] == 0
        report = run_day(nxt, mock=False)
        assert report["seoul_boundary"]["day"]["error"] == 0
        assert nxt.balance.riding == 0 and nxt.balance.total == 55
        assert nxt.snapshot.by_station["1"].inventory == 7
        with pytest.raises(ValueError, match="미정산"):
            SeoulContinuation(nxt)


@pytest.mark.parametrize("length", [3, 7])
def test_seoul_validation_blocks(tmp_path, monkeypatch, length):
    import os

    if length == 7 and os.getenv("MODUTA_EPISODE_TEST") != "1":
        pytest.skip("MODUTA_EPISODE_TEST=1로 T 포함 168회 실행")
    from test_independent_training import (
        Event,
        fixture_inputs,
        read_latest,
        train_region,
    )

    from ai_backend.rebalancing.evaluation import seoul_episodes as episodes
    from ai_backend.rebalancing.evaluation.independent_comparison import (
        compare_independent,
    )
    from ai_backend.rebalancing.regions import get_region

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    train_region(tmp_path, req, lambda **kw: None, Event())
    saved = read_latest(get_region("seoul").run_path(req.run_id), region="seoul")
    truck = None
    if length == 7:
        from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

        request = replace(
            req,
            policy="T",
            steps=146,
            run_id="episode-truck",
            experiment=TRUCK_EXPERIMENT,
        )
        train_region(tmp_path, request, lambda **kw: None, Event())
        checkpoint = read_latest(
            get_region("seoul").run_path(request.run_id), region="seoul"
        )
        truck = {
            "run_id": request.run_id,
            "steps": request.steps,
            "checksum": checkpoint.checksum,
        }
    key = compare_independent(
        tmp_path,
        "seoul",
        req.run_id,
        req.steps,
        saved.checksum,
        purpose="development",
        episode_days=length,
        daily_budget=length == 3,
        truck=truck,
    )
    batch = episodes.read(key)
    assert all(("daily" in row["budget"]) == (length == 3) for row in batch["rows"])
    assert "episode-" + key in episodes.list_reports()
    assert len(batch["rows"]) == (36 if length == 3 else 168)
    assert len(batch["summary"]) == (6 if length == 3 else 12)
    assert all(item["days"] == length * 2 for item in batch["summary"])
    assert all(item["morning"]["rental_rate"] is None for item in batch["summary"])
    for row in batch["rows"]:
        if row["mode"] == "V2" and row["index"] > 1:
            assert row["boundary_change"]["error"] == 0
            assert row["boundary_change"]["reset_delta"] == 0

    for row in batch["rows"]:
        assert row["terminal"] == (row["mode"] == "V0" or row["index"] == length)
        assert (row["boundary_change"] is None) == (row["index"] == 1)
        assert row["boundary"]["day"]["error"] == 0
        assert row["rental_attempts"] == 1
    path = episodes.folder() / key / "summary.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="파일 변경"):
        episodes.read(key)


@pytest.mark.parametrize(
    ("monthly", "daily", "available", "funded"),
    [(1000, 100, 2, 1), (100, None, 2, 1), (1000, 0, 0, 0), (None, None, 3, 3)],
)
def test_seoul_budget_available_is_not_approval(monthly, daily, available, funded):
    from ai_backend.rebalancing.contracts import Mileage, StationAction
    from ai_backend.rebalancing.engine.rewards import RewardTerms
    from ai_backend.rebalancing.evaluation.seoul_episodes import Activation

    meter = Activation(monthly, daily_remaining=daily)
    for offer, paid in (
        (Mileage.RETURN_200, 0),
        (Mileage.RETURN_100, 100 if daily != 0 else 0),
        (Mileage.RENTAL_100, 0),
    ):
        if monthly is not None:
            monthly -= paid
        meter.record(
            SimpleNamespace(
                plan=SimpleNamespace(
                    decision=SimpleNamespace(actions={"a": StationAction(offer)})
                ),
                reward=SimpleNamespace(seoul=RewardTerms()),
                opportunities=(),
                approved_points=paid,
                closing_budget=SimpleNamespace(remaining=monthly)
                if monthly is not None
                else None,
            )
        )
    assert meter.counts == {
        "available_steps": available,
        "funded_steps": funded,
        "proposal_steps": 3,
        "candidate_steps": 0,
    }


def test_calendar_and_defaults_do_not_extend_training_or_final_test():
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.evaluation.independent_comparison import validation_days
    from ai_backend.rebalancing.evaluation.seoul_episodes import blocks

    calendar = load_registered_split("seoul")
    days = tuple(d for week in blocks(7) for d in week)
    assert days == validation_days("seoul")
    calendar.require_days(days, DateRole.VALIDATION)
    assert not set(days).intersection(calendar.dates(DateRole.TRAIN))
    assert blocks(3) == tuple(week[:3] for week in blocks(7))
    with pytest.raises(ValueError, match="3일"):
        blocks(14)
