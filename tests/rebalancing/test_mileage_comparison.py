"""서울 규칙 비교의 경계·공통 표본·독립 원장과 중단 복구를 합성 입력으로 검사한다."""

import math
from dataclasses import replace
from datetime import datetime, time, timedelta
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    Mileage,
    NetworkSnapshot,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.engine.mileage import MileageLimits, PlannedLimits
from ai_backend.rebalancing.engine.network import ReturnLimit
from ai_backend.rebalancing.engine.seoul_mileage import SeoulMileage
from ai_backend.rebalancing.evaluation import mileage_comparison as comparison
from ai_backend.rebalancing.mileage_rules import (
    RULES,
    SeoulRule,
    marginal_gains,
    ratio_offer,
)
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.predictors import FixedDemandPredictor
from ai_backend.rebalancing.resource_scenario import ResourceScenario


@pytest.mark.parametrize(
    ("stock", "expected"),
    [
        (-1, Mileage.RETURN_200),
        (0, Mileage.RETURN_200),
        (0.1, Mileage.RETURN_100),
        (3, Mileage.RETURN_100),
        (3.1, Mileage.NONE),
        (10, Mileage.NONE),
        (19.9, Mileage.NONE),
        (20, Mileage.RENTAL_100),
        (39.9, Mileage.RENTAL_100),
        (40, Mileage.RENTAL_200),
    ],
)
def test_ratio_thresholds(stock, expected):
    assert ratio_offer(stock, 10) == expected


def test_one_bike_loss_difference_and_payout():
    # 독립 대여·반납의 결합 확률을 직접 합산해 CDF 경계와 부호를 검산한다.
    def expected(stock):
        return sum(
            (max(0, -x) + 0.5 * max(0, x - 3))
            * math.exp(-3)
            * 2**r
            / math.factorial(r)
            / math.factorial(b)
            for r in range(28)
            for b in range(28)
            for x in [stock + b - r]
        )

    for s in range(7):
        assert marginal_gains(s, 2, Demand(2, 1)) == pytest.approx(
            (expected(s) - expected(s - 1), expected(s) - expected(s + 1))
        )
    choose = SeoulRule("C3").marginal_offer
    assert choose(5, 10, Demand(0, 0)) == Mileage.NONE
    assert choose(0, 10, Demand(0.1, 0)) == Mileage.RETURN_100
    assert choose(0, 10, Demand(4, 0)) == Mileage.RETURN_200
    assert choose(20, 10, Demand(0, 0)) == Mileage.RENTAL_200
    assert choose(0, 10, Demand(0, 600)) == Mileage.NONE
    assert choose(19, 10, Demand(0, 0.1)) == Mileage.RENTAL_100


def _engine(day, seed, name, stock=13, *, limits=None):
    at = datetime.combine(day, time(), KST)
    network = NetworkSnapshot(
        at,
        (
            StationState("a", "1", 10, stock, True),
            StationState("b", "1", 10, 1, True),
            StationState("c", "1", 10, None, True),
        ),
        (CenterState("1"),),
    )
    demand = Demand(1, 0)
    return SimulationEngine(
        network,
        [
            Trip(
                "one",
                at + timedelta(hours=8),
                at + timedelta(hours=8, minutes=16),
                "a",
                "b",
            ),
            Trip(
                "two",
                at + timedelta(hours=23, minutes=50),
                at + timedelta(days=1, minutes=9),
                "a",
                "b",
            ),
        ],
        policy=SeoulRule(name),
        response=ResourceScenario("seoul").response(seed),
        predictor=FixedDemandPredictor(StationForecast(demand, demand, demand)),
        return_limit=ReturnLimit.UNLIMITED,
        seoul_compromise=True,
        shorten_ranges=False,
        seoul_mileage=SeoulMileage(pool_size=100, history="U2"),
        mileage_limits=limits or MileageLimits(city_monthly=10000),
    )


def test_eligibility_and_original_policy():
    obs = _engine(datetime(2025, 1, 2).date(), 42, "C1").observe()
    assert SeoulRule("C1").decide(obs) == ForecastMileage().decide(obs)
    for rule in RULES:
        policy = SeoulRule(rule)
        assert set(policy.decide(obs)) == {"a", "b"}
        assert not policy.decide(replace(obs, projections={}))
        with pytest.raises(ValueError, match="서울"):
            policy.decide(replace(obs, region="daejeon"))
    assert not SeoulRule("C3").decide(replace(obs, forecasts={}))


def test_training_only_and_aligned_days(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(comparison, "folder", lambda: tmp_path)
    monkeypatch.setattr(comparison, "_check_inputs", lambda *a, **kw: None)
    split = load_registered_split("seoul")
    days = comparison.selected(split)
    assert len(days) == 14 and set(days) <= set(split.dates(DateRole.TRAIN))
    assert {d.weekday() < 5 for d in days} == {True, False}
    prepared = SimpleNamespace(engine=_engine)

    def run(day):
        return comparison._compare_day(
            prepared, day, {"split": split.identity()}, lambda msg: None, True
        )

    rows = [row for day in days for row in run(day)]
    summary = comparison.summarize(rows, days)
    assert all(m["rental_attempts"] == 28 for m in summary.values())
    assert all(
        m["approved_points"] == m["rental_points"] + m["return_points"]
        for m in summary.values()
    )
    assert summary["C1"]["return_points"] > 0
    last = rows[-3]
    assert last["next_month_points"] > 0
    assert (
        last["remaining_after_settlement"]
        == last["opening_remaining"]
        - last["approved_points"]
        + last["next_month_points"]
    )
    assert rows[0]["next_month_points"] == 0
    assert summary["C1"]["unsettled_days"] == 0
    with pytest.raises(ValueError, match="14일"):
        comparison.summarize(rows[:-1], days)
    corrupt = [dict(r) for r in rows]
    corrupt[1]["opening_remaining"] += 100
    with pytest.raises(ValueError, match="공통"):
        comparison.summarize(corrupt, days)
    key = "a" * 32
    report = {
        "version": comparison.VERSION,
        "id": key,
        "summary": summary,
        "days": list(map(str, days)),
        "rows": rows,
    }
    path = comparison.folder() / f"{key}.json"
    comparison._save(path, report)
    saved = comparison.read_comparison(key)
    assert len(comparison.daily_csv(saved).decode("utf-8-sig").splitlines()) == 43
    assert b'"one"' not in path.read_bytes() and b'"two"' not in path.read_bytes()
    monkeypatch.setattr(
        comparison, "_measure", lambda *args: pytest.fail("완료일 재실행")
    )
    assert run(days[0])[0]["approved_points"] == rows[0]["approved_points"]
    path.write_bytes(path.read_bytes().replace(b'"C1"', b'"CX"'))
    with pytest.raises(ValueError, match="체크섬"):
        comparison.read_comparison(key)


def test_daily_rule_budget_separates_complete_days(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "folder", lambda: tmp_path)
    monkeypatch.setattr(comparison, "_check_inputs", lambda *args, **kw: None)
    day = datetime(2025, 1, 1).date()
    for enabled in (False, True):
        limits = PlannedLimits(
            region="seoul",
            month="2025-01",
            city_monthly=3100,
            schedule=(("2025-01", 3100, "a" * 64),),
            city_daily=enabled,
        )
        prepared = SimpleNamespace(
            engine=lambda day, seed, name, limits=limits: _engine(
                day, seed, name, limits=limits
            )
        )
        rows = comparison._compare_day(
            prepared, day, {"daily_budget": enabled}, lambda _: None, True
        )
        assert all(("day_limit" in row) is enabled for row in rows)
        if enabled:
            for row in rows:
                assert row["day_paid"] + row["day_remaining"] == row["day_limit"] == 100
    assert len(list((tmp_path / "days").glob("*.json"))) == 2


def test_different_inputs_do_not_create_completed_day(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(comparison, "_check_inputs", lambda *a, **kw: None)

    def build(day, seed, name):
        return _engine(day, seed, name, stock=5 if name == "C2" else 4)

    with pytest.raises(ValueError, match="초기 자료"):
        comparison._compare_day(
            SimpleNamespace(engine=build), datetime(2025, 1, 2).date(), {}, print, True
        )
    assert not comparison.folder().exists()


def test_seoul_ui_without_checkpoint(tmp_path, monkeypatch):
    import asyncio
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui import mileage_comparison as workspace

    slot = Lock()

    def run(drive, *, reuse, progress, daily_budget=False):
        assert daily_budget is True
        assert drive == tmp_path and reuse and slot.locked()
        progress("진행 중")
        return {
            "id": "a" * 32,
            "routing": "R02",
            "daily_budget": daily_budget,
            "cadence": "R1",
            "seed": 42,
            "days": ["2025-01-02"],
            "summary": {
                name: dict.fromkeys(
                    (
                        *comparison.TOTALS,
                        "unsettled_days",
                        "rental_attempts",
                        "rental_failures",
                        "rental_rate",
                        "abandonment_rate",
                        "return_rate",
                        "common_rental_share",
                        "approved_points",
                        "potential_points",
                        "exhausted_days",
                        "distance_m",
                        "work_seconds",
                    ),
                    0,
                )
                for name in RULES
            },
        }

    monkeypatch.setattr(workspace, "compare_rules", run)
    monkeypatch.setattr(workspace, "_history", lambda: {"a" * 32: "비교 기록"})
    monkeypatch.setattr(workspace, "folder", lambda: tmp_path)

    def page():
        workspace.rule_workspace(lambda: tmp_path, slot)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.checkbox, content="지자체 일일 한도 적용").click()
            user.find(kind=ui.button, content="학습일 14일 비교").click()
            await user.should_see("일별 결과 CSV", retries=40)
            await user.should_see("일일 한도 ON")
            assert not slot.locked()

    asyncio.run(check())


def test_new_rule_run_discards_previous_progress(tmp_path, monkeypatch):
    import asyncio
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui import mileage_comparison as workspace

    ticks, queues = [], []
    ready, release = asyncio.Event(), asyncio.Event()
    original = workspace.run.io_bound

    async def run(fn, *args, **kwargs):
        if fn is not workspace._execute:
            return await original(fn, *args, **kwargs)
        queue = args[4]
        queues.append(queue)
        if len(queues) == 1:
            queue.put("이전 실행 14/14")
            raise InterruptedError("첫 실행 중단")
        ticks[-1]()
        ready.set()
        await release.wait()
        raise InterruptedError("두 번째 실행 중단")

    def page():
        with monkeypatch.context() as patch:
            patch.setattr(
                ui, "timer", lambda interval, callback: ticks.append(callback)
            )
            workspace.rule_workspace(lambda: tmp_path, Lock())

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            monkeypatch.setattr(workspace.run, "io_bound", run)
            button = user.find(kind=ui.button, content="학습일 14일 비교")
            button.click()
            await user.should_see("첫 실행 중단")
            button.click()
            try:
                await asyncio.wait_for(ready.wait(), 3)
                await user.should_see("준비 중")
                await user.should_not_see("이전 실행 14/14")
                queues[-1].put("새 실행 1/14")
                ticks[-1]()
                await user.should_see("새 실행 1/14")
            finally:
                release.set()
            await user.should_see("두 번째 실행 중단")

    asyncio.run(check())


def test_cancel_before_next_step_releases_slot(monkeypatch):
    from queue import SimpleQueue
    from threading import Event, Lock

    from ai_backend.ui import mileage_comparison as workspace

    slot, stop = Lock(), Event()

    def compare(drive, *, reuse, progress):
        stop.set()
        progress("C2 · 1/144")

    monkeypatch.setattr(workspace, "compare_rules", compare)
    with pytest.raises(InterruptedError, match="중단"):
        workspace._execute(slot, None, True, stop, SimpleQueue())
    assert not slot.locked()
