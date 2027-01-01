"""서울 C0와 같은 운영 시간대에서 기존 정책을 비교한다."""

import os
from dataclasses import replace
from datetime import timedelta
from threading import Event

import pytest

from ai_backend.rebalancing.engine import Trip


@pytest.mark.parametrize("length", [3, None, 7])
def test_compare(tmp_path, monkeypatch, length):
    if length != 3 and not os.getenv("MODUTA_C0_EXTENDED"):
        pytest.skip("MODUTA_C0_EXTENDED=1로 두 주 전 구간 비교")
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing import regions
    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation import seoul_episodes
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    area = regions.get_region("seoul")
    original = area.inputs()

    def city(root, d, cache):
        raw = original.load_day(root, d, cache)
        at = raw.initial.at
        extra = (
            Trip(
                f"{d}-am",
                at + timedelta(hours=7),
                at + timedelta(hours=7, minutes=20),
                "1",
                "2",
            ),
            Trip(
                f"{d}-outside",
                at + timedelta(hours=9),
                at + timedelta(hours=9, minutes=12),
                "2",
                "1",
            ),
            Trip(
                f"{d}-pm",
                at + timedelta(hours=18, minutes=50),
                at + timedelta(hours=19, minutes=10),
                "1",
                "1",
            ),
        )
        return replace(raw, trips=raw.trips + extra)

    monkeypatch.setitem(
        regions._REGIONS,
        "seoul",
        replace(area, inputs=lambda: replace(original, load_day=city)),
    )
    csv = tmp_path / "targets.csv"
    csv.write_text(
        "valid_from,valid_until,station_no,kind\n2025-08-01,2025-10-31,1,excess\n2025-08-01,2025-10-31,2,shortage\n"
    )

    def train(request):
        train_region(tmp_path, request, lambda **row: None, Event())
        return read_latest(area.run_path(request.run_id), region="seoul")

    saved = train(req)
    truck = None
    if length == 7 or (length is None and os.getenv("MODUTA_C0_MATRIX")):
        ck = train(
            replace(
                req, run_id="truck", policy="T", experiment=TRUCK_EXPERIMENT, steps=146
            )
        )
        truck = {"run_id": ck.run_id, "steps": ck.steps, "checksum": ck.checksum}
    key = compare.compare_independent(
        tmp_path,
        "seoul",
        req.run_id,
        req.steps,
        saved.checksum,
        purpose="development",
        campaign_source=csv,
        episode_days=length,
        daily_budget=length == 3,
        truck=truck,
    )
    report = seoul_episodes.read(key) if length else compare.read_batch("seoul", key)
    if length == 3:
        for item in report["rows"]:
            assert ("daily" in item["budget"]) == (
                item["policy"].split(":")[-1] != "C0"
            )
    if not length:
        assert all(r["policy"] != "C0" for r in report["rows"])
    campaign = report["campaign"]
    assert len(campaign["summary"]) == (7 if truck else 4) * (2 if length else 1)
    active_days = 2 if length == 3 else 5
    for row in campaign["summary"]:
        assert row["full"]["slots"] == 144 * 2 * (length or 7)
        assert row["active"]["slots"] == 24 * active_days
        assert row["active"]["rental_attempts"] == 2 * active_days
        assert row["active"]["return_attempts"] == active_days
        assert row["full"]["rental_attempts"] == 4 * 2 * (length or 7)
        if row["policy"] == "C0":
            assert row["full"]["approved_points"] == row["active"]["approved_points"]
    for row in campaign["rows"]:
        if row["day"].startswith("2025-01"):
            assert not any(row["active"].values())
            if row["policy"] == "C0":
                assert row["full"]["approved_points"] == 0


@pytest.mark.parametrize("minute, amount", [(3, 0), (4, 100)])
def test_midnight_review(minute, amount):
    from test_seoul_campaign import AT, STATIONS, M, campaign

    from ai_backend.rebalancing.contracts import NetworkSnapshot
    from ai_backend.rebalancing.engine import SimulationEngine

    midnight = AT.replace(hour=0) + timedelta(days=1)
    day = SimulationEngine(
        NetworkSnapshot(AT.replace(hour=0), STATIONS),
        [Trip("late", AT.replace(hour=18), midnight - 2 * M, "1", "2")],
        policy=campaign(),
        rider_ids={"late": "r"},
    )
    for _ in range(144):
        assert not day.step().payments
    assert len(day.mileage_state.waiting) == 1
    tomorrow = SimulationEngine(
        day.snapshot,
        [Trip("next", midnight + minute * M, midnight + 12 * M, "2", "1")],
        policy=campaign(at=midnight),
        mileage_opening=day.mileage_state,
        walk_opening=day.walk_opening,
        rider_ids={"next": "r"},
    )
    assert sum(p.approved for p in tomorrow.step().payments) == amount
    assert not tomorrow.mileage_state.waiting


def test_estimated_calendar_and_delayed_payments(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_seoul_campaign import AT

    from ai_backend.rebalancing.adapters import seoul_campaign
    from ai_backend.rebalancing.evaluation.campaign_comparison import CampaignComparison

    calls = []

    def estimate(drive, period):
        calls.append(period)
        return frozenset({"1"}), frozenset({"2"})

    monkeypatch.setattr(seoul_campaign, "estimate_targets", estimate)
    dates = tuple(AT.date() + timedelta(days=i) for i in range(7))
    compare = CampaignComparison(tmp_path, dates, {dates[4]}, "estimate")
    assert len(calls) == 1
    assert [v.source == "inactive" for v in compare.campaigns.values()] == [
        False
    ] * 4 + [True] * 3
    meter = compare.meter(dates[1])
    meter.payments(
        [
            SimpleNamespace(transaction_at=AT, approved=100),
            SimpleNamespace(transaction_at=AT.replace(hour=9), approved=200),
        ]
    )
    assert meter.by_day[dates[0], "active"] == 100
    assert meter.by_day[dates[0], "full"] == 300
    assert meter.by_day[dates[1], "active"] == 0


def test_comparison_tables():
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.rebalancing.evaluation.campaign_comparison import (
        KEYS,
        SERVICE,
        summarize,
    )
    from ai_backend.ui.independent_workspace import _campaign_report

    active = dict.fromkeys((*KEYS, *SERVICE), 0)
    # 첫 시도는 확인됐지만 자정 재탐색으로 결말을 모르는 요청은 포기율에서 제외한다.
    active.update(slots=24, rental_attempts=2, rental_failures=1, requests=1)
    full = dict(
        active,
        slots=144,
        rental_attempts=5,
        rental_failures=2,
        requests=4,
        abandonments=1,
    )
    report = {
        "days": [
            {
                "day": "2025-09-04",
                "source": "estimated-prior-year-peak-v1",
                "excess": 1,
                "shortage": 1,
            }
        ],
        "summary": summarize(
            [{"policy": "C0", "condition": "V2", "full": full, "active": active}]
        ),
    }

    async def check():
        async with user_simulation(lambda: _campaign_report(report)) as user:
            await user.open("/")
            await user.should_see("서울시 정책 활성 시간대")
            await user.should_see("전체 기간")
            tables = [
                table
                for table in user.find(kind=ui.table).elements
                if "rent_fail" in table.rows[0]
            ]
            assert len(tables) == 2
            for table in tables:
                labels = {c["field"]: c["label"] for c in table.columns}
                assert labels["requests"] == "결말 확인 요청"
                assert labels["quit"] == "최종 포기율"
            rows = [table.rows[0] for table in tables]
            assert {
                (r["rentals"], r["rent_fail"], r["requests"], r["quit"]) for r in rows
            } == {(5, "40.00%", 4, "25.00%"), (2, "50.00%", 1, "0.00%")}
            assert all(r["return_fail"] == "미산출" for r in rows)

    asyncio.run(check())
