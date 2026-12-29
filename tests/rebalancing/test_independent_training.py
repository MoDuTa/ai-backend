"""공유 날짜표부터 실제 CPU PPO 저장·재개까지, 합성 대여소만 사용한다."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from threading import Event

import pytest

from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.ui.rl_runs import RunRequest, read_latest
from ai_backend.ui.rl_training import train_region


def fixture_inputs(monkeypatch, drive, region):
    from ai_backend.rebalancing import independent_run, regions
    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.contracts import Demand, NetworkSnapshot, StationState
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.engine import Opening, Trip
    from ai_backend.rebalancing.engine.budget import KST, allocate_month, save_plan
    from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

    year = 2025 if region == "seoul" else 2026
    day = date(year, 1, 2)
    publish_date_split(drive, load_registered_split(region))
    locations = {
        str(i): (37.5, 127.0 + i * 0.001) for i in range(11 if region == "seoul" else 2)
    }

    def city(root, d, cache):
        at = datetime.combine(d, time(), KST)
        initial = NetworkSnapshot(
            at, tuple(StationState(k, None, 10, 5, True) for k in locations)
        )
        return CityDay(
            d.strftime("%Y-%m"),
            initial,
            locations,
            (
                Trip(
                    f"{d}-success",
                    at + timedelta(minutes=15),
                    at + timedelta(minutes=23),
                    "0",
                    "1",
                ),
            ),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
            opening=Opening(assumed_receipt=True),
            region=region,
        )

    def forecast(root, d):
        return HistoricalAveragePredictor(
            d,
            (
                (key, w, i, Demand(0, 0))
                for key in locations
                for w in (d.isoweekday(), d.isoweekday() % 7 + 1)
                for i in range(144)
            ),
        )

    area = regions.get_region(region)
    inputs = regions.RegionalInputs(city, forecast, "synthetic-average")
    monkeypatch.setitem(regions._REGIONS, region, replace(area, inputs=lambda: inputs))
    monkeypatch.setattr(
        independent_run, "_holidays", lambda root, y: ({date(y, 1, 1)}, True)
    )
    for month in (1, 2, 8, 9):
        at = datetime(year, month, 1, tzinfo=KST)
        save_plan(
            drive / "config" / "rebalancing" / "budgets",
            allocate_month(
                at.strftime("%Y-%m"),
                {region: len(locations)},
                source="fixture",
                as_of=at,
            ),
        )
    return RunRequest(
        "independent",
        "E0-A",
        day,
        day,
        42,
        8,
        region=region,
        experiment=Experiment(lead_minutes=2),
        device="cpu",
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_e0a_training_from_calendar(tmp_path, monkeypatch, region):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.version import check_checkpoint

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)
    for invalid in [
        {"model_id": "model-" + "a" * 64},
        {"intercept": -0.5},
        {"experiment": Experiment()},
    ]:
        with pytest.raises(ValueError, match="E0-A"):
            replace(req, **invalid)
    monkeypatch.setattr(
        "ai_backend.rebalancing.independent_run.load_plan",
        lambda *_: pytest.fail("학습·재개 중 월 예산표 접근"),
    )
    history = []
    train_region(tmp_path, req, lambda **row: history.append(row), Event())
    run = get_region(region).run_path(req.run_id)
    saved = read_latest(run, region=region)
    assert saved.steps == 8 and saved.policy == "E0-A"
    assert req.budget is saved.budget is saved.request(12).budget is None
    assert "지자체 예산 제한 없음" in saved.budget_label
    assert saved.spec["independent"]["budget_mode"] == "uncapped-training"
    for day in saved.spec["inputs"]["days"].values():
        limits = day["limits"]
        assert limits["city_monthly"] is None
        assert (limits["per_trip"], limits["daily"], limits["monthly"]) == (
            300,
            600,
            6000,
        )
    assert saved.spec["independent"]["simulated_fleet"]
    model, manifest = load_recorded_policy(req.run_id, region=region)
    assert model.width == model.encoder[0].in_features == 24
    assert model.critic[0].in_features == 25
    assert model.actor[-1].out_features == 5
    policy = manifest["spec"]["policy"]
    policy["columns"].reverse()
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, region)
    policy["columns"].reverse()
    with pytest.raises(ValueError, match="지역"):
        check_checkpoint(manifest, "daejeon" if region == "seoul" else "seoul")
    policy["version"] = 5
    policy["columns"].extend(["monthly_budget_ratio", "remaining_month_ratio"])
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, region)
    train_region(tmp_path, saved.request(12, device="cpu"), lambda **row: None, Event())
    assert read_latest(run, region=region).steps == 12
    assert any("검산" in row.get("stage", "") for row in history)


@pytest.mark.parametrize("region", ["daejeon", "seoul"])
def test_extended_independent_training(tmp_path, monkeypatch, region):
    """실자료 접근 없이 장시간 연결을 따로 실행한다."""
    import os

    if os.environ.get("MODUTA_EXTENDED_RL_TEST") != "1":
        pytest.skip("MODUTA_EXTENDED_RL_TEST=1로 5,184단계 연결 검증")
    from time import perf_counter

    import torch

    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)

    def execute(name, steps, resume=False):
        folder = get_region(region).run_path(name)
        request = (
            read_latest(folder, region=region).request(steps, device="cpu")
            if resume
            else replace(req, run_id=name, steps=steps)
        )
        begin = perf_counter()
        rss = 0

        def report(**row):
            nonlocal rss
            rss = max(rss, row.get("rss_bytes", 0))

        train_region(tmp_path, request, report, Event())
        model, manifest = load_recorded_policy(name, region=region)
        assert manifest["steps"] == steps
        print(
            region,
            name,
            steps,
            round(perf_counter() - begin, 2),
            rss,
            manifest["updates"][-1]["policy_loss"],
            flush=True,
        )
        return model.state_dict()

    execute("partial", 144)
    initial = execute("resumed", 288)
    resumed = execute("resumed", 1440, True)
    direct = execute("direct", 1440)
    assert all(torch.equal(value, direct[key]) for key, value in resumed.items())
    final = execute("resumed", 5184, True)
    assert any(
        not torch.equal(initial[key], value)
        for key, value in final.items()
        if "weight" in key
    )


@pytest.mark.parametrize("region", ["daejeon", "seoul"])
def test_independent_comparison_and_replay(tmp_path, monkeypatch, region):
    import os

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation.recording import read_replay, root
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)
    train_region(tmp_path, req, lambda **row: None, Event())
    run = get_region(region).run_path(req.run_id)
    saved = read_latest(run, region=region)
    days = compare.validation_days(region)
    assert len(set(days)) == 14
    extended = os.environ.get("MODUTA_EXTENDED_RL_TEST") == "1"
    if not extended:
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:2])
    key = compare.compare_independent(
        tmp_path,
        region,
        req.run_id,
        req.steps,
        saved.checksum,
        purpose="development",
        stress=extended,
    )
    assert key in compare.list_batches(region)
    batch = compare.read_batch(region, key)
    assert len(batch["rows"]) == (
        {"seoul": 126, "daejeon": 98}[region] if extended else 6
    )
    assert batch["sensitivity"]["complete"] == extended
    assert batch["reports"]["baseline"]["judgment"]["verdict"] == "보류"
    assert batch["costs"]
    expected_pairs = {("baseline", "B", "C"), ("baseline", "B", "E0-A")}
    expected_pairs.update((case, "C", "E0-A") for case in batch["reports"])
    assert {
        (r["condition"], r["baseline_id"], r["candidate_id"]) for r in batch["costs"]
    } == expected_pairs
    assert len(batch["costs"]) == len(expected_pairs) * (4 if region == "seoul" else 1)
    baseline = batch["reports"]["baseline"]["metrics"]
    for r in batch["costs"]:
        if r["candidate_id"] == "C":
            assert r["baseline_points"] == baseline["B"]["approved_points"] == 0
            assert r["candidate_points"] == baseline["C"]["approved_points"]
            assert r["candidate_m"] == baseline["C"]["distance_m"]
            assert r["candidate_model"] is None
            assert r["service_result"] == "무지급 대비 참고"
    check_table(batch, region)
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays

    pairs = {
        r["policy"]: r["replay_id"]
        for r in batch["rows"]
        if r["day"] == days[1].isoformat() and r["condition"] == "baseline"
    }
    assert len(compare_replays(pairs["C"], pairs["E0-A"], region)["maps"]) == 2
    for item in batch["rows"]:
        replay = item["replay_id"]
        meta, report, _, output = read_replay(replay, region)
        assert meta["scenario"] == item["policy"] and output["region"] == region
        assert report["mileage"]["episode_approved_points"] == item["approved_points"]
    timeline = root(region) / replay / "timeline.jsonl.gz"
    original = timeline.read_bytes()
    timeline.write_bytes(original[:-1])
    assert key in compare.list_batches(region)
    with pytest.raises(ValueError, match="지도 기록"):
        compare.read_batch(region, key)
    timeline.write_bytes(original)
    (root(region) / replay / "report.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="지도 기록"):
        compare.read_batch(region, key)


def test_reset_discards_late_comparison_progress(monkeypatch):
    import asyncio
    from queue import SimpleQueue
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui import independent_workspace as workspace

    queues = []
    timers = []
    resets = []

    def new_queue():
        queues.append(SimpleQueue())
        return queues[-1]

    def page():
        resets.append(
            workspace.independent_workspace("seoul", lambda: None, None, Lock(), None)
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            previous = queues[-1]
            resets[-1]()
            previous.put("이전 작업의 늦은 진행 메시지")
            waiting = asyncio.Event()
            resume = asyncio.Event()

            async def pause_refresh(fn, *args):
                waiting.set()
                await resume.wait()
                return ([], []) if fn is workspace.list_runs else {}

            monkeypatch.setattr(workspace.run, "io_bound", pause_refresh)
            user.find(kind=ui.button, content="독립 정책·결과 불러오기").click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            try:
                timers[-1]()
                await user.should_see("지역별 E0-A 기록 확인 중")
            finally:
                resume.set()
            await user.should_see("정책 0개")

    monkeypatch.setattr(workspace, "SimpleQueue", new_queue)
    monkeypatch.setattr(ui, "timer", lambda interval, callback: timers.append(callback))
    asyncio.run(check())


def check_table(batch, region):
    import asyncio
    import csv
    from io import StringIO
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.rebalancing.evaluation.economics import costs_csv
    from ai_backend.ui.independent_workspace import daily_csv, independent_workspace

    replay_ids = []

    async def open_saved(key):
        replay_ids.append(key)

    def page():
        independent_workspace(region, lambda: None, open_saved, Lock(), lambda: None)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="독립 정책·결과 불러오기").click()
            await user.should_see("비교 1건", retries=50)
            user.find(kind=ui.button, content="비교표 열기").click()
            await user.should_see("선택한 하루 지도 재생", retries=60)
            await user.should_see(batch["batch_id"])
            await user.should_see("자정을 넘긴 대여 재시도의 최종 결과는 제외합니다.")
            await user.should_see("이월 재시도는 결과가 확정된 날 한 번만 포함")
            await user.should_see("두 포기율을 직접 비교하지 마세요.")
            assert any(
                c["label"] == "포기율(공통 요청)"
                for table in user.find(kind=ui.table).elements
                for c in table.columns
            )
            assert any(
                {
                    "10분 내 QR 처리 회차",
                    "10분 내 작업 완료(건)",
                    "작업 상태 미확인 회차",
                    "작업 상태 미확인 승인액(P)",
                }
                <= {c["label"] for c in table.columns}
                for table in user.find(kind=ui.table).elements
            )
            assert any(
                row.get("pair") == "기본 · B → C"
                for table in user.find(kind=ui.table).elements
                for row in table.rows
            )
            user.find(kind=ui.button, content="선택한 하루 지도 재생").click()
            await asyncio.sleep(0.05)
            assert replay_ids == [batch["rows"][0]["replay_id"]]

    asyncio.run(check())
    costs = list(csv.DictReader(StringIO(costs_csv(batch["costs"]))))
    assert {(r["baseline_id"], r["candidate_id"]) for r in costs} == {
        ("B", "C"),
        ("B", "E0-A"),
        ("C", "E0-A"),
    }
    csv_rows = list(csv.DictReader(StringIO(daily_csv(batch))))
    assert len(csv_rows) == len(batch["rows"])
    for csv_row, r in zip(csv_rows, batch["rows"], strict=True):
        assert csv_row["재생 ID"] == r["replay_id"]
        assert int(csv_row["승인(P)"]) == r["approved_points"]
        assert int(csv_row["잠재 지급(P)"]) >= r["approved_points"]
        assert (
            int(csv_row["정산 후 잔액(P)"])
            == r["opening_remaining"] - r["approved_points"]
        )
        assert csv_row["잔액 0P 최초 관측(KST)"] == (r["exhausted_at"] or "")
        assert int(csv_row["실주행(m)"]) == r["distance_m"]
        assert int(csv_row["10분 내 QR 처리 회차"]) == r["overlap"]["matched_qr_slots"]
        assert int(csv_row["10분 내 작업 완료(건)"]) == r["overlap"]["completed_visits"]
        assert int(csv_row["작업 상태 미확인 회차"]) == r["overlap"]["unknown_slots"]
        assert (
            int(csv_row["작업 상태 미확인 승인액(P)"])
            == r["overlap"]["unknown_approved_points"]
        )
        assert csv_row["정산 상태"] == ("정산 완료" if r["terminal"] else "이월")
        assert csv_row["마감 미결(건)"] == ("0" if r["terminal"] else "")
