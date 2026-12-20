"""서울 E/F 관리의 입력 제한, 실행 슬롯, 진행률과 체크포인트 재개를 검사한다."""

import asyncio
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.ui import rl_training, rl_workspace
from ai_backend.ui.rl_runs import RunRequest, list_runs
from ai_backend.ui.training_job import TrainingJob

DAY = date(2025, 2, 12)


def test_period_and_resume_validation():
    request = RunRequest("trial", "E", DAY, DAY + timedelta(days=1), 42, 288)
    assert request.days == (DAY, DAY + timedelta(days=1))
    for change in (
        {"policy": "G"},
        {"seed": -1},
        {"steps": 2.5},
        {"budget": -1},
        {"budget": 1.1},
        {"completed": 288},
        {"last": DAY - timedelta(days=1)},
    ):
        with pytest.raises(ValueError):
            replace(request, **change)


def test_dashboard_without_rl_group(tmp_path, monkeypatch):
    from ai_backend.ui.dashboard import dashboard

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: False)

    def page():
        dashboard(None, tmp_path / "datasets", tmp_path / "models")

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.tab, content="강화학습").click()
            await user.should_see("이 PC에 저장된 정책이 없습니다.")
            [start] = user.find(kind=ui.button, content="새 정책 학습").elements
            assert not start.enabled
            user.find(kind=ui.tab, content="시뮬레이션").click()
            await user.should_see("하루 불러오기")

    asyncio.run(check())


def test_job_guard_failure_and_retry(monkeypatch, tmp_path):
    slot = TrainingJob()
    request = RunRequest("trial", "F", DAY, DAY, 42, 288)
    gate = Event()

    def train(root, config, report, stop):
        assert root == tmp_path and config == request
        gate.wait(timeout=5)
        if not stop.is_set():
            raise ValueError("서울 자료 누락")
        report(saved=100)
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "train_region", train)

    async def check():
        async with user_simulation(lambda: ui.label("test")) as user:
            await user.open("/")
            task = slot.policy.start(slot, tmp_path, request)
            assert slot.occupied and slot.policy.status.running
            assert slot.policy.start(slot, tmp_path, request) is None
            assert slot.start_task("other", lambda: asyncio.sleep(0)) is None
            gate.set()
            await task
            assert "서울 자료 누락" in slot.policy.status.stage
            retry = slot.policy.start(slot, tmp_path, request)
            slot.policy.stop.set()
            await retry
            assert slot.policy.status.saved == 100 and not slot.policy.status.running

    asyncio.run(check())


def test_policy_controls_and_live_coverage(tmp_path, monkeypatch):
    slot = TrainingJob()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)

    def train(drive, request, report, stop):
        report(stage="행동 수집", stations=100, active=70, missing=28, reward=-1.25)
        if not stop.wait(timeout=10):
            raise RuntimeError("중단 요청 누락")
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "train_region", train)

    def page():
        rl_workspace.rl_workspace(slot, lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [policy] = user.find(kind=ui.toggle).elements
            with user:
                policy.set_value("F")
            start = user.find(kind=ui.button, content="새 정책 학습")
            start.click()
            await user.should_see("70 / 100곳", retries=50)
            await user.should_see("28.0%")
            await user.should_see("-1.25")
            assert slot.policy.status.request.policy == "F"
            assert slot.policy.status.request.budget == 30_000
            assert not next(iter(start.elements)).enabled
            user.find(kind=ui.button, content="저장 후 중단").click()
            for _ in range(50):
                if not slot.occupied:
                    break
                await asyncio.sleep(0.05)
            assert slot.policy.status.stage == "저장 후 중단"

    asyncio.run(check())


def test_region_change_clears_last_policy_metrics(tmp_path, monkeypatch):
    from ai_backend.rebalancing import regions

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        regions._REGIONS,
        "daejeon",
        regions.Region("daejeon", "대전", "test", 1, lambda: None),
    )
    slot = TrainingJob()
    slot.policy._status = rl_training.Status(
        RunRequest("trial", "E", DAY, DAY, 42, 288),
        running=False,
        stations=20,
        active=17,
    )
    area = "seoul"

    def page():
        refresh = rl_workspace.rl_workspace(
            slot, lambda: tmp_path, lambda: True, get_region_id=lambda: area
        )
        ui.button("목록 확인", on_click=refresh)

    async def check():
        nonlocal area
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="목록 확인").click()
            await user.should_see("서울 전역")
            await user.should_see("17 / 20곳")
            area = "daejeon"
            await user.should_see("대전 전역", retries=40)
            await user.should_not_see("17 / 20곳")
            await user.should_see("실행 대기")

    asyncio.run(check())


def _tiny_inputs(drive, days, report, region, inputs, store):
    from ai_backend.rebalancing.adapters.seoul import SeoulDay
    from ai_backend.rebalancing.contracts import (
        CenterState,
        Demand,
        NetworkSnapshot,
        StationForecast,
        StationState,
        Usage,
    )
    from ai_backend.rebalancing.evaluation.dispatch import TRUCK_CAPACITY
    from ai_backend.rebalancing.predictors import FixedDemandPredictor

    start = datetime.combine(DAY, datetime.min.time(), timezone(timedelta(hours=9)))
    station = StationState(
        "A",
        "C",
        20,
        5,
        True,
        pending_delivery=0,
        pending_pickup=0,
        usage_history=(Usage(0, 0),) * 6,
    )
    snapshot = NetworkSnapshot(
        start,
        (station, replace(station, station_no="B", inventory=None)),
        (CenterState("C", 1, 0, 0, TRUCK_CAPACITY, 0, 0),),
    )
    data = SeoulDay(
        "2025-02",
        snapshot,
        {"A": (37.5, 127.0), "B": (37.501, 127.0)},
        (),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    zero = Demand(0, 0)
    store.add(DAY, data, FixedDemandPredictor(StationForecast(zero, zero, zero)))


@pytest.mark.parametrize("policy", ["E", "F"])
def test_real_policy_pause_resume_and_catalog(policy, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import mileage_training

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_training, "_inputs", _tiny_inputs)
    settings = mileage_training.PPOSettings(rollout_steps=2, batch_size=2, epochs=1)
    monkeypatch.setattr(mileage_training, "PPOSettings", lambda **kwargs: settings)
    budget = 0 if policy == "E" else 150
    from ai_backend.rebalancing.experiment_settings import Experiment

    exp = Experiment(trucks_per_center=2, speed_kmh=17, service_seconds=40, failures=7)
    request = RunRequest(
        "trial", policy, DAY, DAY, 42, 4, budget=budget, intercept=-0.5, experiment=exp
    )
    log = []

    def report(**row):
        log.append(row)

    stop = Event()
    stop.set()
    with pytest.raises(rl_training._Paused):
        rl_training.train_region(tmp_path, request, report, stop)
    [saved], errors = list_runs()
    assert saved.steps == 2 and not errors
    assert saved.request(4).experiment == exp and saved.request(4).intercept == -0.5
    assert saved.spec["rewards"]["failures"] == 7
    assert saved.budget == saved.request(4).budget == budget
    assert log[-2]["remaining"] == budget
    assert saved.spec["inputs"]["days"][str(DAY)]["limits"]["show_available"]
    with pytest.raises(ValueError, match="저장 단계"):
        rl_training.train_region(
            tmp_path, replace(saved.request(4), budget=300), report, stop
        )
    assert saved.policy == policy and saved.days == [str(DAY)]
    assert log[-1]["mean_reward"] == pytest.approx(saved.reward(saved.updates[-1]))
    assert log[-2]["stations"] == 2 and log[-2]["missing"] == 1
    assert log[-2]["active"] == 1
    assert log[-1]["saved"] == 2
    stop.clear()
    log.clear()
    rl_training.train_region(tmp_path, saved.request(4), report, stop)
    assert [x["collected"] for x in log if "collected" in x] == [2, 2, 3, 4]
    assert log[-1]["saved"] == 4
    with pytest.raises(ValueError, match="목록"):
        rl_training.train_region(tmp_path, saved.request(4), report, stop)
    root = Path("data/rebalancing_runs/trial")
    (root / ".pending-x").mkdir()
    [latest], errors = list_runs()
    assert latest.steps == 4 and len(latest.updates) == 2 and not errors
    (root / "step-000000004/manifest.json").write_bytes(b"broken")
    assert list_runs()[0] == [] and "체크섬" in list_runs()[1][0]
