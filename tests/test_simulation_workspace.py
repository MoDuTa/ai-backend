import asyncio

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.ui import simulation_workspace as workspace


@pytest.mark.parametrize("delay_at", ["map_init", "browser_response"])
def test_drive_change_during_replay(tmp_path, monkeypatch, delay_at):
    drive = tmp_path / "A"
    waiting, resume = asyncio.Event(), asyncio.Event()
    render_calls = []

    async def read_day(_replay, root, *_args):
        return {
            "offers": [],
            "mapped_trips": 1,
            "excluded": 0,
            "snapshot_month": root.name,
            "snapshot_published_on": "2022-01-01",
        }

    async def initialize(_map):
        if delay_at == "map_init" and not waiting.is_set():
            waiting.set()
            await resume.wait()

    def javascript(code, **kwargs):
        if "timeout" not in kwargs:
            return None
        render_calls.append(code)

        async def browser_response():
            if delay_at == "browser_response" and not waiting.is_set():
                waiting.set()
                await resume.wait()
            return True

        return browser_response()

    def page():
        enter, _, reset = workspace.simulation_workspace(lambda: drive)
        enter()

        def switch():
            nonlocal drive
            drive = tmp_path / "B"
            reset()
            enter()

        ui.button("Drive B", on_click=switch)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            load = user.find(kind=ui.button, content="하루 불러오기")
            load.click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            user.find(kind=ui.button, content="Drive B").click()
            await user.should_not_see("대여 이력을 읽는 중", retries=5)
            resume.set()
            await asyncio.sleep(0)
            await user.should_not_see("재생 준비 완료")
            [slider] = user.find(kind=ui.slider).elements
            assert not slider.enabled
            assert len(render_calls) == (1 if delay_at == "browser_response" else 0)
            load.click()
            await user.should_see("재생 준비 완료")
            await user.should_see("대여소 위치 기준 B")
            assert slider.enabled

    monkeypatch.setattr(workspace.run, "io_bound", read_day)
    monkeypatch.setattr(ui.leaflet, "initialized", initialize)
    monkeypatch.setattr(workspace.ui, "run_javascript", javascript)
    asyncio.run(check())


@pytest.mark.parametrize("policy", ["fixed", "baseline"])
def test_reopen_policy_replay_and_repeat(monkeypatch, policy):
    from types import SimpleNamespace

    from ai_backend.drive.job_schema import Policy, Replay

    day = "2024-02-02"
    original = "job-comparison1"
    compared = Policy(
        start="2024-02-01",
        end=day,
        reward=700,
        acceptance=0.5,
        radius=200,
        limit=100,
        budget=7000,
    )
    stats = {k: 0 for k in workspace.METRICS}
    calls = []

    def payload(rows):
        return {
            "offers": rows,
            "mapped_trips": 1,
            "excluded": 0,
            "snapshot_month": "2024-01",
            "snapshot_published_on": "2024-01-01",
        }

    async def restore(worker, job):
        if job == original:
            return compared, {
                "traces": {key: (key, original) for key in ("fixed", "baseline")},
                "stations": 1,
                "offers": {"fixed": 1, "baseline": 0},
                "fixed": stats,
                "baseline": stats,
                "samples": 0,
                "coverage": 0,
                "days": [{"day": day, "baseline": stats, "fixed": stats}],
            }
        if job == "actual":
            return Replay(day="2024-02-03"), payload([])
        return Replay(day=day, policy=policy, comparison=original), payload(
            [{"trip": "1"}] if policy == "fixed" else []
        )

    async def replay(status, worker, selected, cache, trace, snapshot):
        calls.append(
            (selected.isoformat(), trace, snapshot.isoformat() if snapshot else None)
        )
        return payload([])

    async def initialize(_map):
        return None

    def javascript(code, **kwargs):
        if "timeout" in kwargs:
            return asyncio.sleep(0, result=True)

    def page():
        enter, _, _ = workspace.simulation_workspace(
            lambda: "pc", remote=SimpleNamespace(restore=restore, replay=replay)
        )
        enter()

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [job] = user.find(
                kind=ui.input, content="완료한 시뮬레이션 작업 ID"
            ).elements
            [selector] = user.find(kind=ui.select, content="재생할 정책").elements
            open_saved = user.find(kind=ui.button, content="저장 결과 열기")
            load = user.find(kind=ui.button, content="하루 불러오기")
            job.set_value("stored")
            open_saved.click()
            await user.should_see("재생 준비 완료")
            assert selector.value == policy
            await user.should_see(
                "당일 정책 제안 1건" if policy == "fixed" else "당일 정책 제안 0건"
            )
            load.click()
            await asyncio.sleep(0.1)
            assert calls == [(day, (policy, original), compared.start)]
            job.set_value("actual")
            open_saved.click()
            await user.should_see("2024-02-03 · 실제 이력")
            assert selector.value == "actual" and list(selector.options) == ["actual"]
            await user.should_not_see("당일 정책 제안")
            load.click()
            await asyncio.sleep(0.1)
            assert calls[-1] == ("2024-02-03", None, None)

    monkeypatch.setattr(ui.leaflet, "initialized", initialize)
    monkeypatch.setattr(ui, "run_javascript", javascript)
    asyncio.run(check())
