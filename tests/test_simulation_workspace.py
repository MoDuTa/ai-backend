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
