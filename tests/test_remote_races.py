import asyncio
from types import SimpleNamespace as NS

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.drive.job_schema import Replay
from ai_backend.ui import remote_data as panel
from ai_backend.ui import remote_simulation as simulation


@pytest.mark.parametrize("error", [False, True])
def test_late_folder_response_preserves_selection(error):
    waiting, resume = asyncio.Event(), asyncio.Event()
    table = NS(kind="원본", name="자료", pattern="raw/*", describe=lambda: "자료 설명")

    async def io(call, *args):
        if call is panel.catalog.sources:
            return {"a": table, "b": table}, {}
        if call is panel.catalog.browse:
            waiting.set()
            await resume.wait()
            if error:
                raise ValueError("예전 조회 오류")
            return ["old"], ["old.csv"]
        assert call is panel.catalog.files
        return ["new.csv"]

    fields = {}

    def page():
        fields["files"] = panel.data_panel(io)[2]

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="Drive 목록 새로고침").click()
            await user.should_see("등록 표 2개")
            [source] = user.find(kind=ui.select, content="등록 데이터").elements
            user.find(kind=ui.button, content="처음").click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            source.set_value("b")
            user.find(kind=ui.button, content="수록 파일 조회").click()
            await user.should_see("1개 파일")
            files = fields["files"]
            files.set_value(["new.csv"])
            resume.set()
            await asyncio.sleep(0)
            assert source.value == "b" and files.value == ["new.csv"]
            await user.should_not_see("예전 조회 오류")

    asyncio.run(check())


@pytest.mark.parametrize("stage", ["prepare", "publish", "lookup", "read"])
def test_old_simulation_cannot_replace_new_pending(monkeypatch, stage):
    task = Replay(day="2024-01-01")
    old = NS(worker_id="a", operation=task, job_id="old")
    new = NS(worker_id="a", operation=task, job_id="new")
    actions = NS(
        worker=NS(value="a"),
        email="user",
        service=NS(prepare_task="prepare", publish="publish"),
    )
    remote = simulation.RemoteSimulation(actions)
    messages = []
    status = NS(is_deleted=False, set_text=messages.append)

    async def io(call, *args):
        name = {simulation.lookup_job: "lookup", simulation.read_replay: "read"}.get(
            call, call
        )
        if name == stage:
            remote.invalidate()
            remote.pending[("a", task)] = new
            messages.clear()
        if call == simulation.lookup_job:
            return old, NS(
                state="succeeded", progress=100, message="이전 결과", result={}
            )
        if call == simulation.read_replay:
            return {"mapped_trips": 1}
        return old

    actions.io = io
    monkeypatch.setattr(simulation, "asyncio", NS(sleep=lambda _: asyncio.sleep(0)))
    assert asyncio.run(remote.submit("a", task, status)) is None
    assert remote.pending[("a", task)] is new and not messages


@pytest.mark.parametrize("error", [False, True])
def test_monthly_detail_ignores_late_response_and_clears_error(error):
    waiting, resume = asyncio.Event(), asyncio.Event()
    calls = 0

    async def io(call, *args):
        nonlocal calls
        if call == "datasets":
            return {"features-base": ("2024-01", "2024-02")}
        assert call is panel.catalog.dataset_detail
        calls += 1
        if calls == 1:
            waiting.set()
            await resume.wait()
            if error:
                raise ValueError("지난 상세 오류")
            return {"version": "obsolete"}
        if calls == 2:
            raise ValueError("상세 확인 실패")
        return {"version": "current"}

    def page():
        panel.monthly_panel(NS(io=io, service=NS(datasets="datasets")))

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="공유 학습셋 조회").click()
            await user.should_see("공유 학습셋 2개")
            [selection] = user.find(kind=ui.select, content="월 · 피처 조합").elements
            display = user.find(kind=ui.button, content="생성 정보와 품질 검사 보기")
            display.click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            selection.set_value("features-base/2024-01")
            selection.set_value("features-base/2024-02")
            display.click()
            await user.should_see("상세 확인 실패")
            display.click()
            await user.should_see("current")
            resume.set()
            await asyncio.sleep(0)
            await user.should_not_see("지난 상세 오류")
            await user.should_not_see("상세 확인 실패")
            await user.should_not_see("obsolete")
            await user.should_see("current")
            await user.should_see("공유 학습셋 2개")

    asyncio.run(check())


def test_replay_retry_keeps_id_across_pc_and_day_changes(monkeypatch):
    prepared, published = [], []
    actions = NS(
        worker=NS(value="a"),
        email="user",
        service=NS(prepare_task="prepare", publish="publish"),
    )
    remote = simulation.RemoteSimulation(actions)
    status = NS(is_deleted=False, set_text=lambda _: None)

    async def io(call, *args):
        if call == "prepare":
            worker, _, task = args
            request = NS(worker_id=worker, operation=task, job_id=str(len(prepared)))
            prepared.append(request)
            return request
        if call == "publish":
            published.append(args[0].job_id)
            if len(published) <= 3:
                raise simulation.DriveError("게시 응답 누락")
            return
        if call == simulation.lookup_job:
            return prepared[0], NS(
                state="succeeded", progress=100, message="", result={}
            )
        assert call == simulation.read_replay
        return {"mapped_trips": 1}

    actions.io = io
    monkeypatch.setattr(simulation, "asyncio", NS(sleep=lambda _: asyncio.sleep(0)))

    async def run():
        day = Replay(day="2024-01-01")
        for pc, task in (("a", day), ("b", day), ("a", Replay(day="2024-01-02"))):
            actions.worker.value = pc
            remote.invalidate()
            with pytest.raises(ValueError, match="게시 응답 누락"):
                await remote.submit(pc, task, status)
        assert await remote.submit("a", Replay(day=day.day), status) == {
            "mapped_trips": 1
        }
        assert published == ["0", "1", "2", "0"]
        assert ("a", day) not in remote.pending
        assert len(remote.pending) == 2

    asyncio.run(run())
