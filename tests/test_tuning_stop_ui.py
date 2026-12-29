import asyncio
from types import SimpleNamespace

import pytest
from nicegui.testing.user_simulation import user_simulation
from test_tuning_control import RuntimeStub

from ai_backend.training.tuning_control import TuningControl, read_stop
from ai_backend.ui import tuning_workspace
from ai_backend.ui.tuning_stop import stop_view


def test_stop_workspace_restores_request_across_pages(tmp_path, monkeypatch):
    folder = tmp_path / "demo"
    folder.mkdir()
    runtime = RuntimeStub(folder / "runtime.sqlite3")
    key = runtime.current
    control = TuningControl(runtime, key)
    report = {}
    views = []
    monkeypatch.setattr(
        tuning_workspace.StudyReader, "read", lambda self: report.copy() or None
    )

    def page():
        view = tuning_workspace.TuningWorkspace(
            tmp_path, lambda *_: None, runtime_factory=lambda *args, **kwargs: runtime
        )
        view.show(True)
        views.append(view)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("현재 Trial 완료 후 중지", retries=100)
            user.find(marker="stop-trial").click()
            await user.should_see("첫 Trial 전에 중지", retries=100)
            assert not views[-1].stop_panel.button.enabled
            first = read_stop(runtime, key)
            await user.open("/")
            await user.should_see("demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("중지 예약됨", retries=100)
            assert not views[-1].stop_panel.button.enabled
            assert read_stop(runtime, key) == first

            ready = runtime.ready(key, "uuid")
            control.bind("demo", "uuid")
            assert not control.boundary(None)
            control.close()
            runtime.current = None
            runtime.read = lambda: SimpleNamespace(key=ready, stage="done")
            report.update(
                study_id="demo",
                study_uuid="uuid",
                status="PARTIAL",
                algorithm="lightgbm",
                selection_metric="mae",
                trial_counts={},
                n_trials=2,
                remaining_trials=2,
                trials=[],
                ranking=[],
            )
            await user.should_see("안전하게 중지되었습니다", retries=100)
            assert views[-1].resumable_study == report
            assert views[-1].stop_panel.button is None

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "region,name,uuid",
    [
        ("daejeon", "demo", "uuid"),
        ("seoul", "other", "uuid"),
        ("seoul", "demo", "wrong"),
    ],
)
def test_another_local_view_cannot_target_execution(region, name, uuid):
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    runtime.ready(runtime.current, "uuid")
    control.bind("demo", "uuid")
    assert stop_view(runtime, region, name, uuid) is None


def test_shared_view_and_stale_click_cannot_request_stop(tmp_path, monkeypatch):
    runtime = RuntimeStub()
    old = runtime.current
    TuningControl(runtime, old)
    views = []
    monkeypatch.setattr(
        tuning_workspace, "list_local_studies", lambda *args, **kw: ["demo"]
    )

    def page():
        view = tuning_workspace.TuningWorkspace(
            tmp_path, lambda *_: None, runtime_factory=lambda *args, **kw: runtime
        )
        view.show(True)
        views.append(view)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("현재 Trial 완료 후 중지", retries=100)
            runtime.ready(old, "uuid")
            user.find(marker="stop-trial").click()
            await user.should_see("중지 예약을 확인하지 못했습니다", retries=100)
            assert read_stop(runtime, runtime.current).requested_at is None
            view = views[-1]
            with user:
                await view._open_shared("uuid/digest")
                await view.poll()
            assert view.shared_open and view.stop_panel.button is None
            assert read_stop(runtime, runtime.current).requested_at is None

    asyncio.run(exercise())
