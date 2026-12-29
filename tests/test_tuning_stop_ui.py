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


def test_reopen_during_final_sync_blocks_resume_and_recommendation(
    tmp_path, monkeypatch
):
    from test_tuning_results_ui import scored_trial

    runtime = RuntimeStub()
    runtime.ready(runtime.current, "uuid")
    views = []
    monkeypatch.setattr(
        tuning_workspace, "list_local_studies", lambda *a, **kw: ["demo"]
    )
    report = {
        "study_id": "demo",
        "study_uuid": "uuid",
        "status": "PARTIAL",
        "algorithm": "catboost",
        "selection_metric": "rmse",
        "trial_counts": {"COMPLETE": 1},
        "n_trials": 2,
        "remaining_trials": 1,
        "trials": [scored_trial(0)],
        "ranking": [{"trial": 0, "score": 1.0}],
    }
    monkeypatch.setattr(tuning_workspace.StudyReader, "read", lambda _: report.copy())

    def page():
        view = tuning_workspace.TuningWorkspace(
            tmp_path, lambda *_: None, runtime_factory=lambda *args, **kwargs: runtime
        )
        views.append(view)
        view.show(True)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("실행 제어 상태 확인 중", retries=100)
            view = views[-1]
            assert view.stop_panel.button is None and view.timer.active
            assert view.resumable_study is None
            [apply] = user.find(marker="apply-trial").elements
            assert not apply.enabled
            control = TuningControl(runtime, runtime.current)
            await user.should_see("현재 Trial 완료 후 중지", retries=100)
            user.find(marker="stop-trial").click()
            await user.should_see("중지 예약됨", retries=100)
            control.close()
            runtime.current = None
            runtime.read = lambda: SimpleNamespace(key=control.key, stage="done")
            await user.should_see("안전하게 중지되었습니다", retries=100)
            assert view.resumable_study == report and apply.enabled

            def unavailable():
                raise OSError("unavailable")

            with user, monkeypatch.context() as patch:
                patch.setattr(runtime, "active", unavailable)
                await view.poll()
                assert view.resumable_study is None and not apply.enabled
            with user:
                await view.poll()
                assert view.resumable_study == report and apply.enabled

    asyncio.run(exercise())


def test_stale_poll_cannot_undo_terminal_view(tmp_path, monkeypatch):
    from threading import Event

    runtime = RuntimeStub()
    runtime.ready(runtime.current, "uuid")
    control = TuningControl(runtime, runtime.current)
    views = []
    entered, release = Event(), Event()
    report = {
        "study_id": "demo",
        "study_uuid": "uuid",
        "status": "RUNNING",
        "algorithm": "lightgbm",
        "selection_metric": "mae",
        "trial_counts": {},
        "n_trials": 2,
        "remaining_trials": 2,
        "trials": [],
        "ranking": [],
    }
    monkeypatch.setattr(tuning_workspace.StudyReader, "read", lambda _: report.copy())
    monkeypatch.setattr(
        tuning_workspace, "list_local_studies", lambda *a, **kw: ["demo"]
    )

    def delayed(*args):
        result = stop_view(*args)
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
        return result

    def page():
        view = tuning_workspace.TuningWorkspace(
            tmp_path, lambda *_: None, runtime_factory=lambda *args, **kw: runtime
        )
        views.append(view)
        view.show(True)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("현재 Trial 완료 후 중지", retries=100)
            view = views[-1]
            view.timer.deactivate()
            monkeypatch.setattr(tuning_workspace, "stop_view", delayed)
            with user:
                slow = asyncio.create_task(view.poll())
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    from ai_backend.training.tuning_control import request_stop

                    request_stop(runtime, runtime.current)
                    control.close()
                    runtime.current = None
                    runtime.read = lambda: SimpleNamespace(
                        key=control.key, stage="done"
                    )
                    report.update(status="PARTIAL")
                    await view.poll()
                finally:
                    release.set()
                    await slow
            assert view.snapshot["status"] == "PARTIAL"
            assert view.stop_panel.button is None and not view.control_busy
            assert not view.timer.active

    asyncio.run(exercise())


@pytest.mark.parametrize("phase", ["prepare", "fit", "changed", "switched"])
def test_immediate_confirmation_is_bound_to_the_selected_execution(
    tmp_path, monkeypatch, phase
):
    from dataclasses import replace

    from ai_backend.training.tuning_control import StopMode

    runtime = RuntimeStub()
    if phase != "prepare":
        runtime.ready(runtime.current, "uuid")
    key = runtime.current
    control = TuningControl(runtime, key)
    views = []
    monkeypatch.setattr(
        tuning_workspace, "list_local_studies", lambda *a, **kw: ["demo", "other"]
    )
    monkeypatch.setattr(tuning_workspace.StudyReader, "read", lambda _: None)

    def page():
        view = tuning_workspace.TuningWorkspace(
            tmp_path, lambda *_: None, runtime_factory=lambda *args, **kw: runtime
        )
        views.append(view)
        view.show(True)

    async def exercise():
        async with user_simulation(page) as user:

            async def open_current():
                await user.open("/")
                await user.should_see("demo", retries=100)
                user.find(marker="open-study").click()
                await user.should_see("현재 Trial 완료 후 중지", retries=100)
                return views[-1].stop_panel

            panel = await open_current()
            user.find(marker="stop-immediate").click()
            expected = (
                "입력 준비를 중단" if phase == "prepare" else "미완성 학습 결과는 폐기"
            )
            await user.should_see(expected, retries=100)
            [dialog] = user.find(marker="stop-dialog").elements
            assert dialog.value
            user.find(marker="cancel-stop").click()
            assert not dialog.value
            assert read_stop(runtime, key).requested_at is None
            user.find(marker="stop-trial").click()
            await user.should_see("중지 예약됨", retries=100)
            assert not panel.button.enabled and panel.immediate.enabled
            first = read_stop(runtime, key)
            user.find(marker="stop-immediate").click()
            await user.should_see(expected, retries=100)
            if phase == "switched":
                with user:
                    views[-1].studies.set_value("other")
                await user.should_not_see(expected, retries=100)
                assert read_stop(runtime, key) == first and panel.immediate is None
                return
            if phase == "changed":
                views[-1].timer.deactivate()
                runtime.current = replace(key, execution_id="replacement")
                TuningControl(runtime, runtime.current)
                user.find(marker="confirm-stop").click()
                await user.should_see(
                    "즉시 중지 요청을 확인하지 못했습니다", retries=100
                )
                assert read_stop(runtime, key) == first
                assert read_stop(runtime, runtime.current).requested_at is None
                return
            user.find(marker="confirm-stop").click()
            await user.should_see("즉시 중지 요청됨", retries=100)
            assert not panel.button.enabled and not panel.immediate.enabled
            now = read_stop(runtime, key)
            assert (
                now.mode == StopMode.IMMEDIATE
                and now.requested_at == first.requested_at
            )
            with user:
                panel.show(runtime, replace(panel.view, state=first), "RUNNING")
            assert not panel.immediate.enabled
            panel = await open_current()
            await user.should_see("즉시 중지 요청됨", retries=100)
            assert not panel.button.enabled and not panel.immediate.enabled
            assert views[-1].resumable_study is None
            control.close()
            with user:
                await views[-1].poll()
            await user.should_see("학습 자원 정리 중", retries=100)
            runtime.current = None
            stage = "done" if phase == "prepare" else "error"
            runtime.read = lambda: SimpleNamespace(key=key, stage=stage)
            with user:
                await views[-1].poll()
            await user.should_see(
                "새 Study가 생성되지 않았습니다"
                if phase == "prepare"
                else "중지 처리 중 오류",
                retries=100,
            )
            assert views[-1].resumable_study is None and panel.immediate is None

    asyncio.run(exercise())
