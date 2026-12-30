import asyncio
import logging

import pytest
from nicegui import core, ui
from nicegui.nicegui import _on_handshake
from nicegui.testing.user_simulation import user_simulation

from ai_backend.ui import data_workspace
from ai_backend.ui.connection import RECONNECT_SECONDS, watch_connection


def test_reconnect_preserves_client_and_heartbeat(caplog):
    caplog.set_level(logging.INFO)

    def page():
        watch_connection()
        ui.input(value="유지")

    async def scenario():
        async with user_simulation(page) as user:
            client = await user.open("/")
            client.page.reconnect_timeout = RECONNECT_SECONDS
            assert client.page.resolve_reconnect_timeout() == 60
            assert (core.sio.eio.ping_interval, core.sio.eio.ping_timeout) == (4, 2)
            socket, document = next(iter(client._socket_to_document_id.items()))
            client.handle_disconnect(socket)
            await asyncio.sleep(0)
            await _on_handshake(
                "test-second",
                {
                    "client_id": client.id,
                    "tab_id": user.tab_id,
                    "document_id": document,
                },
            )
            assert not client.is_deleted
            assert "재연결 성공" in caplog.text
            client.page.reconnect_timeout = 0.01
            client.handle_disconnect("test-second")
            await asyncio.sleep(0.05)
            assert client.is_deleted
            assert "화면 만료" in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["connecting", "reading"])
def test_restore_survives_expired_client(monkeypatch, phase):
    from ai_backend.ui.tab_state import TabState

    async def scenario():
        async with user_simulation(lambda: ui.label("test")) as user:
            client = await user.open("/")
            calls = []

            async def connected():
                if phase == "connecting":
                    client.delete()

            async def javascript(*args, **kwargs):
                calls.append("read")
                client.delete()
                raise TimeoutError

            monkeypatch.setattr(client, "connected", connected)
            monkeypatch.setattr(ui, "run_javascript", javascript)
            with client:
                assert await TabState.read("local") is None
            assert calls == ([] if phase == "connecting" else ["read"])

    asyncio.run(scenario())


def test_drive_timeout_keeps_saved_path(tmp_path, monkeypatch, caplog):
    writes = []
    loaded = asyncio.Event()

    async def timeout(seconds):
        assert seconds == 5
        raise TimeoutError

    def javascript(code, **kwargs):
        if "timeout" in kwargs:
            return timeout(kwargs["timeout"])
        writes.append(code)

    monkeypatch.setattr(ui, "run_javascript", javascript)

    def page():
        data_workspace.dataset_workspace(
            None,
            tmp_path,
            ui.select(["seoul"], value="seoul"),
            lambda _: None,
            lambda *_: loaded.set(),
        )

    async def scenario():
        async with user_simulation(page) as user:
            await user.open("/")
            await asyncio.wait_for(loaded.wait(), 3)
            assert not any("removeItem" in code for code in writes)
            assert "JavaScript 타임아웃" in caplog.text

    asyncio.run(scenario())


def test_tab_draft_restores_only_available_months(tmp_path, monkeypatch):
    import json
    import re

    from ai_backend.ui.dashboard import dashboard
    from ai_backend.ui.tab_state import TabState

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    drive = tmp_path / "drive"
    drive.mkdir()
    from test_model_c_training import make_training_fixture

    output, _ = make_training_fixture(tmp_path)
    original = ui.run_javascript

    def capture(code, **kwargs):
        if code.startswith("sessionStorage.setItem"):
            writes.append(code)
        return original(code, **kwargs)

    monkeypatch.setattr(ui, "run_javascript", capture)
    draft = {
        "configured": str(drive),
        "drive": str(drive),
        "tab": "training",
        "location": str(output),
        "profile": "features-base",
        "checked": ["2024-01", "2023-12"],
        "start": "2024-02",
        "end": "2024-02",
        "algorithm": "catboost",
        "title": "복원",
    }
    writes = []

    async def page():
        state = await TabState.read("local")
        dashboard(
            drive,
            output,
            tmp_path / "models",
            tmp_path / "jobs",
            tmp_path / "studies",
            state=state,
        )

    async def scenario():
        async with user_simulation(page) as user:
            user.javascript_rules[re.compile("return sessionStorage")] = lambda _: (
                json.dumps(draft)
            )
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=60)
            await user.should_see("CatBoost")
            await asyncio.sleep(0.55)
            [title] = user.find(marker="run-title").elements
            assert title.value == "복원"
            [button] = user.find(kind=ui.button, content="학습 시작").elements
            assert button.enabled
            assert len(writes) == 1
            assert "2023-12" not in writes[0]
            assert "2024-01" in writes[0]

    asyncio.run(scenario())


def test_validation_survives_deleted_page_and_blocks_duplicates():
    from threading import Event

    from ai_backend.ui.training_job import EvaluationJob

    job = EvaluationJob()
    release = Event()
    calls = []

    def evaluate(*, progress):
        calls.append(True)
        progress("검증 진행 중")
        assert release.wait(10)
        return {"evaluation_id": "test", "record_warning": "공유 Drive 게시 실패"}

    def page():
        ui.label(job.message)

    async def scenario():
        async with user_simulation(page) as user:
            client = await user.open("/")
            with client:
                task = job.start("첫 검증", evaluate)
            try:
                for _ in range(100):
                    if job.message == "검증 진행 중":
                        break
                    await asyncio.sleep(0.01)
                client.delete()
                await user.open("/")
                await user.should_see("검증 진행 중")
                assert job.start("중복", evaluate) is None
            finally:
                release.set()
            assert (await task)["evaluation_id"] == "test"
            assert not job.running and len(calls) == 1
            await user.open("/")
            await user.should_see(
                "검증 완료 · test · 로컬 결과 저장됨 · 공유 Drive 게시 실패"
            )
            for warning in ("MLflow 기록·내보내기 실패", None):

                def next_run(*, progress, warning=warning):
                    return {"evaluation_id": "next", "record_warning": warning}

                await job.start("다음 검증", next_run)
                assert "검증 완료 · next" in job.message
                assert "Drive 게시 실패" not in job.message
                assert (warning or "모델 새로고침") in job.message

    asyncio.run(scenario())


def test_reconnect_does_not_repeat_catalog_scan(tmp_path, monkeypatch, caplog):
    from ai_backend.ui.tab_state import TabState

    drive = tmp_path / "drive"
    (drive / "regions" / "daejeon").mkdir(parents=True)
    sources = []
    scans = []
    original = data_workspace.list_datasets
    finished = asyncio.Event()
    writes = []

    def scan(root, *args, **kwargs):
        scans.append((root, kwargs.get("region")))
        return original(root, *args, **kwargs)

    monkeypatch.setattr(data_workspace, "list_datasets", scan)
    monkeypatch.setattr(ui, "run_javascript", writes.append)

    def source_changed(root, region, labels):
        sources.append((root, region))
        if labels is not None:
            finished.set()

    def page():
        watch_connection()
        data_workspace.dataset_workspace(
            drive,
            tmp_path / "sets",
            ui.select(["seoul"], value="seoul", label="지역"),
            lambda _: None,
            source_changed,
            state=TabState("local", {"region": "daejeon"}),
        )

    async def wait_scan():
        await asyncio.wait_for(finished.wait(), 5)
        finished.clear()

    async def scenario():
        async with user_simulation(page) as user:
            client = await user.open("/")
            await wait_scan()
            socket, document = next(iter(client._socket_to_document_id.items()))
            client.handle_disconnect(socket)
            await _on_handshake(
                "test-return",
                {
                    "client_id": client.id,
                    "tab_id": user.tab_id,
                    "document_id": document,
                },
            )
            await asyncio.sleep(0.25)
            assert sources == [(drive, "daejeon")]
            assert scans == [(drive, "daejeon")]
            user.find(kind=ui.button, content="목록 새로고침").click()
            await wait_scan()
            [region] = user.find(kind=ui.select, content="지역").elements
            with client:
                region.set_value("seoul")
            await wait_scan()
            assert scans == [(drive, "daejeon"), (drive, "daejeon"), (drive, "seoul")]
            saved = writes.copy()
            [path] = user.find(
                kind=ui.input, content="공유 Drive의 bike-ai 폴더"
            ).elements
            with client:
                path.set_value(str(tmp_path / "missing"))
            user.find(kind=ui.button, content="목록 새로고침").click()
            await wait_scan()
            assert sources[-1] == (None, "seoul")
            assert scans[-1][0] is None and writes == saved
            assert "Drive 목록 조회 실패" in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "recovery", ["same", "different", "local_edit", "missing_month", "reload"]
)
@pytest.mark.parametrize("minutes", [60, 120])
def test_local_outage_keeps_shared_months_and_saves_other_edits(
    tmp_path, monkeypatch, recovery, minutes
):
    import json
    import shutil

    from test_model_c_training import make_training_fixture

    from ai_backend.ui.dashboard import dashboard
    from ai_backend.ui.tab_state import TabState

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    output, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    shared = drive / "training_sets"
    local = output
    if minutes == 120:
        local = output / "horizon-120m-v2"
        shared = shared / "horizon-120m-v2"
        shutil.copytree(output / "features-base", local / "features-base")
    shutil.copytree(local, shared)
    for file in shared.glob("*/*/manifest.json"):
        manifest = json.loads(file.read_text())
        manifest["month"] = file.parent.name
        file.write_text(json.dumps(manifest))

    state = TabState(
        "local",
        {
            "configured": str(drive),
            "drive": str(drive),
            "location": str(shared),
            "max_minutes": minutes,
            "profile": "features-base",
            "checked": ["2024-01"],
            "start": "2024-02",
            "end": "2024-02",
        },
    )
    original = data_workspace.list_datasets
    outage = False
    snapshots = []

    def scan(root, *args, **kwargs):
        if root and outage:
            raise OSError("일시적인 조회 실패")
        return original(root, *args, **kwargs)

    def page():
        dashboard(
            drive,
            output,
            tmp_path / "models",
            tmp_path / "jobs",
            tmp_path / "studies",
            state=state,
        )

    monkeypatch.setattr(data_workspace, "list_datasets", scan)
    monkeypatch.setattr(
        TabState, "track", lambda self, snapshot: snapshots.append(snapshot)
    )

    async def scenario():
        nonlocal outage
        async with user_simulation(page) as user:
            client = await user.open("/")
            await user.should_see("Drive 연결됨", retries=60)
            [snapshot] = snapshots
            assert snapshot()["location"] == str(shared)
            assert snapshot()["max_minutes"] == minutes
            refresh = user.find(kind=ui.button, content="목록 새로고침")
            outage = True
            refresh.click()
            await user.should_see("일시적인 조회 실패", retries=60)
            user.find(kind=ui.tab, content="학습").click()
            [title] = user.find(marker="run-title").elements
            with client:
                title.set_value("장애 중 편집")
            saved = snapshot()
            assert (
                saved
                and saved["title"] == "장애 중 편집"
                and saved["tab"] == "training"
            )
            assert saved["drive"] == str(drive) and saved["location"] == str(shared)
            assert saved["checked"] == ["2024-01"]
            if recovery == "local_edit":
                user.find(kind=ui.checkbox, content="2024-03").click()
                assert snapshot()["checked"] == ["2024-03"]
            user.find(kind=ui.tab, content="데이터 목록·생성").click()
            if recovery == "reload":
                client.delete()
                state.values = saved
                offline = drive / "offline"
                shared.rename(offline)
                await user.open("/")
                await user.should_see("일시적인 조회 실패", retries=60)
                snapshot = snapshots[-1]
                assert snapshot()["checked"] == ["2024-01"]
                offline.rename(shared)
                refresh = user.find(kind=ui.button, content="목록 새로고침")
            elif recovery == "different":
                other = tmp_path / "other"
                shutil.copytree(drive, other)
                [path] = user.find(
                    kind=ui.input, content="공유 Drive의 bike-ai 폴더"
                ).elements
                with client:
                    path.set_value(str(other))
            elif recovery == "missing_month":
                (shared / "features-base" / "2024-02" / "manifest.json").unlink()
            outage = False
            refresh.click()
            await user.should_see("Drive 연결됨", retries=60)
            restored = snapshot()
            [button] = user.find(kind=ui.button, content="학습 시작").elements
            assert button.enabled == (recovery in ("same", "reload"))
            if recovery in ("different", "local_edit"):
                assert restored["location"] == str(local)
                assert restored["checked"] == (
                    ["2024-03"] if recovery == "local_edit" else []
                )
            else:
                assert restored["location"] == str(shared)
                assert restored["checked"] == ["2024-01"]
                expected = "2024-02" if recovery in ("same", "reload") else None
                assert restored["start"] == restored["end"] == expected

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        ({}, 120),
        ({"profile": "features-base"}, 60),
        ({"max_minutes": 30}, 30),
        ({"max_minutes": 60}, 60),
        ({"max_minutes": 120}, 120),
        ({"max_minutes": 90}, 60),
    ],
)
def test_new_tab_and_saved_horizons(draft, expected):
    from ai_backend.ui.tab_state import TabState

    assert TabState("local", draft).horizon_minutes() == expected
    assert TabState("remote.test", draft).horizon_minutes() == expected


@pytest.mark.parametrize("error", [ValueError, OSError, PermissionError])
def test_rental_link_error_keeps_shared_list_and_allows_retry(tmp_path, monkeypatch, error):
    import json
    import os
    from pathlib import Path

    drive = (tmp_path / "drive").resolve()
    calendar = drive / "raw/calendar/holiday/2025.json"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("{}", encoding="utf8")
    catalog = drive / "regions/seoul/config/catalog.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_text(json.dumps({
        "version": 1, "region": "seoul", "groups": {},
        "sources": {"holidays": {
            "name": "공유 휴일 목록", "kind": "원본", "description": "공휴일",
            "patterns": ["raw/calendar/holiday/{year}.json"],
        }},
    }), encoding="utf8")
    rentals = drive / data_workspace.RENTAL_COUNTS
    rentals.mkdir(parents=True)
    (rentals / "2025-04.parquet").touch()
    sources = []
    checked = []
    original = data_workspace.input_path

    def validate(root, key):
        checked.append((root, key))
        if len(checked) == 1 and error is not PermissionError:
            raise error("대여 경로 연결 오류")
        return original(root, key)

    def page():
        data_workspace.dataset_workspace(
            drive,
            tmp_path / "sets",
            ui.select(["seoul"], value="seoul", label="지역"),
            lambda _: None,
            lambda root, region, labels: sources.append(root) if labels is not None else None,
        )

    monkeypatch.setattr(data_workspace, "input_path", validate)
    warning = "대여 경로 연결 오류"
    if error is PermissionError:
        scan = os.scandir

        def denied(folder):
            if not checked and Path(folder) == rentals:
                raise PermissionError("offline")
            return scan(folder)

        monkeypatch.setattr(os, "scandir", denied)
        warning = "대여 집계 폴더 읽기 실패"

    async def scenario():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see(warning, retries=60)
            await user.should_see("공유 휴일 목록")
            [month] = user.find(kind=ui.select, content="생성할 월").elements
            [generate] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            assert sources == [drive]
            assert not month.options and not generate.enabled
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see("Drive 연결됨 · 수록 기간", retries=60)
            assert month.options == ["2025-04"]
            assert sources == [drive, drive]
            assert checked == [(drive, data_workspace.RENTAL_COUNTS)] * 2

    asyncio.run(scenario())
