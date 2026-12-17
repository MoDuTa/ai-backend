import asyncio
import logging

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
                dict(client_id=client.id, tab_id=user.tab_id, document_id=document),
            )
            assert not client.is_deleted
            assert "재연결 성공" in caplog.text
            client.page.reconnect_timeout = 0.01
            client.handle_disconnect("test-second")
            await asyncio.sleep(0.05)
            assert client.is_deleted
            assert "화면 만료" in caplog.text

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

