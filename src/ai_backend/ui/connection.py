"""NiceGUI page lifetime and connection diagnostics."""

import logging

from nicegui import ui

logger = logging.getLogger(__name__)
RECONNECT_SECONDS = 60.0


def watch_connection() -> None:
    client = ui.context.client
    disconnected = False

    def lost() -> None:
        nonlocal disconnected
        if not disconnected and client.tab_id is None:
            disconnected = True
            logger.info("브라우저 연결 종료 client=%s", client.id)

    def connected() -> None:
        nonlocal disconnected
        if disconnected:
            disconnected = False
            logger.info("재연결 성공 client=%s", client.id)

    def expired() -> None:
        if disconnected:
            logger.info("재연결 없이 화면 만료 (탭 종료 포함) client=%s", client.id)

    client.on_disconnect(lost)
    client.on_connect(connected)
    client.on_delete(expired)
