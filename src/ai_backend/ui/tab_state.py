"""Small browser-only drafts. Never restore job execution from a draft."""

import json
from collections.abc import Callable

from nicegui import ui

from ai_backend.ui.connection import logger


class TabState:
    def __init__(self, key: str, values: dict):
        self.key = json.dumps("moduta.v1." + key)
        self.values = values

    @classmethod
    async def read(cls, key: str):
        state = cls(key, {})
        spinner = ui.spinner()
        try:
            await ui.context.client.connected()
            raw = await ui.run_javascript(
                f"return sessionStorage.getItem({state.key})", timeout=5.0
            )
            if raw is not None:
                state.values = json.loads(raw)
                if not isinstance(state.values, dict):
                    raise ValueError
            return state
        except TimeoutError:
            logger.warning("JavaScript 타임아웃 · 화면 상태 복원 실패")
            return None
        except (TypeError, ValueError):
            logger.warning("화면 상태 복원 실패 · 저장 형식 오류")
            return cls(key, {})
        finally:
            spinner.delete()

    def string(self, key: str, default: str = "") -> str:
        value = self.values.get(key)
        return value if isinstance(value, str) else default

    def months(self, key: str) -> list[str]:
        values = self.values.get(key)
        return (
            [m for m in values if isinstance(m, str)]
            if isinstance(values, list)
            else []
        )

    def track(self, snapshot: Callable[[], dict | None]) -> None:
        previous = None
        client = ui.context.client

        def save():
            nonlocal previous
            if not client.has_socket_connection or (values := snapshot()) is None:
                return
            encoded = json.dumps(values, sort_keys=True)
            if encoded != previous:
                ui.run_javascript(
                    f"sessionStorage.setItem({self.key}, {json.dumps(encoded)})"
                )
                previous = encoded

        ui.timer(0.25, save)
