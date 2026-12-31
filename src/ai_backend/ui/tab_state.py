"""Small browser-only drafts. Never restore job execution from a draft."""

import json
from collections.abc import Callable

from nicegui import ui

from ai_backend.training.prediction_horizons import SUPPORTED_HORIZONS
from ai_backend.ui.connection import logger
from ai_backend.ui.horizon_picker import DEFAULT_UI_MINUTES


class TabState:
    def __init__(self, key: str, values: dict):
        self.key = json.dumps("moduta.v1." + key)
        self.values = values
        self._previous: str | None = None

    @classmethod
    async def read(cls, key: str):
        state = cls(key, {})
        client = ui.context.client
        spinner = ui.spinner()
        try:
            await client.connected()
            if client.is_deleted:
                return None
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
            # 브라우저 응답을 기다리는 동안 만료된 화면은 이미 자식 요소를 정리했다.
            if not spinner.is_deleted:
                spinner.delete()

    def string(self, key: str, default: str = "") -> str:
        value = self.values.get(key)
        return value if isinstance(value, str) else default

    def horizon_minutes(self) -> int:
        """새 탭은 120분, 예측 시간 필드가 없던 기존 탭은 60분으로 연다."""
        if not self.values:
            return DEFAULT_UI_MINUTES
        minutes = self.values.get("max_minutes", 60)
        return minutes if type(minutes) is int and minutes in SUPPORTED_HORIZONS else 60

    def months(self, key: str) -> list[str]:
        values = self.values.get(key)
        return (
            [m for m in values if isinstance(m, str)]
            if isinstance(values, list)
            else []
        )

    async def save_confirmed(self, values: dict) -> bool:
        """Publish only after the browser has replaced the submittable draft."""
        self._previous = None
        encoded = json.dumps(json.dumps(values))
        try:
            return (
                await ui.run_javascript(
                    f"sessionStorage.setItem({self.key}, {encoded}); "
                    f"return sessionStorage.getItem({self.key}) === {encoded}",
                    timeout=5.0,
                )
                is True
            )
        except TimeoutError:
            logger.warning("JavaScript 타임아웃 · 원격 요청 ID 저장 확인 실패")
            return False

    def track(self, snapshot: Callable[[], dict | None]) -> None:
        client = ui.context.client

        def save():
            if not client.has_socket_connection or (values := snapshot()) is None:
                return
            encoded = json.dumps(values, sort_keys=True)
            if encoded != self._previous:
                ui.run_javascript(
                    f"sessionStorage.setItem({self.key}, {json.dumps(encoded)})"
                )
                self._previous = encoded

        ui.timer(0.25, save)
