"""Standalone local tuning controls. Never infer an execution key from a Study name."""

import sqlite3
from dataclasses import dataclass

from nicegui import run, ui

from ai_backend.training.tuning_control import (
    ExecutionKey,
    Runtime,
    StopState,
    read_stop,
    request_stop,
)

CONTROL_ERRORS = (OSError, sqlite3.Error, ValueError)


@dataclass(frozen=True)
class StopView:
    key: ExecutionKey
    state: StopState | None
    active: bool


def stop_view(
    runtime: Runtime, region: str, name: str, uuid: str | None
) -> StopView | None:
    key = runtime.active()
    active = key is not None
    if not active:
        event = runtime.read()
        if event is None or event.stage != "done":
            return None
        key = event.key
    if (key.region, key.study_id) != (region, name):
        return None
    if uuid and key.study_uuid and uuid != key.study_uuid:
        return None
    state = read_stop(runtime, key)
    if not active and not (state and state.closed and state.stop_acknowledged):
        return None
    return StopView(key, state, active)


def stop_message(status: str) -> str:
    if status == "PARTIAL":
        return "안전하게 중지되었습니다. 저장한 Study에서 남은 Trial을 이어 실행할 수 있습니다."
    if status == "COMPLETE":
        return (
            "마지막 Trial까지 저장하고 안전하게 중지되었습니다. 남은 Trial이 없습니다."
        )
    return ""


class StopPanel:
    def __init__(self):
        self.view = None
        self.button = None
        self.slot = ui.row().classes("items-center")
        self.info = ui.label().classes("subtle").props('role="status"')

    def clear(self, message: str = ""):
        self.view = self.button = None
        self.slot.clear()
        self.info.set_text(message)

    def show(self, runtime: Runtime, view: StopView | None, status: str):
        if not view or not view.active:
            self.clear(stop_message(status) if view else "")
            return
        if view.state is None:
            self.clear("실행 제어 상태 확인 중")
            return
        if self.view and self.view.key == view.key:
            # An older poll can finish after the request's commit.
            previous = self.view.state
            if (
                previous.requested_at is not None
                and view.state.requested_at is None
                or previous.stop_acknowledged
                and not view.state.stop_acknowledged
                or previous.closed
                and not view.state.closed
            ):
                return
        if self.view != view:
            self.clear()
            self.view = view

            async def click():
                if self.view is not view or not self.button or not self.button.enabled:
                    return
                self.button.disable()
                self.info.set_text("중지 예약 저장 중")
                try:
                    state = await run.io_bound(request_stop, runtime, view.key)
                except CONTROL_ERRORS:
                    if self.view is view:
                        self.clear(
                            "중지 예약을 확인하지 못했습니다. 실행 상태를 다시 확인하세요."
                        )
                    return
                if self.view is view:
                    self.show(runtime, StopView(view.key, state, True), status)

            # A new element ID fences delayed clicks from an earlier attempt.
            with self.slot:
                self.button = (
                    ui.button("현재 Trial 완료 후 중지", on_click=click)
                    .props("outline no-caps")
                    .mark("stop-trial")
                )
        if view.state.closed or view.state.stop_acknowledged:
            self.button.disable()
            self.info.set_text(
                "중지 승인 · 결과 저장 중"
                if view.state.stop_acknowledged
                else "탐색 종료 처리 중"
            )
        elif view.state.requested_at is not None:
            self.button.disable()
            self.info.set_text(
                "중지 예약됨 · 입력 준비가 끝나면 첫 Trial 전에 중지합니다."
                if not view.key.study_uuid
                else "중지 예약됨 · 진행 중인 Trial의 학습과 검증을 마친 후 중지합니다."
            )
        elif self.button.enabled:
            self.info.set_text(
                "입력 준비 중" if not view.key.study_uuid else "탐색 실행 중"
            )
