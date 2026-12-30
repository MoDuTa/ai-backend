"""Standalone local tuning controls. Never infer an execution key from a Study name."""

import sqlite3
from dataclasses import dataclass

from nicegui import run, ui

from ai_backend.training.tuning_control import (
    ExecutionKey,
    Runtime,
    StopMode,
    StopState,
    read_stop,
    request_stop,
)
from ai_backend.training.tuning_progress import TuningProgress

CONTROL_ERRORS = (OSError, sqlite3.Error, ValueError)


@dataclass(frozen=True)
class StopView:
    key: ExecutionKey
    state: StopState | None
    active: bool
    failed: bool = False

    def stop_label(self, *, waiting: bool) -> str:
        if not self.state or not (self.active or waiting):
            return ""
        if self.state.stop_acknowledged:
            return "중지 승인 · 재시도 대기 중" if waiting else "중지 승인 · 종료 처리 중"
        if self.state.requested_at is not None:
            return "즉시 중지 요청됨" if self.state.mode == StopMode.IMMEDIATE else "중지 예약됨"
        return ""


def stop_view(
    runtime: Runtime,
    region: str,
    name: str,
    uuid: str | None,
    event: TuningProgress | None = None,
) -> StopView | None:
    # Use the reader's event when available. A click still validates the live owner.
    if event and event.status == "INTERRUPTED":
        return None
    key = event.key if event else runtime.active()
    active = event.stage not in {"done", "error"} if event else key is not None
    failed = bool(event and event.stage == "error")
    if not event and not active:
        event = runtime.read()
        if event is None or event.stage not in {"done", "error"}:
            return None
        failed = event.stage == "error"
        key = event.key
    if (key.region, key.study_id) != (region, name):
        return None
    if uuid and key.study_uuid and uuid != key.study_uuid:
        return None
    state = read_stop(runtime, key)
    if not active and not (state and state.closed and state.stop_acknowledged):
        return None
    return StopView(key, state, active, failed)


def stop_message(status: str | None) -> str:
    if status in {"STOPPED", None}:
        return "입력 준비 중 중지 완료 · 새 Study가 생성되지 않았습니다."
    if status == "FAILED":
        return "탐색 실패 · 중지 요청과 별도로 실패 기록을 확인하세요."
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
        self.button = self.immediate = None
        self.slot = ui.row().classes("items-center")
        self.info = ui.label().classes("subtle").props('role="status"')

    def clear(self, message: str = ""):
        self.view = self.button = self.immediate = None
        self.slot.clear()
        self.info.set_text(message)

    def show(self, runtime: Runtime, view: StopView | None, status: str):
        if not view or not view.active:
            if view and view.failed:
                self.clear("중지 처리 중 오류가 발생했습니다. 실행 기록을 확인하세요.")
            else:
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
                or previous.mode == StopMode.IMMEDIATE
                and view.state.mode != StopMode.IMMEDIATE
                or previous.stop_acknowledged
                and not view.state.stop_acknowledged
                or previous.closed
                and not view.state.closed
            ):
                return
        if self.view != view:
            self.clear()
            self.view = view

            async def submit(mode):
                if self.view is not view or not self.immediate.enabled:
                    return
                if mode == StopMode.AFTER_TRIAL and not self.button.enabled:
                    return
                self.button.disable()
                self.immediate.disable()
                caption = (
                    "즉시 중지 요청" if mode == StopMode.IMMEDIATE else "중지 예약"
                )
                self.info.set_text(f"{caption} 저장 중")
                try:
                    state = await run.io_bound(
                        request_stop, runtime, view.key, mode=mode
                    )
                except CONTROL_ERRORS:
                    if self.view is view:
                        self.clear(
                            f"{caption}을 확인하지 못했습니다. 실행 상태를 다시 확인하세요."
                        )
                    return
                if self.view is view:
                    self.show(runtime, StopView(view.key, state, True), status)

            async def reserve():
                await submit(StopMode.AFTER_TRIAL)

            async def confirm():
                if not dialog.value or self.view is not view:
                    return
                dialog.close()
                await submit(StopMode.IMMEDIATE)

            # Replacing the slot invalidates both buttons and the captured confirmation.
            with self.slot:
                self.button = (
                    ui.button("현재 Trial 완료 후 중지", on_click=reserve)
                    .props("outline no-caps")
                    .mark("stop-trial")
                )
                with ui.dialog().mark("stop-dialog") as dialog, ui.card().classes("max-w-md"):
                    if view.key.study_uuid:
                        ui.label("현재 진행 중인 Trial을 중단하시겠습니까?").classes(
                            "text-h6"
                        )
                        ui.label(
                            "미완성 학습 결과는 폐기됩니다. 완료된 Trial은 유지되며 남은 탐색은 이어 실행할 수 있습니다."
                        )
                    else:
                        ui.label("입력 준비를 중단하시겠습니까?").classes("text-h6")
                        ui.label(
                            "기존 Study는 유지됩니다. 새 Study가 만들어지기 전에 멈추면 새로 시작해야 합니다."
                        )
                    ui.label(
                        "LightGBM·XGBoost는 반복 사이, CatBoost는 워커의 중단 확인 후, Random Forest는 트리 묶음 사이에 멈춥니다."
                    )
                    ui.label(
                        "진행 중인 연산과 기록을 마칠 때까지 시간이 걸릴 수 있습니다. 종료 안내가 나올 때까지 프로그램을 닫지 마세요."
                    )
                    with ui.row().classes("w-full justify-end"):
                        ui.button("취소", on_click=dialog.close).props("flat").mark(
                            "cancel-stop"
                        )
                        ui.button("즉시 중지", color="negative", on_click=confirm).mark(
                            "confirm-stop"
                        )
                self.immediate = (
                    ui.button(
                        "즉시 중지",
                        icon="stop_circle",
                        color="negative",
                        on_click=dialog.open,
                    )
                    .props("outline no-caps")
                    .mark("stop-immediate")
                )
        if view.state.closed or view.state.stop_acknowledged:
            self.button.disable()
            self.immediate.disable()
            self.info.set_text(
                "즉시 중지 승인 · 기록 및 학습 자원 정리 중"
                if view.state.stop_acknowledged
                and view.state.mode == StopMode.IMMEDIATE
                else "중지 승인 · 결과 저장 중"
                if view.state.stop_acknowledged
                else "탐색 종료 처리 중"
            )
        elif view.state.mode == StopMode.IMMEDIATE:
            self.button.disable()
            self.immediate.disable()
            self.info.set_text("즉시 중지 요청됨 · 현재 작업 중단 대기 중")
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
