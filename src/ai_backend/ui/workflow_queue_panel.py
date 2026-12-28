"""서울·대전이 함께 쓰는 이 PC의 워크플로우 대기열."""

import json
import sqlite3
from collections.abc import Callable
from functools import partial
from pathlib import Path

from nicegui import run, ui

from ai_backend.features.regions import REGION_LABELS
from ai_backend.flows.workflow_queue import WorkflowQueue, queue_error_message
from ai_backend.flows.workflow_runner import run_queue
from ai_backend.ui.training_job import TrainingJob

STATUS = {
    "queued": "대기",
    "running": "실행 중",
    "completed": "완료",
    "cancelled": "취소",
    "stopped": "정지 완료",
    "failed": "실패",
    "interrupted": "실행 중단",
}
ERRORS = (OSError, ValueError, RuntimeError, sqlite3.Error)


class QueuePanel:
    def __init__(
        self,
        root: Path,
        region: str,
        training_job: TrainingJob,
        is_current: Callable[[], bool],
        is_visible: Callable[[], bool],
        select_record: Callable[[str], None],
    ):
        self.root, self.region = root, region
        self.job, self.is_current, self.select_record = (
            training_job,
            is_current,
            select_record,
        )
        self.is_visible = is_visible
        self.store: WorkflowQueue | None = None
        self.entries = ()
        self.unreported = False
        self.active = set()
        self.revision = 0
        self.available = not (root / "queue.sqlite3").is_file()
        self.running = None
        self.loading = False
        ui.html("<h2>이 PC의 대기열</h2>").classes("catalog-title")
        self.summary = (
            ui.label().classes("font-semibold").mark("workflow-queue-summary")
        )
        ui.label(
            "서울과 대전의 대기 작업을 등록 순서대로 실행합니다. 실행 중 추가한 작업도 포함됩니다."
        ).classes("subtle")
        self.recovery_note = ui.label().classes("text-warning break-all").props('role="status"')
        self.rows = ui.column().classes("w-full gap-1 max-h-72 overflow-y-auto")
        self.fail_fast = ui.checkbox("첫 실패에서 대기열 멈추기").props("dense")
        with ui.row().classes("w-full items-center gap-2"):
            self.start = (
                ui.button("대기열 실행", icon="playlist_play")
                .props("unelevated no-caps")
                .mark("workflow-run-queue")
                .disable()
            )
            ui.button("대기열 새로고침", icon="refresh", on_click=self.refresh).props(
                "flat no-caps"
            )
        self.note = ui.label().classes("subtle break-all").props('role="status"')
        self.summary.set_text(
            "대기 중인 실험이 없습니다." if self.available else "대기열 확인 중"
        )
        ui.timer(2, self.poll, immediate=True)

    def read(self):
        warnings = set()
        if not (self.root / "queue.sqlite3").is_file():
            self.store = None
            return (), False, ""
        # 초기화 시의 쓰기 잠금은 한 번만 잡는다. 조회마다 읽기 연결은 따로 연다.
        if self.store is None:
            self.store = WorkflowQueue(self.root, recover_groups=False)
        queue = self.store
        rows = queue.dashboard_entries(on_group_error=warnings.add)
        if any(row.status == "running" for row in rows) and not self.job.occupied:
            # 다른 프로세스가 실행권을 갖고 있으면 기록에 손대지 않는다.
            try:
                queue.recover_running()
            except (FileExistsError, BlockingIOError):
                pass
            else:
                rows = queue.dashboard_entries(on_group_error=warnings.add)
        return rows, queue.pending_outcome() is not None, " / ".join(sorted(warnings))

    async def poll(self):
        if (
            self.is_current()
            and self.is_visible()
            and not self.loading
            and (self.entries or (self.root / "queue.sqlite3").is_file())
        ):
            await self.refresh()

    def update(self):
        self.start.set_enabled(
            self.available
            and not self.job.occupied
            and self.running is None
            and (self.unreported or any(row.status == "queued" for row in self.entries))
        )

    async def refresh(self) -> bool:
        self.revision += 1
        revision = self.revision
        self.loading = True
        try:
            snapshot = await run.io_bound(self.read)
            if revision != self.revision or self.rows.is_deleted or snapshot is None:
                return False
            entries, self.unreported, warning = snapshot
            self.recovery_note.set_text(warning)
            if not self.available or entries != self.entries:
                self.available = True
                self.entries = entries
                self.render()
            return True
        except ERRORS as exc:
            if revision == self.revision and not self.rows.is_deleted:
                self.available = False
                self.summary.set_text(
                    "대기열 확인 실패 · " + queue_error_message(exc)
                )
            return False
        finally:
            if revision == self.revision:
                self.loading = False
                if not self.rows.is_deleted:
                    self.update()

    def render(self):
        queued = [row for row in self.entries if row.status == "queued"]
        current = next((row for row in self.entries if row.status == "running"), None)
        self.active = {
            row.workflow_id
            for row in self.entries
            if row.status in ("queued", "running")
        }
        seoul = sum(row.region == "seoul" for row in queued)
        text = f"대기 {len(queued)}개 · 서울 {seoul} · 대전 {len(queued) - seoul}"
        if current:
            text += f"  /  실행 중 · {REGION_LABELS[current.region]} {current.title}"
        self.summary.set_text(text)
        self.rows.clear()
        with self.rows:
            for entry in self.entries:
                with ui.row().classes(
                    "w-full gap-1 items-center border-b border-slate-200 py-1"
                ):
                    with ui.column().classes("gap-0 flex-1 min-w-0"):
                        ui.label(f"{entry.id} · {entry.title}").classes(
                            "font-medium break-all"
                        )
                        ui.label(
                            f"{REGION_LABELS[entry.region]} · {STATUS[entry.status]} · {entry.algorithm}"
                        ).classes("subtle")
                    if entry.region == self.region:
                        ui.button(
                            icon="list_alt",
                            on_click=partial(self.select_record, entry.workflow_id),
                        ).props('flat round dense aria-label="실행 기록 보기"').tooltip(
                            "실행 기록 보기"
                        )
                    if entry.status == "queued":
                        ui.button(
                            "취소", on_click=partial(self.cancel, entry.id)
                        ).props("flat dense").mark(f"workflow-cancel-{entry.id}")
        running = current.workflow_id if current else None
        if current and current.region == self.region and self.running != running:
            self.select_record(running)
        self.running = running

    async def cancel(self, entry_id):
        if not self.is_current():
            return
        try:
            cancelled = await run.io_bound(
                lambda: WorkflowQueue(self.root, recover_groups=False).cancel(entry_id)
            )
            text = (
                f"대기 {entry_id}번 취소 완료"
                if cancelled
                else "이미 실행됐거나 취소된 작업입니다."
            )
        except ERRORS as exc:
            text = "취소 실패 · " + queue_error_message(exc)
        if not self.note.is_deleted:
            self.note.set_text(text)
            await self.refresh()

    async def _shown(self, text: str) -> bool:
        # set_text는 전송 예약만 한다. 닫힌 탭이나 응답이 없는 탭은 확인 처리하지 않는다.
        if self.note.is_deleted:
            return False
        try:
            return await self.note.client.run_javascript(
                f"return getHtmlElement({self.note.id})?.textContent === {json.dumps(text)}",
                timeout=3,
            ) is True
        except TimeoutError:
            return False

    async def execute(self):
        self.start.disable()
        self.note.set_text("대기열을 순서대로 실행하고 있습니다.")
        fail_fast = self.fail_fast.value
        try:
            warnings = set()
            result = await run.io_bound(
                lambda: run_queue(
                    WorkflowQueue(self.root, recover_groups=False),
                    stop_on_error=fail_fast, defer_ack=True, on_group_error=warnings.add,
                )
            )
            if result is None:
                return False
            text = f"{result.summary} · 완료 {result.completed}개 · 실패 {result.failed}개"
            if warnings:
                text += " · " + " / ".join(sorted(warnings))
            completed = result.completed > 0
            if self.note.is_deleted:
                return completed
            self.note.set_text(text)
            refreshed = await self.refresh()
            if result.pending and refreshed and await self._shown(text):
                await run.io_bound(
                    lambda: WorkflowQueue(self.root, recover_groups=False).acknowledge(result.pending)
                )
                await self.refresh()
            return completed
        except ERRORS as exc:
            text = "대기열 실행 실패 · " + queue_error_message(exc)
            completed = False
        if not self.note.is_deleted:
            self.note.set_text(text)
            await self.refresh()
        return completed
