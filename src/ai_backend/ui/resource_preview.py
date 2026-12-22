"""브라우저 입력이 바뀌면 이전 조회 결과를 폐기하고 마지막 요청만 표시한다."""

from nicegui import run, ui

from ai_backend.training.resource_estimate import EstimateInput, resource_summary


class ResourcePreview:
    def __init__(self, marker: str):
        self.inputs = None
        self.revision = 0
        with ui.column().classes("w-full gap-1") as self.panel:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("학습 전 예상 메모리").classes("font-semibold")
                ui.button(icon="refresh", on_click=self.refresh).props(
                    "flat dense round"
                ).tooltip("예상 메모리와 가용 자원 다시 계산").mark(marker + "-refresh")
            self.text = (
                ui.label()
                .classes("text-sm whitespace-pre-line break-words")
                .props('role="status" aria-live="polite"')
                .mark(marker)
            )
        self.panel.set_visibility(False)

    def select(self, inputs: EstimateInput | None):
        if inputs == self.inputs:
            return
        self.inputs = inputs
        self.refresh()

    def refresh(self):
        self.revision += 1
        inputs, revision = self.inputs, self.revision
        self.panel.set_visibility(inputs is not None)
        self.text.set_text("")
        if inputs is None:
            return
        self.text.set_text("학습 입력 규모 확인 중…")

        async def calculate():
            if revision != self.revision or self.panel.is_deleted:
                return
            summary = await run.io_bound(resource_summary, inputs)
            if revision == self.revision and not self.panel.is_deleted and summary:
                self.text.set_text(summary)
                self.text.classes(
                    remove="text-amber-800",
                    add="text-amber-800"
                    if "위험" in summary or "주의" in summary
                    else "",
                )

        # 월을 여러 번 연속 선택할 때 Drive에 중복 조회를 보내지 않는다.
        with self.panel:
            ui.timer(0.4, calculate, once=True)
