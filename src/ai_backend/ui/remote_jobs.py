"""사용자 세션별 제출과 재전송. 승인된 작업만 같은 ID로 재시도한다."""

from nicegui import ui
from pydantic import ValidationError

from ai_backend.drive.auth import DriveError


class Actions:
    def __init__(self, service, io, worker, email, refresh):
        self.service, self.io, self.worker, self.email, self.refresh = (
            service,
            io,
            worker,
            email,
            refresh,
        )

    def button(self, label, make):
        pending = None

        async def send():
            nonlocal pending
            if not button.enabled:
                return
            if not self.worker.value:
                feedback.set_text("실행 PC를 선택하세요.")
                return
            button.disable()
            try:
                if pending is None:
                    task = make()
                    pending = await self.io(
                        self.service.prepare_task, self.worker.value, self.email, task
                    )
                await self.io(self.service.publish, pending)
                feedback.set_text(
                    f"{pending.worker_id} 등록 완료 · {pending.job_id} · 학습 탭의 작업 이력에서 결과를 확인하세요."
                )
                pending = None
                await self.refresh()
            except ValidationError as exc:
                feedback.set_text("입력값 확인 · " + exc.errors()[0]["msg"])
            except (ValueError, DriveError) as exc:
                feedback.set_text(str(exc))
            finally:
                button.set_text(
                    f"{pending.worker_id} 같은 요청 다시 확인" if pending else label
                )
                button.enable()

        button = ui.button(label, icon="send", on_click=send)
        feedback = ui.label().classes("remote-small")
