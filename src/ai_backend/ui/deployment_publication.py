"""지역별 S3 게시 및 승인된 판본 전환 화면."""

import asyncio
import os
from datetime import datetime

from nicegui import run, ui

from ai_backend.inference.s3_deployment import connect_deployment

from .workspace_elements import empty_state, workspace_heading


def publication_panel(region, selected_package):
    bucket = os.environ.get("MODUTA_DEPLOY_BUCKET", "").strip()
    pointer = None
    busy = False

    async def query():
        nonlocal pointer
        if busy:
            return
        set_busy(True)

        def read():
            with connect_deployment(bucket) as service:
                return service.read_pointer(region), service.archived_versions(region)

        try:
            pointer, versions = await run.io_bound(read)
            prior.set_options([v for v in versions if v != pointer.version], value=None)
            current.set_text(f"현재 활성 판본 {pointer.version or '없음'}")
            status.set_text("저장된 배포 패키지를 골라 S3에 게시할 수 있어요.")
        except Exception as exc:  # noqa: BLE001 - 클라이언트 설정과 통신 실패를 표시한다.
            pointer = None
            current.set_text("현재 활성 판본 확인 실패")
            status.set_text(f"S3 조회 실패 · {exc}")
        finally:
            set_busy(False)

    def set_busy(value):
        nonlocal busy
        busy = value
        for button in (
            query_button,
            upload_button,
            activate_button,
            rollback_button,
            recovery_button,
        ):
            button.set_enabled(not value)
        progress.set_visibility(value)

    async def upload():
        folder = selected_package()
        if busy or folder is None:
            if folder is None:
                ui.notify("위에서 게시할 패키지를 고르세요.", type="warning")
            return
        set_busy(True)
        progress.props(remove="indeterminate")
        progress.set_value(0)
        status.set_text(f"{folder.name} 패키지를 게시하고 있어요.")
        loop = asyncio.get_running_loop()

        def write():
            with connect_deployment(bucket) as service:
                return service.upload(
                    folder,
                    progress=lambda count, total: loop.call_soon_threadsafe(
                        progress.set_value,
                        count / total,
                    ),
                )

        try:
            result = await run.io_bound(write)
            status.set_text(
                f"{result.manifest.version} 게시 완료 · 신규 {result.created}개"
                f" · 동일 파일 재사용 {result.reused}개"
            )
        except Exception as exc:  # noqa: BLE001 - 같은 판본의 재시도 가능 상태를 표시한다.
            status.set_text(f"패키지 게시 실패 · {exc}")
        finally:
            set_busy(False)

    async def change(expected, target, *, rollback, recovery):
        nonlocal pointer
        if busy:
            return
        set_busy(True)
        progress.props(add="indeterminate")
        status.set_text("현재 회차에 사용할 수 있는 판본인지 확인하고 있어요.")

        def apply():
            from ai_backend.api.independent import KST, active_slot

            slot = active_slot(datetime.now(KST))
            with connect_deployment(bucket) as service:
                if rollback:
                    return service.rollback(target, expected, slot)
                if recovery:
                    return service.activate(target, expected, slot, recovery=True)
                return service.activate(target, expected, slot)

        try:
            version = await run.io_bound(apply)
            status.set_text(f"활성 포인터 변경 완료 · {version}")
            current.set_text(f"현재 활성 판본 {version}")
        except Exception as exc:  # noqa: BLE001 - 검증이나 포인터 경합의 실패 원인을 표시한다.
            current.set_text("현재 활성 판본 확인 필요 · S3 상태 조회")
            status.set_text(f"운영 판본 변경 실패 · {exc}")
        finally:
            pointer = None
            prior.set_options([], value=None)
            set_busy(False)

    def confirm(*, rollback=False, recovery=False):
        if busy:
            return
        if pointer is None:
            ui.notify("S3 상태를 조회해 현재 활성 판본을 확인하세요.", type="warning")
            return
        expected = pointer
        target = prior.value if rollback else selected_package()
        if target is None:
            ui.notify("전환할 판본을 선택하세요.", type="warning")
            return
        version = target if rollback else target.name
        action = "이전 판본으로 복원" if rollback else "운영 판본 전환"
        if recovery:
            action = "손상 판본 복구"

        async def proceed():
            dialog.close()
            await change(expected, target, rollback=rollback, recovery=recovery)

        with ui.dialog() as dialog, ui.card().classes("dashboard-card"):
            ui.label(action).classes("text-lg font-semibold")
            ui.label(f"{bucket} · {region}").classes("subtle")
            ui.label(f"{expected.version or '활성 판본 없음'} → {version}")
            ui.label("다음 추론 회차에서 사용할 운영 판본을 변경합니다.").classes(
                "subtle"
            )
            if recovery:
                ui.label(
                    "현재 판본을 읽을 수 없을 때만 사용합니다. 현재 판본과 제공 범위를 "
                    "비교할 수 없으므로 운영 대여소와 후보를 확인한 뒤 진행하세요."
                ).classes("text-warning")
            with ui.row().classes("justify-end w-full"):
                ui.button("취소", on_click=dialog.close).props("flat")
                ui.button(action, on_click=proceed).mark("deployment-confirm").props(
                    "unelevated"
                )
        dialog.on("hide", dialog.delete)
        dialog.open()

    with ui.element("section").classes("dashboard-card"):
        workspace_heading("S3 게시 및 운영 전환", "cloud_upload")
        if not bucket:
            empty_state(
                "S3 게시를 사용하려면 MODUTA_DEPLOY_BUCKET을 설정하세요.", "cloud_off"
            )
            return
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(bucket).classes("subtle break-all")
            query_button = ui.button("S3 상태 조회", icon="sync", on_click=query).props(
                "flat"
            )
        current = ui.label("현재 활성 판본 조회 전").classes("font-medium")
        with ui.row().classes("items-center"):
            upload_button = ui.button(
                "선택 패키지 게시", icon="cloud_upload", on_click=upload
            )
            activate_button = ui.button(
                "운영 판본 전환",
                icon="swap_horiz",
                on_click=lambda: confirm(),
            ).props("outline")
            recovery_button = ui.button(
                "손상 판본 복구",
                icon="healing",
                on_click=lambda: confirm(recovery=True),
            ).props("outline")
        with ui.row().classes("w-full items-center"):
            prior = (
                ui.select([], label="이전 활성 판본", with_input=True)
                .props("outlined dense")
                .classes("min-w-44 flex-1")
            )
            rollback_button = ui.button(
                "이전 판본 복원",
                icon="restore",
                on_click=lambda: confirm(rollback=True),
            ).props("outline")
        progress = ui.linear_progress(value=0)
        progress.set_visibility(False)
        status = ui.label(
            "게시할 판본은 위의 저장된 배포 패키지에서 선택하세요."
        ).classes("subtle break-words")
