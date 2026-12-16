"""공유 데이터의 등록 정보와 실제 파일을 구분한다."""

from nicegui import ui

from ai_backend.drive import platform_catalog as catalog
from ai_backend.drive.auth import DriveError


def data_panel(io):
    state = {}

    async def refresh():
        area = region.value
        source.set_options({}, value=None)
        labels.set_options({}, value=[])
        files.set_options([], value=[])
        status.set_text("Drive 등록 정보 확인 중…")
        try:
            tables, groups = await io(catalog.sources, area)
            if region.value != area:
                return
            state.update(tables=tables)
            source.set_options(
                {k: f"{v.kind} · {v.name}" for k, v in tables.items()},
                value=next(iter(tables), None),
            )
            labels.set_options(groups, value=[])
            status.set_text(f"등록 표 {len(tables)}개 · 피처 묶음 {len(groups)}개")
            describe()
        except (DriveError, ValueError) as exc:
            status.set_text(str(exc))

    def describe():
        table = state.get("tables", {}).get(source.value)
        files.set_options([], value=[])
        detail.set_text(table.describe() if table else "")
        path.set_text(table.pattern if table else "")
        found.set_text("")

    async def load_files():
        key = source.value
        if not key:
            return
        area = region.value
        found.set_text("Drive 파일 조회 중…")
        try:
            names = await io(catalog.files, area, state["tables"][key])
            if (area, key) != (region.value, source.value):
                return
            files.set_options(names, value=[])
            found.set_text(f"{len(names):,}개 파일")
        except (DriveError, ValueError) as exc:
            found.set_text(str(exc))

    with ui.element("div").classes("remote-grid"):
        with ui.element("section").classes("remote-card"):
            ui.label("보유 데이터").classes("text-lg font-bold")
            region = ui.select(
                {"seoul": "서울", "daejeon": "대전"},
                value="seoul",
                label="지역",
                on_change=refresh,
            ).props("outlined dense")
            ui.button("Drive 목록 새로고침", icon="refresh", on_click=refresh).props(
                "outline"
            )
            status = ui.label("목록을 새로고침해 원본과 정제 표를 확인하세요.").classes(
                "remote-small"
            )
            source = ui.select(
                {}, label="등록 데이터", with_input=True, on_change=describe
            ).props("outlined")
            detail = ui.label()
            path = ui.label().classes("remote-small")
            ui.button("수록 파일 조회", icon="folder_open", on_click=load_files).props(
                "flat"
            )
            found = ui.label().classes("remote-small")
            files = ui.select(
                [], multiple=True, with_input=True, label="대상 파일"
            ).props("use-chips outlined clearable")
            file_actions = ui.column().classes("w-full")
        with ui.element("section").classes("remote-card"):
            ui.label("학습 데이터셋 생성").classes("text-lg font-bold")
            labels = ui.select(
                {},
                label="선택 피처 · 기본 피처는 자동 포함",
                multiple=True,
                with_input=True,
            ).props("outlined use-chips clearable")
            build_actions = ui.column().classes("w-full")
    return region, labels, files, file_actions, build_actions
