"""공유 데이터의 등록 정보와 실제 파일을 구분한다."""

import json

from nicegui import ui

from ai_backend.drive import platform_catalog as catalog
from ai_backend.drive.auth import DriveError


def data_panel(io):
    state = {}
    selection = 0
    refresh_id = 0

    def invalidate():
        nonlocal selection
        selection += 1
        return selection

    async def explore(relative=""):
        ticket = invalidate()
        area = region.value
        try:
            folders, paths = await io(catalog.browse, area, relative)
            if ticket != selection or area != region.value:
                return
            source.set_value(None)
            state["folder"] = relative
            directory.set_options(folders, value=next(iter(folders), None))
            current.set_text(relative or "지역 폴더 선택")
            files.set_options(paths, value=[])
            found.set_text(f"하위 폴더 {len(folders)}개 · 파일 {len(paths)}개")
        except (DriveError, ValueError) as exc:
            if ticket == selection and area == region.value:
                found.set_text(str(exc))

    async def refresh():
        nonlocal refresh_id
        refresh_id += 1
        request = refresh_id
        area = region.value
        directory.set_options([], value=None)
        current.set_text("")
        source.set_options({}, value=None)
        labels.set_options({}, value=[])
        files.set_options([], value=[])
        describe()
        ticket = invalidate()
        status.set_text("Drive 등록 정보 확인 중…")
        try:
            tables, groups = await io(catalog.sources, area)
            if request != refresh_id or region.value != area:
                return
            state.update(tables=tables)
            source.set_options(
                {k: f"{v.kind} · {v.name}" for k, v in tables.items()},
                value=next(iter(tables), None) if ticket == selection else None,
            )
            labels.set_options(groups, value=[])
            status.set_text(f"등록 표 {len(tables)}개 · 피처 묶음 {len(groups)}개")
        except (DriveError, ValueError) as exc:
            if request == refresh_id and region.value == area:
                status.set_text(str(exc))

    def describe():
        invalidate()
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
        ticket = invalidate()
        found.set_text("Drive 파일 조회 중…")
        try:
            names = await io(catalog.files, area, state["tables"][key])
            if ticket != selection or (area, key) != (region.value, source.value):
                return
            files.set_options(names, value=[])
            found.set_text(f"{len(names):,}개 파일")
        except (DriveError, ValueError) as exc:
            if ticket == selection and area == region.value:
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
            with ui.expansion("미등록 파일 포함 · 폴더 탐색", icon="folder").classes(
                "w-full"
            ):
                current = ui.label().classes("remote-small")
                directory = ui.select(
                    [], label="하위 폴더", with_input=True, on_change=invalidate
                ).props("outlined dense")
                with ui.row():
                    ui.button("처음", on_click=lambda: explore()).props("flat")
                    ui.button(
                        "열기", on_click=lambda: explore(directory.value or "")
                    ).props("outline")
            found = ui.label().classes("remote-small")
            files = ui.select(
                [],
                multiple=True,
                with_input=True,
                label="대상 파일",
                on_change=invalidate,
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


def split_values(text):
    return tuple(x.strip() for x in text.split(",") if x.strip())


def months_field(label):
    from datetime import date

    return (
        ui.select(
            [
                f"{y}-{m:02d}"
                for y in range(2022, date.today().year + 2)
                for m in range(1, 13)
            ],
            label=label,
            multiple=True,
            with_input=True,
        )
        .props("outlined use-chips clearable")
        .classes("w-full")
    )


def generation(actions, region, labels, files, file_actions, build_actions):
    from ai_backend.drive.job_schema import Build, Register

    with build_actions:
        months = months_field("생성 월 · 복수 선택")
        ui.label(
            "서울만 생성 지원 · PC에서 품질 검사 후 공유합니다. 완료 후 학습 탭에서 목록을 갱신하세요."
        ).classes("remote-small")

        def make():
            if region.value != "seoul":
                raise ValueError("대전은 현재 목록 조회와 피처 등록을 지원합니다.")
            return Build(
                months=tuple(sorted(months.value or [])),
                features=tuple(labels.value or []),
            )

        actions.button("월별 학습셋 생성", make)
    with file_actions, ui.expansion("사용자 피처 만들기", icon="add").classes("w-full"):
        ui.label(
            "선택한 표 또는 추가 상대 경로를 사용합니다. 여러 열은 쉼표로 구분하세요."
        ).classes("remote-small")
        extra = ui.textarea(
            "추가 CSV·Parquet 경로 · 한 줄에 하나", placeholder="processed/…"
        ).classes("w-full")
        label = ui.input("피처 이름")
        scope = ui.select(
            {"station": "대여소", "grid": "기상 격자", "common": "지역 공통"},
            value="station",
            label="결합 대상",
        )
        keys = ui.input("키 열 · 공통은 비워 두세요", value="station_no")
        available = ui.input("실제 사용 가능 시각 열")
        values = ui.input("수치 열")
        age = ui.number("최대 유지 시간(분)", value=60, min=1, precision=0)

        def recipe():
            paths = set(files.value or []) | {
                x.strip() for x in extra.value.splitlines() if x.strip()
            }
            return Register(
                region=region.value,
                label=label.value.strip(),
                files=tuple(sorted(paths)),
                scope=scope.value,
                keys=split_values(keys.value),
                available_column=available.value.strip(),
                values=split_values(values.value),
                max_age_minutes=int(age.value or 0),
            )

        actions.button("사용자 피처 등록", recipe)


def monthly_panel(actions):
    list_id = 0
    detail_id = 0

    def clear_detail():
        nonlocal detail_id
        detail_id += 1
        data.clear()
        detail_error.set_text("")
        return detail_id

    async def refresh():
        nonlocal list_id
        list_id += 1
        ticket = list_id
        clear_detail()
        selection.set_options({}, value=None)
        info.set_text("공유 학습셋 확인 중…")
        try:
            options = await actions.io(actions.service.datasets)
            if ticket != list_id:
                return
            entries = {
                f"{key}/{month}": f"{month} · {key}"
                for key, months in options.items()
                for month in reversed(months)
            }
            selection.set_options(entries, value=next(iter(entries), None))
            info.set_text(f"공유 학습셋 {len(entries)}개")
        except DriveError as exc:
            if ticket == list_id:
                info.set_text(str(exc))

    async def display():
        key = selection.value
        if not key:
            return
        # A → B → A로 돌아오거나 같은 월을 재조회해도 마지막 응답만 표시한다.
        ticket = clear_detail()
        try:
            result = await actions.io(catalog.dataset_detail, *key.split("/"))
        except (ValueError, DriveError) as exc:
            if ticket == detail_id and key == selection.value:
                detail_error.set_text(str(exc))
            return
        if ticket != detail_id or key != selection.value:
            return
        with data:
            ui.code(
                json.dumps(result, indent=2, ensure_ascii=False),
                language="json",
            ).classes("w-full")

    with ui.element("section").classes("remote-card w-full"):
        ui.label("공유 월별 학습셋 · 서울").classes("text-lg font-bold")
        ui.button("공유 학습셋 조회", icon="refresh", on_click=refresh).props("outline")
        info = ui.label().classes("remote-small")
        selection = ui.select(
            {}, with_input=True, label="월 · 피처 조합", on_change=clear_detail
        ).props("outlined dense")
        ui.button("생성 정보와 품질 검사 보기", on_click=display)
        detail_error = ui.label().classes("text-negative text-sm")
        data = ui.column().classes("w-full")
