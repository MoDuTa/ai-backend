"""Build a feature recipe from the tables selected in a data catalog entry."""

from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath

import duckdb
from nicegui import run, ui

from ai_backend.features.custom_features import (
    CustomFeature,
    register_custom_feature,
    shared_columns,
    source_format,
)
from ai_backend.features.regions import REGION_LABELS, is_regional_source
from ai_backend.features.sharing_policy import restricted_file
from ai_backend.storage.filesystem import FileStore


def _checked_columns(root: Path, region: str, paths: tuple[Path, ...]) -> tuple[str, ...]:
    """목록 캐시가 만들어진 후 폴더 연결이나 파일이 바뀌었을 수 있다."""
    store = FileStore(root)
    for path in paths:
        checked = store.checked(path)
        relative = PurePosixPath(*checked.relative_to(root).parts)
        if (
            not is_regional_source(relative, region)
            or restricted_file(relative)
            or not source_format(checked)
            or not checked.is_file()
        ):
            raise ValueError("선택한 지역의 원본·정제 파일을 다시 확인하세요.")
    return shared_columns(paths)


def custom_feature_button(
    root: Path,
    region: str,
    files: tuple[Path, ...],
    suggested: Callable[[], str],
    on_registered: Callable[[str], Awaitable[None]],
) -> None:
    choices = {
        str(file): file.relative_to(root).as_posix()
        for file in files
        if source_format(file)
    }
    if not choices:
        ui.label("사용자 피처 등록은 UTF-8 CSV·CSV.GZ와 Parquet을 지원해요.").classes(
            "subtle"
        )
        return

    async def open_form() -> None:
        selected = suggested()
        request = 0
        checked = {}
        with (
            ui.dialog().props("persistent") as dialog,
            ui.card().classes("w-[650px] max-w-full gap-3"),
        ):
            ui.label(f"{REGION_LABELS.get(region, region)} 사용자 피처 만들기").classes(
                "text-lg font-bold"
            )
            name = (
                ui.input("피처 묶음 이름")
                .props("outlined dense maxlength=80")
                .classes("w-full")
            )
            files_field = (
                ui.select(
                    choices,
                    value=[selected if selected in choices else next(iter(choices))],
                    label="사용할 파일",
                    multiple=True,
                )
                .props("outlined dense use-chips")
                .classes("w-full")
            )
            scope = (
                ui.select(
                    {
                        "station": "대여소 번호",
                        "grid": "기상 격자",
                        "common": "전체 대여소 공통",
                    },
                    value="station",
                    label="연결 기준",
                )
                .props("outlined dense")
                .classes("w-full")
            )
            with ui.row().classes("w-full gap-2"):
                station = (
                    ui.select([], label="대여소 번호 열")
                    .props("outlined dense")
                    .classes("flex-1")
                )
                nx = (
                    ui.select([], label="격자 nx 열")
                    .props("outlined dense")
                    .classes("flex-1")
                )
                ny = (
                    ui.select([], label="격자 ny 열")
                    .props("outlined dense")
                    .classes("flex-1")
                )
            clock = (
                ui.select([], label="사용 가능 시각 열")
                .props("outlined dense")
                .classes("w-full")
            )
            ui.label("피처로 사용할 수치 열").classes("font-semibold text-sm")
            values = ui.column().classes("w-full max-h-40 overflow-y-auto gap-0")
            age = ui.number(
                "값의 최대 유지 시간 (분)", value=60, min=1, precision=0
            ).props("outlined dense")
            ui.label("예측 시각까지 실제 이용할 수 있었던 최신 값을 사용해요.").classes(
                "subtle"
            )
            external = ui.checkbox(
                "강화학습용 외부 자료로 등록 · 자전거 이용·재고·정책과 독립된 자료만",
                value=False,
            ).mark("custom-rl-external")
            ui.label(
                "선택하면 학습셋에서도 예측 2분 전까지 확인된 값만 사용합니다. "
                "사용 가능 시각에는 실제 공개·수신 시각을 지정하세요."
            ).classes("subtle")
            feedback = (
                ui.label()
                .props('role="status" aria-live="polite"')
                .classes("text-sm break-words")
            )
            with ui.row().classes("w-full justify-end gap-2"):
                close = ui.button("닫기", on_click=dialog.close).props("flat no-caps")
                save = (
                    ui.button("피처 저장", icon="save")
                    .props("unelevated no-caps")
                    .disable()
                )

        def render_scope() -> None:
            station.set_visibility(scope.value == "station")
            nx.set_visibility(scope.value == "grid")
            ny.set_visibility(scope.value == "grid")

        async def load_columns() -> None:
            nonlocal request
            request += 1
            current = request
            save.disable()
            paths = tuple(
                Path(path) for path in files_field.value or [] if path in choices
            )
            if not paths or len({source_format(path) for path in paths}) != 1:
                feedback.set_text("같은 형식의 파일을 하나 이상 선택하세요.")
                return
            feedback.set_text("공통 열을 읽는 중…")
            try:
                names = list(await run.io_bound(_checked_columns, root, region, paths))
            except (OSError, ValueError, duckdb.Error) as exc:
                if request == current:
                    feedback.set_text(f"파일의 열을 읽을 수 없습니다. {exc}")
                return
            if request != current:
                return
            for field, guess in (
                (station, "station_no"),
                (nx, "nx"),
                (ny, "ny"),
                (clock, "available_at_kst"),
            ):
                previous = field.value if field.value in names else guess
                field.set_options(names, value=previous if previous in names else None)
            previous = {column for column, box in checked.items() if box.value}
            values.clear()
            with values:
                checked.clear()
                checked.update(
                    {
                        column: ui.checkbox(column, value=column in previous).props(
                            "dense"
                        )
                        for column in names
                    }
                )
            feedback.set_text("" if names else "선택한 파일에 공통 열이 없습니다.")
            save.set_enabled(bool(names))

        async def submit() -> None:
            for field in (save, close, files_field):
                field.disable()
            feedback.set_text("피처 정의를 확인하는 중…")
            try:
                keys = {
                    "station": (station.value,),
                    "grid": (nx.value, ny.value),
                    "common": (),
                }[scope.value]
                if not clock.value or any(not key for key in keys):
                    raise ValueError("연결 키와 사용 가능 시각 열을 선택하세요.")
                recipe = CustomFeature(
                    name.value.strip(),
                    tuple(sorted(choices[file] for file in files_field.value)),
                    scope.value,
                    keys,
                    clock.value,
                    tuple(column for column, box in checked.items() if box.value),
                    int(age.value or 0),
                    region=region,
                    rl_external=external.value,
                )
                key = await run.io_bound(register_custom_feature, root, recipe)
            except (OSError, ValueError, duckdb.Error) as exc:
                feedback.set_text(str(exc))
            else:
                dialog.close()
                await on_registered(key)
                ui.notify(f"{recipe.label} 피처를 저장했어요.", type="positive")
            finally:
                for field in (save, close, files_field):
                    field.enable()

        save.on_click(submit)
        files_field.on_value_change(load_columns)
        scope.on_value_change(render_scope)
        render_scope()
        dialog.open()
        await load_columns()

    ui.button("사용자 피처 만들기", icon="add_link", on_click=open_form).props(
        "outline no-caps"
    )
