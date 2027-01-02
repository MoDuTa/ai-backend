"""공유 날짜표의 월별 역할과 실제 정책 학습일을 보여준다."""

from calendar import Calendar
from collections.abc import Callable
from pathlib import Path

from nicegui import run, ui

from ai_backend.rebalancing.date_split import (
    DateRole,
    DateSplit,
    SplitDay,
    registered_versions,
)
from ai_backend.rebalancing.date_split_sharing import verify_registered_split
from ai_backend.rebalancing.regions import supported

LABELS = {
    DateRole.TRAIN: "학습일",
    DateRole.VALIDATION: "검증일",
    DateRole.TEST: "시험일",
    DateRole.EXCLUDED: "제외일",
}
COLORS = {
    DateRole.TRAIN: "bg-emerald-50 text-emerald-800",
    DateRole.VALIDATION: "bg-amber-50 text-amber-900",
    DateRole.TEST: "bg-sky-50 text-sky-800",
    DateRole.EXCLUDED: "bg-slate-100 text-slate-800",
}


def _month(row: SplitDay) -> str:
    return row.day.strftime("%Y-%m")


def _preview(drive, region, version):
    split = verify_registered_split(drive, region, version)
    if not split.calendar:
        return split, split.days
    from ai_backend.rebalancing.evaluation.periods import operating_conflicts

    conflicts = operating_conflicts(split, split.dates(DateRole.TRAIN), DateRole.TRAIN)
    # 실제 사용 이력은 공유 날짜표의 내용 식별자를 변경하지 않는다.
    rows = tuple(
        SplitDay(row.day, DateRole.EXCLUDED, conflicts[row.day])
        if row.day in conflicts
        else row
        for row in split.days
    )
    return split, rows


class LearningCalendar:
    def __init__(
        self,
        get_drive: Callable[[], Path | None],
        get_region: Callable[[], str],
    ):
        self.get_drive = get_drive
        self.get_region = get_region
        self.split: DateSplit | None = None
        self.scope: tuple[str, Path | None, str] | None = None
        self.revision = 0
        self.drafts: dict[str, tuple[str, str, str]] = {}
        self.on_change: Callable[[], None] = lambda: None
        self._updating = False
        self._controls_enabled = True
        self._rows: tuple[SplitDay, ...] = ()
        self._available: tuple[SplitDay, ...] = ()
        self._months: dict[str, str] = {}
        self._rendered_month: tuple[str, str] | None = None
        self._rendered_range: tuple[str, str, str] | None = None
        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label("학습 날짜표").classes("font-semibold")
                self.reload = ui.button(
                    "날짜표 새로고침",
                    icon="refresh",
                    on_click=self.reload_split,
                ).props("flat dense no-caps")
            self.version = ui.select(
                ["v001"], value="v001", label="날짜표 판본", on_change=self.reload_split
            ).mark("rl-split-version")
            with ui.row().classes("w-full gap-2"):
                self.first = self._month_field("학습 시작 월", "rl-first-month")
                self.last = self._month_field("학습 종료 월", "rl-last-month")
                self.preview = self._month_field("달력 표시 월", "rl-preview-month")
            self.note = ui.label().classes("subtle break-words").props('role="status"')
            self.grid = ui.element("div").classes("grid grid-cols-7 gap-1 w-full")
            self.summary = ui.label().classes("font-medium")
            with ui.expansion("건너뛴 날짜와 사유", icon="event_busy").classes(
                "w-full"
            ) as self.skipped:
                self.skipped_rows = ui.column().classes("w-full gap-2")
        self._clear_view()

    def _month_field(self, label: str, marker: str):
        return (
            ui.select({}, label=label, on_change=self.change_months)
            .props("outlined dense")
            .classes("flex-1 min-w-[120px]")
            .mark(marker)
        )

    def _current_scope(self) -> tuple[str, Path | None, str]:
        region = self.get_region()
        return (
            region,
            self.get_drive(),
            self.version.value if region == "daejeon" else "v001",
        )

    def set_enabled(self, enabled: bool) -> None:
        self._controls_enabled = enabled
        self.version.set_enabled(enabled)
        self.reload.set_enabled(enabled and bool(self.get_drive()))
        for field in (self.first, self.last, self.preview):
            field.set_enabled(enabled and self.split is not None)

    @property
    def can_train(self) -> bool:
        return (
            self.split is not None
            and self.scope == self._current_scope()
            and any(row.role == DateRole.TRAIN for row in self._rows)
        )

    def selection(self) -> tuple[DateSplit, tuple[SplitDay, ...]]:
        if self.split is None or not self.can_train:
            raise ValueError("공유 날짜표에서 학습할 수 있는 월을 선택하세요.")
        return self.split, self._rows

    def _clear_view(self) -> None:
        self._rows = ()
        self._months = {}
        self._rendered_month = self._rendered_range = None
        self._updating = True
        for field in (self.first, self.last, self.preview):
            field.set_options({}, value=None)
        self.preview.set_visibility(False)
        self._updating = False
        self.summary.set_text("")
        self.grid.clear()
        self.skipped_rows.clear()
        self.skipped.set_visibility(False)
        self.set_enabled(self._controls_enabled)

    async def reload_split(self) -> None:
        await self.refresh(force=True)

    async def refresh(self, *, force: bool = False) -> None:
        scope = self._current_scope()
        if self.scope == scope and not force:
            return
        self.scope = scope
        self.revision += 1
        current = self.revision
        region, drive, version = scope
        versions = list(registered_versions(region)) if supported(region) else ["v001"]
        self.version.set_visibility(len(versions) > 1)
        if region == "daejeon" and self.version.options != versions:
            self.version.set_options(versions, value=version)
        self.split = None
        self._clear_view()
        self.on_change()
        if not drive or not supported(region):
            self.note.set_text("공유 Drive를 연결하면 날짜표가 표시됩니다.")
            return
        self.note.set_text("공유 날짜표 확인 중…")
        try:
            preview = await run.io_bound(_preview, drive, region, version)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if current == self.revision and scope == self._current_scope():
                self.note.set_text(f"날짜표를 읽을 수 없습니다. {exc}")
            return
        if (
            preview is None
            or current != self.revision
            or scope != self._current_scope()
        ):
            return
        split, self._available = preview
        self.split = split
        self._months = {
            _month(row): f"{row.day.year}년 {row.day.month}월" for row in split.days
        }
        default = next(
            (_month(row) for row in self._available if row.role == DateRole.TRAIN),
            next(iter(self._months)),
        )
        first, last, preview = self.drafts.get(region, (default, default, default))
        self._updating = True
        self.first.set_options(
            self._months, value=first if first in self._months else default
        )
        self.last.set_options(
            self._months, value=last if last in self._months else self.first.value
        )
        self.preview.set_options(
            self._months, value=preview if preview in self._months else self.first.value
        )
        self._updating = False
        self.set_enabled(self._controls_enabled)
        self.note.set_text(f"공유 날짜표 {split.version}")
        self.change_months()

    def change_months(self, _=None) -> None:
        if self._updating or self.split is None or self.first.value not in self._months:
            return
        first = self.first.value
        ends = {key: label for key, label in self._months.items() if key >= first}
        last = self.last.value if self.last.value in ends else first
        previews = {key: label for key, label in ends.items() if key <= last}
        month = self.preview.value if self.preview.value in previews else first
        self._updating = True
        if self.last.options != ends or self.last.value != last:
            self.last.set_options(ends, value=last)
        if self.preview.options != previews or self.preview.value != month:
            self.preview.set_options(previews, value=month)
        self.preview.set_visibility(len(previews) > 1)
        self._updating = False
        self.drafts[self.split.region] = (first, last, month)

        if self._rendered_range != (self.split.region, first, last):
            self._rendered_range = (self.split.region, first, last)
            self._rows = tuple(
                row for row in self._available if _month(row) in previews
            )
            self._render_summary()
        if self._rendered_month != (self.split.region, month):
            self._rendered_month = (self.split.region, month)
            self._render_calendar(month)
        self.on_change()

    def _render_summary(self) -> None:
        groups = {
            role: [row for row in self._rows if row.role == role] for role in DateRole
        }
        train = len(groups.pop(DateRole.TRAIN))
        skipped = len(self._rows) - train
        self.summary.set_text(
            f"학습 {train}일 · 건너뜀 {skipped}일 · "
            + " · ".join(
                f"{LABELS[role]} {len(rows)}일" for role, rows in groups.items()
            )
        )
        self.skipped.set_visibility(bool(skipped))
        self.skipped_rows.clear()
        with self.skipped_rows:
            for role, rows in groups.items():
                if not rows:
                    continue
                ui.label(f"{LABELS[role]} · {len(rows)}일").classes("font-medium")
                with ui.row().classes("w-full gap-1"):
                    for row in rows:
                        reason = (
                            f" · {row.exclusion_reason}" if row.exclusion_reason else ""
                        )
                        ui.label(f"{row.day}{reason}").classes(
                            f"text-xs px-2 py-1 rounded {COLORS[role]}"
                        )

    def _render_calendar(self, month: str) -> None:
        year, number = map(int, month.split("-"))
        rows = {row.day.day: row for row in self._rows if _month(row) == month}
        self.grid.clear()
        with self.grid:
            for heading in "월화수목금토일":
                ui.label(heading).classes("text-center text-xs subtle")
            for week in Calendar().monthdayscalendar(year, number):
                for number in week:
                    row = rows.get(number)
                    if row is None:
                        ui.element("div")
                        continue
                    color = COLORS[row.role]
                    with (
                        ui.element("div")
                        .classes(f"{color} rounded px-1 py-1 text-center min-w-0")
                        .mark(f"rl-date-{row.day}")
                    ):
                        ui.label(str(number)).classes("block text-sm font-semibold")
                        ui.label(LABELS[row.role]).classes(
                            "block text-[10px] sm:text-xs"
                        )
                        if row.exclusion_reason:
                            ui.tooltip(row.exclusion_reason)
