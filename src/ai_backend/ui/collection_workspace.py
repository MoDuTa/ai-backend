"""Read-only collection monitoring for both cities in the training dashboard."""

import os
import re
from datetime import date, datetime
from pathlib import Path

from nicegui import run, ui

from ai_backend.collection.audit import REGIONS, timestamp
from ai_backend.collection.sources import KST
from ai_backend.collection.status import read_collection_day
from ai_backend.features.regions import REGION_LABELS

KINDS = {
    "inventory": "실시간 재고",
    "weather": "기상 실황·초단기예보",
    "forecast": "단기예보",
    "daily": "일일 수집·점검",
}
STATES = {
    "success": "성공",
    "failure": "실패",
    "skipped": "건너뜀",
    "cancelled": "취소",
}
ACTIONS = "https://github.com/MoDuTa/ai-backend/actions"


def _time(value):
    try:
        return timestamp(value).strftime("%H:%M:%S")
    except (ValueError, TypeError):
        return "—"


def _trigger(record):
    if record.get("event") == "schedule" or record.get("cron_utc"):
        return "자동"
    if record.get("event") == "workflow_dispatch":
        return "수동"
    return "미확인"


def _row(record):
    run_id = str(record.get("run", ""))
    summary = record.get("collection_summary")
    if not isinstance(summary, dict):
        summary = {}
    delay = record.get("start_delay_seconds")
    count = " / ".join(str(summary.get(k, "—")) for k in ("written", "skipped"))
    failed = summary.get("failed")
    scheduled = _time(record.get("scheduled_at"))
    if record.get("scheduled_at_source") == "estimated_from_run_created_at":
        scheduled += " (추정)"
    return {
        "run": run_id,
        "kind": KINDS[record["kind"]],
        "trigger": _trigger(record),
        "scheduled": scheduled,
        "start": _time(record.get("started_at")),
        "end": _time(record.get("finished_at")),
        "delay": f"{delay:.0f}초" if isinstance(delay, (float, int)) else "—",
        "audit": STATES.get(record.get("inventory_audit"), "—"),
        "collection": STATES.get(record.get("collection"), "미확인"),
        "upload": STATES.get(record.get("upload"), "미확인"),
        "counts": count
        + " / "
        + (str(len(failed)) if isinstance(failed, list) else "—"),
        "url": f"{ACTIONS}/runs/{run_id.split('-')[0]}/attempts/{run_id.split('-')[1]}"
        if re.fullmatch(r"[0-9]+-[0-9]+", run_id)
        else "",
    }


def _coverage_clock(stats, term):
    """Display each hour as six ten-minute cells, in KST order."""
    absent = set(stats.missing)
    hours = []
    ranges = []
    first = last = None
    for hour in range(24):
        cells = []
        for part in range(6):
            index = hour * 6 + part
            label = f"{hour:02}:{part * 10:02}"
            if index >= stats.expected:
                state, description = "future", "예정"
            elif label in absent:
                state, description = "gap", term
            else:
                state, description = "ok", "확보"
            cells.append(
                f'<span class="cs-slot {state}" title="{label} · {description}"></span>'
            )
            if state == "gap":
                if first is None:
                    first = label
                last = label
            elif first is not None:
                ranges.append(first if first == last else f"{first}~{last}")
                first = last = None
        hours.append(
            f'<div class="cs-clock"><small>{hour:02}시</small>{"".join(cells)}</div>'
        )
    if first is not None:
        ranges.append(first if first == last else f"{first}~{last}")
    ui.html('<div class="cs-hours" aria-hidden="true">' + "".join(hours) + "</div>")
    if ranges:
        ui.label(f"{term} 구간 시작 시각 · " + " / ".join(ranges)).classes("cs-range")
    elif stats.expected:
        ui.label("모든 예정 회차를 확보했습니다.").classes("cs-note")
    else:
        ui.label("아직 예정된 회차가 없습니다.").classes("cs-note")


def _history(rows):
    with ui.element("section").classes("cs-panel cs-history"):
        with ui.element("div").classes("cs-heading"):
            ui.html("<h3>실행 이력</h3>")
            if rows:
                details = ui.switch("상세 시각").props("dense")
        if not rows:
            ui.label("조회일에 동기화된 실행 보고서가 없습니다.").classes("cs-note")
            return
        labels = {
            "kind": "수집 항목",
            "trigger": "방식",
            "start": "시작 (KST)",
            "scheduled": "예정",
            "end": "종료",
            "delay": "시작 지연",
            "audit": "일일 점검",
            "collection": "수집",
            "upload": "업로드",
            "counts": "신규 / 기존 / 실패",
            "run": "실행 기록",
        }
        columns = [
            {"name": key, "label": label, "field": key, "align": "left"}
            for key, label in labels.items()
        ]
        compact = [
            c
            for c in columns
            if c["name"] not in {"scheduled", "end", "delay", "audit"}
        ]
        table = ui.table(
            columns=compact, rows=rows, row_key="run", pagination=10
        ).classes("w-full")
        for key in ("collection", "upload"):
            table.add_slot(
                f"body-cell-{key}",
                '<q-td :props="props"><span class="cs-state" :data-state="props.value">{{props.value}}</span></q-td>',
            )
        table.add_slot(
            "body-cell-run",
            '<q-td :props="props"><a v-if="props.row.url" class="cs-link" :href="props.row.url" target="_blank" rel="noopener noreferrer">{{props.value}} ↗</a><span v-else>—</span></q-td>',
        )

        def change_columns(e):
            table.columns = columns if e.value else compact
            table.update()

        details.on_value_change(change_columns)


def collection_workspace():
    ui.add_css(
        Path(__file__).with_name("collection_workspace.css").read_text(encoding="utf-8")
    )
    local_root = Path("data/realtime-drive")
    default_root = os.getenv("MODUTA_REALTIME_ROOT") or (
        str(local_root.resolve()) if local_root.is_dir() else ""
    )
    selected = "seoul"
    snapshot = None
    request = 0

    async def apply_folder():
        settings.close()
        await refresh()

    with ui.dialog() as settings, ui.card().classes("w-full max-w-xl"):
        ui.label("수집 폴더 설정").classes("text-lg font-bold")
        folder = (
            ui.input("MoDuTa-Realtime 폴더", value=default_root)
            .props("outlined")
            .classes("w-full")
        )
        ui.button("적용", on_click=apply_folder)
        folder.on("keydown.enter", apply_folder)

    def choose(region):
        nonlocal selected
        selected = region
        results.refresh()

    @ui.refreshable
    def results():
        if snapshot is None:
            return
        term = "미확인" if snapshot.inventory_source == "오늘 동기화된 파일" else "누락"
        rows = [_row(r) for r in snapshot.runs]
        with ui.element("div").classes("cs-grid"):
            with ui.element("section").classes("cs-panel"):
                with ui.element("div").classes("cs-heading"):
                    ui.html("<h3>지역별 재고 수집</h3>")
                    ui.label(snapshot.inventory_source).classes("cs-note")
                with ui.element("div").classes("cs-cities"):
                    for region in REGIONS:
                        city = REGION_LABELS[region]
                        stats = snapshot.inventory.get(region)
                        active = region == selected
                        with (
                            ui.button(color=None, on_click=lambda r=region: choose(r))
                            .props(
                                f'flat no-caps aria-label="{city} 재고 시간대" aria-pressed="{str(active).lower()}"'
                            )
                            .classes("cs-city")
                            .mark(f"inventory-{region}")
                        ):
                            with ui.element("div").classes("cs-cardhead"):
                                ui.label(city).classes("cs-cityname")
                                ui.icon(
                                    "radio_button_checked"
                                    if active
                                    else "radio_button_unchecked",
                                    size="17px",
                                )
                            if stats:
                                with ui.element("div").classes("cs-metric"):
                                    ui.label(
                                        str(stats.expected - len(stats.missing))
                                    ).classes("cs-value")
                                    ui.label(f"/ {stats.expected}회 확보").classes(
                                        "cs-denom"
                                    )
                                ui.label(
                                    f"마지막 확보 구간 {stats.last_slot or '—'}"
                                ).classes("cs-note")
                            else:
                                ui.label("확보 회차 미확인").classes("cs-note")
                stats = snapshot.inventory.get(selected)
                with ui.element("div").classes("cs-detail"):
                    with ui.element("div").classes("cs-footer"):
                        ui.label(
                            f"{REGION_LABELS[selected]} 재고 · {term} 시간대"
                        ).classes("cs-detail-title")
                        if stats:
                            ui.html(
                                f'<span class="cs-note"><i class="cs-key ok"></i>확보 <i class="cs-key gap"></i>{term} <i class="cs-key future"></i>예정</span>'
                            )
                    if stats is not None:
                        _coverage_clock(stats, term)
                    else:
                        ui.label("해당 날짜의 점검 결과를 확인할 수 없습니다.").classes(
                            "cs-note"
                        )
            with ui.element("section").classes("cs-panel"):
                with ui.element("div").classes("cs-heading"):
                    ui.html("<h3>최근 자동 실행</h3>")
                    ui.link(
                        "GitHub Actions ↗",
                        f"{ACTIONS}/workflows/collect-realtime.yml",
                        new_tab=True,
                    ).classes("cs-link")
                with ui.element("div").classes("cs-jobs"):
                    for key, icon in zip(
                        KINDS,
                        ("pedal_bike", "cloud", "wb_sunny", "event_available"),
                        strict=True,
                    ):
                        auto = next(
                            (
                                r
                                for r in rows
                                if r["kind"] == KINDS[key] and r["trigger"] == "자동"
                            ),
                            None,
                        )
                        with ui.element("div").classes("cs-auto"):
                            ui.icon(icon)
                            with ui.element("div"):
                                ui.label(KINDS[key]).classes("font-semibold")
                                ui.label(
                                    f"{auto['start']} · 수집 {auto['collection']} · 업로드 {auto['upload']}"
                                    if auto
                                    else "예약 실행 미확인"
                                ).classes("cs-note")
        _history(rows)
        if snapshot.unreadable:
            ui.label(
                f"읽을 수 없는 보고서 {snapshot.unreadable}개 · Drive 동기화 후 새로고침하세요."
            )

    with ui.element("main").classes("collection-shell"):
        with ui.element("div").classes("cs-header"):
            with ui.element("div"):
                ui.html("<h2>자동 수집 현황</h2>")
                message = (
                    ui.label("서울 · 대전").props("role=status").classes("cs-note")
                )
            with ui.element("div").classes("cs-tools"):
                day = ui.input(
                    "조회 날짜 (KST)", value=str(datetime.now(KST).date())
                ).props("type=date outlined dense")
                ui.button("새로고침", icon="refresh", on_click=lambda: refresh()).props(
                    "unelevated no-caps"
                )
                ui.button(icon="folder_open", color=None, on_click=settings.open).props(
                    'outline aria-label="수집 폴더 설정"'
                ).tooltip("수집 폴더 설정")
        results()

    async def refresh():
        nonlocal snapshot, request
        request += 1
        current = request
        snapshot = None
        results.refresh()
        if not (folder.value or "").strip():
            message.set_text("폴더 설정에서 이 PC의 MoDuTa-Realtime 경로를 지정하세요.")
            return
        try:
            selected_date = date.fromisoformat(day.value or "")
        except ValueError:
            message.set_text("조회 날짜를 선택해 주세요.")
            return
        message.set_text("Drive 수집 기록을 읽는 중…")
        try:
            data = await run.io_bound(
                read_collection_day, Path(folder.value.strip()), selected_date
            )
        except (ValueError, OSError) as exc:
            if current == request:
                message.set_text(str(exc))
            return
        if current == request and data is not None:
            snapshot = data
            message.set_text(
                f"{selected_date} · 마지막 조회 {datetime.now(KST):%H:%M:%S} KST"
            )
            results.refresh()

    day.on_value_change(refresh)
    return refresh
