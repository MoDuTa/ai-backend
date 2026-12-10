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


def collection_workspace():
    local_root = Path("data/realtime-drive")
    default_root = os.getenv("MODUTA_REALTIME_ROOT") or (
        str(local_root.resolve()) if local_root.is_dir() else ""
    )
    selected = "seoul"
    snapshot = None
    request = 0
    ui.label("자동 수집 현황 · 서울·대전 전체").classes("text-xl font-semibold")
    with ui.row().classes("w-full items-end"):
        folder = ui.input("MoDuTa-Realtime 폴더", value=default_root).classes("grow")
        day = ui.input("조회 날짜 (KST)", value=str(datetime.now(KST).date())).props(
            "type=date"
        )
        ui.button("새로고침", icon="refresh", on_click=lambda: refresh())
        ui.link(
            "GitHub Actions", f"{ACTIONS}/workflows/collect-realtime.yml", new_tab=True
        )
    message = ui.label().props("role=status").classes("subtle")

    def choose(region):
        nonlocal selected
        selected = region
        results.refresh()

    @ui.refreshable
    def results():
        if snapshot is None:
            return
        ui.label(snapshot.inventory_source).classes("font-semibold")
        with ui.row().classes("w-full gap-3"):
            for region in REGIONS:
                city = REGION_LABELS[region]
                stats = snapshot.inventory.get(region)
                with (
                    ui.button(on_click=lambda r=region: choose(r))
                    .props(
                        "no-caps " + ("unelevated" if region == selected else "outline")
                    )
                    .classes("grow p-4")
                    .mark(f"inventory-{region}") as card
                ):
                    card.props(
                        f'aria-label="{city} 재고 시간대" aria-pressed="{str(region == selected).lower()}"'
                    )
                    with ui.column().classes("items-start gap-1"):
                        ui.label(f"{city} 재고").classes("font-semibold")
                        if stats:
                            ui.label(
                                f"{stats.expected - len(stats.missing)} / {stats.expected}회 확보"
                            ).classes("text-xl")
                            ui.label(f"마지막 확보 구간 {stats.last_slot or '—'}")
                        else:
                            ui.label("확보 회차 미확인")
        stats = snapshot.inventory.get(selected)
        term = "미확인" if snapshot.inventory_source == "오늘 동기화된 파일" else "누락"
        with ui.column().classes("dashboard-card w-full gap-2"):
            ui.label(f"{REGION_LABELS[selected]} 재고 · {term} 시간대").classes(
                "font-semibold"
            )
            if stats is None:
                ui.label("해당 날짜의 점검 결과를 확인할 수 없습니다.")
            elif stats.expected == 0:
                ui.label("아직 예정된 회차가 없습니다.")
            elif stats.missing:
                ui.label(f"{len(stats.missing)}개 구간 · 시작 시각 (KST)").classes(
                    "subtle"
                )
                ui.label(" · ".join(stats.missing))
            else:
                ui.label("모든 예정 회차를 확보했습니다.")

        rows = [_row(r) for r in snapshot.runs]
        ui.label("조회일의 최근 자동 실행").classes("font-semibold")
        with ui.row().classes("w-full gap-3"):
            for kind in KINDS.values():
                auto = next(
                    (r for r in rows if r["kind"] == kind and r["trigger"] == "자동"),
                    None,
                )
                with ui.column().classes("dashboard-card grow gap-1"):
                    ui.label(kind).classes("font-semibold")
                    ui.label(
                        f"{auto['start']} · 수집 {auto['collection']} · 업로드 {auto['upload']}"
                        if auto
                        else "예약 실행 미확인"
                    )
        ui.label("실행 이력").classes("font-semibold")
        if rows:
            columns = {
                "kind": "수집 항목",
                "trigger": "실행 방식",
                "scheduled": "예정",
                "start": "시작",
                "end": "종료",
                "delay": "시작 지연",
                "audit": "일일 점검",
                "collection": "수집",
                "upload": "업로드",
                "counts": "신규 / 기존 / 실패",
                "run": "Actions",
            }
            table = ui.table(
                columns=[
                    {"name": k, "label": label, "field": k, "align": "left"}
                    for k, label in columns.items()
                ],
                rows=rows,
                row_key="run",
                pagination=10,
            ).classes("w-full")
            table.add_slot(
                "body-cell-run",
                '<q-td :props="props"><a v-if="props.row.url" :href="props.row.url" target="_blank" rel="noopener noreferrer">{{props.value}}</a><span v-else>—</span></q-td>',
            )
        else:
            ui.label("조회일에 동기화된 실행 보고서가 없습니다.")
        if snapshot.unreadable:
            ui.label(
                f"읽을 수 없는 보고서 {snapshot.unreadable}개 · Drive 동기화 후 새로고침하세요."
            )

    async def refresh():
        nonlocal snapshot, request
        request += 1
        current = request
        snapshot = None
        results.refresh()
        if not (folder.value or "").strip():
            message.set_text("이 PC에 동기화된 MoDuTa-Realtime 폴더 경로를 입력하세요.")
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
    folder.on("keydown.enter", refresh)
    results()
    return refresh
