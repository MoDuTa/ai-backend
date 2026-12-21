"""서울·대전 수집 현황과 누락 복구 요청."""

import asyncio
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from nicegui import run, ui

from ai_backend.collection.audit import REGIONS, timestamp
from ai_backend.collection.public_status import read_public_day
from ai_backend.collection.recovery import check_dates
from ai_backend.collection.sources import KST
from ai_backend.collection.status import rental_attempts
from ai_backend.features.regions import REGION_LABELS
from ai_backend.ui import recovery_client

POLL_SECONDS = 10
KINDS = {
    "inventory": "실시간 재고",
    "weather": "기상 실황·초단기예보",
    "forecast": "단기예보",
    "daily": "일일 수집·점검",
    "rental_history": "서울 건별 대여·반납",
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
        return "외부·수동 호출"
    return "미확인"


def _recovery_state(missing, verified, unavailable):
    if not missing:
        return "누락 없음"
    if verified == missing:
        return "복구 완료"
    if unavailable == missing - verified:
        return "복구 불가"
    if verified:
        return "부분 복구"
    return "복구 대기"


def _weather_state(record, summary, failed):
    if record["kind"] not in ("weather", "forecast"):
        return "—", ""
    check = record.get("weather_check")
    if not check:
        if not failed and record.get("collection") == record.get("upload") == "success":
            return "—", ""
        return "미확인", ""
    total, present = check["expected"], check["present"]
    unavailable = check["unavailable"]
    waiting = total - present - unavailable
    details = [f"{present}/{total}건 확보"]
    if waiting:
        details.append(f"대기 {waiting}건")
    if unavailable:
        details.append(f"불가 {unavailable}건")
    # 업로드 실패 시 최초 저장 건수는 알 수 없다. 신규 작성 수를 확보 수로 쓰지 않는다.
    initial = summary.get("skipped", 0)
    if record.get("upload") == "success":
        initial += summary.get("written", 0)
    missing = total - min(initial, present)
    state = _recovery_state(missing, max(0, present - initial), unavailable)
    return state, " · ".join(details)


def _unavailable_count(summary):
    # 로컬 실행 보고서의 경로 목록과 공개 현황의 건수를 같은 방식으로 표시한다.
    value = summary.get("quality_unavailable")
    if isinstance(value, list):
        return len(value)
    # 구버전 보고서에는 이 항목 자체가 없다. 확인된 0건과 구분한다.
    return value if type(value) is int and value >= 0 else None


def _row(record):
    run_id = str(record.get("run", ""))
    summary = record.get("collection_summary")
    if not isinstance(summary, dict):
        summary = {}
    delay = record.get("start_delay_seconds")
    count = " / ".join(str(summary.get(k, "—")) for k in ("written", "skipped"))
    failed = summary.get("failed")
    if isinstance(failed, list):
        failed = len(failed)
    collection = STATES.get(record.get("collection"), "미확인")
    deferred = summary.get("deferred", 0) if record["kind"] == "rental_history" else 0
    if isinstance(deferred, list):
        deferred = len(deferred)
    if (type(failed) is int and failed > 0) or (type(deferred) is int and deferred > 0):
        collection = (
            "부분 성공" if summary.get("written") or summary.get("skipped") else "실패"
        )
    current, coverage = _weather_state(record, summary, failed)
    if record["kind"] == "rental_history" and "recent_files" in summary:
        current = f"최근 {summary['recent_files']}/3개"
        unavailable = _unavailable_count(summary)
        if collection == "성공" and unavailable:
            collection = "성공 · 품질 미확인"
        elif collection == "성공" and any(
            summary.get(k) for k in ("invalid_rows", "duplicate_rows", "total_changes")
        ):
            collection = "성공 · 품질 확인" if unavailable == 0 else "성공 · 검증 범위 미상"
        coverage = f"신규 {summary.get('recent_rows', 0):,}행 · 보정 {summary.get('backfill_rows', 0):,}행"
        for field, label in (
            ("invalid_rows", "제외"),
            ("duplicate_rows", "중복"),
            ("return_conflicts", "반납 충돌"),
            ("total_changes", "총건수 변동"),
        ):
            if summary.get(field):
                unit = "회" if field == "total_changes" else "건"
                coverage += f" · {label} {summary[field]:,}{unit}"
        if unavailable is None:
            coverage += " · 품질 검증 범위 미상"
        elif unavailable:
            coverage += f" · 품질 미확인 {unavailable:,}개"
        if type(deferred) is int and deferred > 0:
            coverage += f" · 미시도 {deferred}개"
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
        "collection": collection,
        "current": current,
        "coverage": coverage,
        "upload": STATES.get(record.get("upload"), "미확인"),
        "counts": count + " / " + (str(failed) if type(failed) is int else "—"),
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


def _rental_panel(records, day, checked_at):
    """보고서가 없는 회차와 실제 조회 실패를 구분하고 중복 호출은 한 번만 센다."""
    attempts = rental_attempts(records, day)
    with ui.element("section").classes("cs-panel cs-history").mark("rental-coverage"):
        with ui.element("div").classes("cs-heading"):
            ui.html("<h3>서울 건별 대여·반납</h3>")
            ui.label("10분 단위 · 업로드 보고서 기준").classes("cs-note")
        if not attempts:
            ui.label("조회일에 게시된 대여이력 실행 보고서가 없습니다.").classes(
                "cs-note"
            )
            return
        start = datetime.combine(day, datetime.min.time(), tzinfo=KST)
        due = {
            i for i in range(144) if start + timedelta(minutes=i * 10 + 2) <= checked_at
        }
        complete, partial, attempted = set(), set(), set()
        recent_rows = backfill_rows = backfill = 0
        quality_slots = set()
        unavailable_slots = set()
        unknown_slots = set()
        for record in attempts:
            summary = record.get("collection_summary") or {}
            moment = timestamp(summary.get("started_at") or record["started_at"])
            slot = moment.hour * 6 + moment.minute // 10
            attempted.add(slot)
            if record.get("upload") != "success" or "recent_files" not in summary:
                continue
            if any(
                summary.get(k)
                for k in ("invalid_rows", "duplicate_rows", "total_changes")
            ):
                quality_slots.add(slot)
            unavailable = _unavailable_count(summary)
            if unavailable is None:
                unknown_slots.add(slot)
            elif unavailable:
                unavailable_slots.add(slot)
            if summary["recent_files"] == 3:
                complete.add(slot)
            elif summary["recent_files"] in (1, 2):
                partial.add(slot)
            recent_rows += summary.get("recent_rows", 0)
            backfill_rows += summary.get("backfill_rows", 0)
            backfill = max(backfill, summary.get("backfill_files", 0))
        with ui.element("div").classes("cs-rental-stats"):
            for label, value in (
                ("세 시간대 파일 확보", f"{len(complete & due)}/{len(due)}회"),
                ("최근 3시간 신규 저장", f"{recent_rows:,}행"),
                (
                    "전날 보정",
                    f"{backfill}/24시간 · {backfill_rows:,}행"
                    if checked_at >= start + timedelta(hours=4)
                    else "04시부터",
                ),
            ):
                with ui.element("div"):
                    ui.label(label).classes("cs-note")
                    ui.label(value).classes("cs-detail-title")
        for label, slots in (
            ("제외·중복·총건수 변동 발생", quality_slots & due),
            ("원본 품질 미확인", unavailable_slots & due),
            ("품질 검증 범위 미상", unknown_slots & due),
            ("일부 시간대 누락", (partial - complete) & due),
            ("수집 실패·업로드 미확인", (attempted - complete - partial) & due),
            ("실행 기록 없음", due - attempted),
        ):
            if slots:
                times = ", ".join(f"{i // 6:02}:{i % 6 * 10:02}" for i in sorted(slots))
                ui.label(f"{label} · {times}").classes("cs-range")
        ui.label(
            "회차는 수집 시작 시각 기준입니다. 행 수는 반복 조회를 포함하며 실제 이용 건수와 다릅니다."
        ).classes("cs-note")


def _history(rows):
    with ui.element("section").classes("cs-panel cs-history"):
        with ui.element("div").classes("cs-heading"):
            ui.html("<h3>실행 이력</h3>")
            if rows:
                with ui.element("div").classes("cs-tools"):
                    weather = ui.switch("기상만 보기").props("dense")
                    details = ui.switch("상세 시각").props("dense")
        if not rows:
            ui.label("조회일에 게시된 실행 보고서가 없습니다.").classes("cs-note")
            return
        labels = {
            "kind": "수집 항목",
            "trigger": "방식",
            "start": "시작 (KST)",
            "scheduled": "예정",
            "end": "종료",
            "delay": "시작 지연",
            "audit": "일일 점검",
            "collection": "최초 수집",
            "upload": "업로드",
            "counts": "신규 / 기존 / 실패",
            "current": "기상 복구 현황 · 대여이력",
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
            columns=compact, rows=list(rows), row_key="run", pagination=10
        ).classes("w-full")
        table.mark("collection-history")
        table.add_slot(
            "body-cell-current",
            '<q-td :props="props"><span class="cs-state" :data-state="props.value">{{props.value}}</span>'
            '<div v-if="props.row.coverage" class="cs-note">{{props.row.coverage}}</div></q-td>',
        )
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

        def filter_weather(e):
            kinds = (KINDS["weather"], KINDS["forecast"])
            table.pagination = {"page": 1, "rowsPerPage": 10}
            table.update_rows([r for r in rows if not e.value or r["kind"] in kinds])

        weather.on_value_change(filter_weather)
        details.on_value_change(change_columns)
        ui.label(
            "최초 수집 결과는 그대로 유지됩니다. 기상 복구 현황은 게시 시점에 Drive에서 확인한 파일 기준입니다. "
            "복구 불가는 실황 API의 24시간 조회 기한이 지난 누락분입니다."
        ).classes("cs-note")


def _recovery(day, refresh):
    """선택 날짜를 종료일로 사용하고, 실행 중에는 요청 범위를 고정한다."""
    running = False

    def show_report(report):
        titles = {
            "kind": "수집 항목",
            "state": "복구 상태",
            "missing": "최초 누락",
            "verified": "복구 확인",
            "unavailable": "과거 조회 불가",
            "failed": "실패",
            "deferred": "미시도",
        }
        with output:
            ui.table(
                columns=[
                    {
                        "name": k,
                        "label": label,
                        "field": k,
                        "align": "left" if k == "kind" else "right",
                    }
                    for k, label in titles.items()
                ],
                rows=[
                    {
                        "kind": name,
                        **counts,
                        "state": _recovery_state(
                            counts["missing"], counts["verified"], counts["unavailable"]
                        ),
                    }
                    for name, counts in report["groups"].items()
                ],
                row_key="kind",
            ).classes("w-full").mark("recovery-summary")
            if report["remaining"]:
                with ui.expansion("남은 누락 상세 · 시각과 격자").classes("w-full"):
                    ui.table(
                        columns=[
                            {
                                "name": "key",
                                "field": "key",
                                "label": "Drive 상대 경로",
                                "align": "left",
                            },
                            {
                                "name": "reason",
                                "field": "reason",
                                "label": "사유",
                                "align": "left",
                            },
                        ],
                        rows=[
                            {"key": key, "reason": reason}
                            for key, reason in report["remaining"].items()
                        ],
                        row_key="key",
                        pagination=8,
                    ).classes("w-full")

    async def start_recovery():
        nonlocal running
        if running:
            return
        try:
            end = date.fromisoformat(day.value or "")
            start = end - timedelta(days=int(period.value) - 1)
            check_dates(start, end, datetime.now(KST).date())
        except (ValueError, OverflowError):
            note.set_text(
                "조회 날짜와 검사 기간을 오늘 포함 최근 7일 안으로 선택하세요."
            )
            return
        running = True
        for control in (button, day, period):
            control.disable()
        output.clear()
        link.set_visibility(False)
        progress.set_visibility(True)
        interval = f"{start} ~ {end}"
        note.set_text(f"{interval} · 복구 요청 중")
        try:
            run_id = await run.io_bound(recovery_client.dispatch, start, end)
            if not run_id:
                return
            link.set_text(f"실행 #{run_id} ↗")
            link.props(f'href="{ACTIONS}/runs/{run_id}"')
            link.set_visibility(True)
            note.set_text(f"{interval} · GitHub 실행 대기 중")
            while not button.is_deleted:
                await asyncio.sleep(POLL_SECONDS)
                if button.is_deleted:
                    return
                state, report = await run.io_bound(recovery_client.status, run_id)
                note.set_text(f"{interval} · {state}")
                if report is not None:
                    show_report(report)
                    await refresh()
                    break
        except ValueError as exc:
            note.set_text(str(exc))
        except (KeyError, TypeError, OSError):
            note.set_text(
                "실행 상태를 읽지 못했습니다. Actions의 복구 실행 기록을 확인하세요."
            )
        finally:
            running = False
            if not button.is_deleted:
                progress.set_visibility(False)
                for control in (button, day, period):
                    control.enable()

    with ui.element("section").classes("cs-panel cs-recovery"):
        with ui.element("div").classes("cs-heading"):
            with ui.element("div"):
                ui.html("<h3>누락 검사 및 복구</h3>")
                ui.label(
                    "서울·대전 Drive 원본 대조 · 지난 회차의 10분 재고는 누락 시각만 확인합니다."
                ).classes("cs-note")
            with ui.element("div").classes("cs-tools"):
                period = ui.select(
                    {1: "조회일 하루", **{n: f"조회일까지 {n}일" for n in range(2, 8)}},
                    value=1,
                    label="검사 기간",
                ).props("outlined dense")
                button = (
                    ui.button(
                        "누락 검사 및 자동 복구",
                        icon="manage_search",
                        on_click=start_recovery,
                    )
                    .props("unelevated no-caps")
                    .mark("collection-recover")
                )
        with ui.element("div").classes("cs-tools"):
            note = (
                ui.label(
                    "서울 정각 재고와 날씨는 조회 가능한 누락분만 요청합니다. 같은 기간을 다시 검사하면 남은 누락만 재시도합니다."
                )
                .classes("cs-note")
                .props("role=status")
            )
            link = ui.link("실행 기록", ACTIONS, new_tab=True).classes("cs-link")
            link.set_visibility(False)
        progress = ui.linear_progress().props("indeterminate")
        progress.set_visibility(False)
        output = ui.column().classes("w-full")


def collection_workspace():
    ui.add_css(
        Path(__file__).with_name("collection_workspace.css").read_text(encoding="utf-8")
    )
    selected = "seoul"
    snapshot = None
    checked_at = selected_date = None
    request = 0

    def choose(region):
        nonlocal selected
        selected = region
        results.refresh()

    @ui.refreshable
    def results():
        if snapshot is None:
            return
        term = "누락"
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
                    ui.html("<h3>최근 수집 실행</h3>")
                    ui.link(
                        "GitHub Actions ↗",
                        f"{ACTIONS}/workflows/collect-realtime.yml",
                        new_tab=True,
                    ).classes("cs-link")
                with ui.element("div").classes("cs-jobs"):
                    for key, icon in zip(
                        KINDS,
                        (
                            "pedal_bike",
                            "cloud",
                            "wb_sunny",
                            "event_available",
                            "receipt_long",
                        ),
                        strict=True,
                    ):
                        auto = next(
                            (r for r in rows if r["kind"] == KINDS[key]),
                            None,
                        )
                        with ui.element("div").classes("cs-auto"):
                            ui.icon(icon)
                            with ui.element("div"):
                                ui.label(KINDS[key]).classes("font-semibold")
                                ui.label(
                                    f"{auto['start']} · {auto['trigger']} · 수집 {auto['collection']} · 업로드 {auto['upload']}"
                                    if auto
                                    else "게시된 실행 없음"
                                ).classes("cs-note")
                                if auto and auto["current"] != "—":
                                    with ui.element("div").classes("cs-tools"):
                                        ui.label(auto["current"]).classes(
                                            "cs-state"
                                        ).props(f'data-state="{auto["current"]}"')
                                        ui.label(auto["coverage"]).classes("cs-note")
        if snapshot.rental_available:
            _rental_panel(
                snapshot.runs + snapshot.rental_carryover, selected_date, checked_at
            )
        else:
            ui.label(
                "서울 건별 대여·반납 보고서 조회 미확인 · 실행 이력에는 이전에 확인한 기록만 표시합니다."
            ).classes("cs-note")
        _history(rows)
        if snapshot.unreadable:
            ui.label(
                f"읽을 수 없는 보고서 {snapshot.unreadable}개 · 실행 이력 집계에서 제외했습니다."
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
        _recovery(day, lambda: refresh())
        results()

    async def refresh():
        nonlocal snapshot, request, selected_date, checked_at
        request += 1
        current = request
        snapshot = None
        results.refresh()
        try:
            selected_date = date.fromisoformat(day.value or "")
        except ValueError:
            message.set_text("조회 날짜를 선택해 주세요.")
            return
        message.set_text("공개된 수집 현황을 읽는 중…")
        try:
            data = await run.io_bound(read_public_day, selected_date)
        except (ValueError, OSError) as exc:
            if current == request:
                message.set_text(str(exc))
            return
        if current == request and data is not None:
            snapshot, checked_at = data
            message.set_text(
                f"{selected_date} · Drive 대조 시각 {checked_at:%Y-%m-%d %H:%M:%S} KST · GitHub Pages"
            )
            results.refresh()

    day.on_value_change(refresh)
    return refresh
