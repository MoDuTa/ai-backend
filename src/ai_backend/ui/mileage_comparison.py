"""서울 규칙 비교는 저장 모델이나 확정 검증일을 요구하지 않는다."""

from datetime import datetime
from queue import Empty, SimpleQueue
from threading import Event

from nicegui import run, ui

from ai_backend.rebalancing.evaluation.mileage_comparison import (
    RULES,
    compare_rules,
    daily_csv,
    folder,
    read_comparison,
)


def _history():
    return {
        path.stem: f"{datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d %H:%M} · {path.stem[:8]}"
        for path in sorted(
            folder().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
    }


def _execute(slot, drive, reuse, stop, queue, daily_budget=False):
    if not slot.acquire(blocking=False):
        raise ValueError("이미 다른 시뮬레이션이 실행 중입니다.")
    try:

        def progress(text):
            if stop.is_set():
                raise InterruptedError("규칙 비교를 중단했습니다.")
            queue.put(text)

        return compare_rules(
            drive,
            progress=progress,
            reuse=reuse,
            **({"daily_budget": True} if daily_budget else {}),
        )
    finally:
        slot.release()


def _percent(value):
    return "표본 없음" if value is None else f"{value:.4%}"


def _show(report):
    ui.label(
        f"서울 · {report['routing']} / {report['cadence']} · 시드 {report['seed']} · 학습일 진단용"
    )
    ui.label(" · ".join(report["days"])).classes("subtle")
    ui.label(
        "지자체 일일 한도 ON · 자정 기준 균등 배분"
        if report.get("daily_budget")
        else "지자체 일일 한도 OFF · 기존 월 예산 적용"
    )
    summary = report["summary"]
    if any(m["unsettled_days"] for m in summary.values()):
        ui.label(
            "마감 후 미결 운행 또는 미정산 금액이 있습니다. 결과 해석을 보류하세요."
        ).classes("text-orange-900")
    rows = []
    for title, field, fmt in (
        ("최초 대여 실패율", "rental_rate", _percent),
        ("대여 실패 / 공통 시도", "rental_failures", lambda x: f"{x:,}"),
        ("공통 대여 시도 비율", "common_rental_share", _percent),
        ("최종 대여 포기율", "abandonment_rate", _percent),
        ("최초 반납 실패율", "return_rate", _percent),
        ("잠재 지급액 (P)", "potential_points", None),
        ("실제 승인액 (P)", "approved_points", None),
        ("대여 승인 (P)", "rental_points", None),
        ("반납 승인 (P)", "return_points", None),
        ("예산 소진 일수", "exhausted_days", None),
        ("차량 이동 (km)", "distance_m", lambda v: f"{v / 1000:,.2f}"),
        ("차량 작업 (시간)", "work_seconds", lambda v: f"{v / 3600:,.2f}"),
        ("당일 수거 (대)", "picked_up", None),
        ("당일 배송 (대)", "delivered", None),
        ("고갈 (대여소·분)", "empty_minutes", None),
        ("200% 이상 (대여소·분)", "excess_minutes", None),
        ("400% 이상 (대여소·분)", "above_400_minutes", None),
        ("마감 미결 운행 (건)", "unsettled_trips", None),
        ("미정산 (P)", "unsettled_points", None),
    ):
        row = {"metric": title}
        for rule in RULES:
            value = summary[rule][field]
            row[rule] = fmt(value) if fmt else f"{value:,.0f}"
            if field == "rental_failures":
                row[rule] += f" / {summary[rule]['rental_attempts']:,}"
        rows.append(row)
    ui.table(
        columns=[
            {
                "name": key,
                "label": label,
                "field": key,
                "align": "left" if key == "metric" else "right",
            }
            for key, label in zip(
                ("metric", *RULES),
                ("14일 합산", "C1 · 기존", "C2 · 거치율", "C3 · 한 대 효과"),
                strict=True,
            )
        ],
        rows=rows,
        row_key="metric",
        pagination=0,
    ).classes("w-full").props("dense hide-bottom")
    ui.button(
        "일별 결과 CSV",
        icon="download",
        on_click=lambda: ui.download(
            daily_csv(report), f"seoul-rules-{report['id']}.csv"
        ),
    )


def rule_workspace(get_drive, slot):
    queue = SimpleQueue()
    stop = Event()
    busy = False
    version = 0

    def reset():
        nonlocal version
        version += 1
        stop.set()
        panel.clear()
        history.set_options({}, value=None)
        daily_cap.set_value(False)
        status.set_text("")

    def tick():
        last = None
        while not queue.empty():
            try:
                last = queue.get_nowait()
            except Empty:
                break
        if busy and not stop.is_set() and last:
            status.set_text(last)

    async def action(mode):
        nonlocal stop, busy, queue
        if busy:
            return
        busy = True
        current = version
        stop = Event()
        # 타이머가 소비하지 못한 이전 작업의 마지막 진행 문구를 새 화면으로 넘기지 않는다.
        queue = SimpleQueue()
        for item in controls:
            item.disable()
        panel.clear()
        status.set_text("준비 중")
        try:
            if mode == "run":
                drive = get_drive()
                if not drive:
                    raise ValueError("공유 Drive를 먼저 연결하세요.")
                cancel.set_visibility(True)
                result = await run.io_bound(
                    _execute, slot, drive, reuse.value, stop, queue, daily_cap.value
                )
                if current != version:
                    return
                key = result["id"]
            elif mode == "read":
                key = history.value
                if not key:
                    raise ValueError("저장된 결과를 선택하세요.")
                result = await run.io_bound(read_comparison, key)
            else:
                result = None
                key = None
            choices = await run.io_bound(_history)
            if current != version:
                return
            history.set_options(choices, value=key or next(iter(choices), None))
            if result:
                with panel:
                    _show(result)
                status.set_text(f"완료 · {folder() / (key + '.json')}")
            else:
                status.set_text(f"이 PC의 규칙 비교 {len(choices)}건")
        except (
            ImportError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
            RuntimeError,
            EOFError,
        ) as exc:
            if current == version:
                status.set_text(f"규칙 비교 · {exc}")
        finally:
            busy = False
            cancel.set_visibility(False)
            for item in controls:
                item.enable()

    with (
        ui.expansion("서울 C1·C2·C3 · 학습일 14일 규칙 비교", icon="balance")
        .classes("w-full")
        .mark("seoul-rule-comparison")
    ):
        ui.label(
            "기존 C1, 예상 거치율 C2, 한 대 이동 효과 C3를 같은 날짜와 월 예산 잔액으로 비교합니다. 모델 없이 실행하며 공식 기준은 변경하지 않습니다."
        ).classes("subtle")
        with ui.row().classes("items-center"):
            start = ui.button("학습일 14일 비교", on_click=lambda: action("run"))
            daily_cap = ui.checkbox("지자체 일일 한도 적용", value=False)
            ui.label(
                "켜면 매일 자정의 월 잔액을 오늘 포함 남은 일수로 나눕니다."
            ).classes("subtle")
            reuse = ui.checkbox("입력과 코드가 같은 완료일 재사용", value=True)
            cancel = ui.button("중단", on_click=lambda: stop.set()).props("outline")
            cancel.set_visibility(False)
        with ui.row().classes("w-full items-center"):
            refresh = ui.button(
                "비교 목록 불러오기", on_click=lambda: action("refresh")
            ).props("outline")
            history = ui.select({}, label="이 PC의 서울 규칙 비교").classes("min-w-64")
            view = ui.button("결과 보기", on_click=lambda: action("read")).props(
                "outline"
            )
        controls = [start, reuse, daily_cap, refresh, history, view]
        status = ui.label().props('role="status"')
        panel = ui.column().classes("w-full")
        ui.timer(0.5, tick)
    return reset
