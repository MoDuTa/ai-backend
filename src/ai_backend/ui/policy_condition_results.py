"""지역별 비교·판정 화면에서 조건별 표본과 실패율을 보여준다."""

from nicegui import run, ui

from ai_backend.rebalancing.evaluation.condition_comparison import (
    SCENARIOS,
    batch_cases,
    condition_rows,
    replay_cases,
    replay_options,
)

LABELS = {
    "holiday": "공휴일",
    "weekday": "일반 평일",
    "weekend": "일반 주말",
    "calendar_unknown": "공휴일 미확인",
    "wet": "강수 있음",
    "dry": "강수 없음",
    "weather_unknown": "강수 미확인",
}


def _percentage(rate: float | None) -> str:
    return "—" if rate is None else f"{rate:.2%}"


def table_rows(rows: list[dict], direction: str) -> list[dict]:
    result = []
    for row in rows:
        baseline, candidate = row["baseline"], row["candidate"]
        a, b = (part[direction + "_rate"] for part in (baseline, candidate))

        def metric(part, rate):
            failed, attempts = (
                part.get(direction + "_failed", 0),
                part.get(direction, 0),
            )
            return f"{failed:,} / {attempts:,} ({_percentage(rate)})"

        result.append(
            {
                "label": LABELS[row["condition"]],
                "days": row["days"],
                "pairs": row["pairs"],
                "baseline": metric(baseline, a),
                "candidate": metric(candidate, b),
                "difference": "—"
                if a is None or b is None
                else f"{(b - a) * 100:+.2f}%p",
                "points": (
                    f"{baseline.get('points', 0):,} → {candidate.get('points', 0):,}"
                    if row["pairs"]
                    else "—"
                ),
                "distance": (
                    f"{baseline.get('distance_m', 0) / 1000:,.1f} → "
                    f"{candidate.get('distance_m', 0) / 1000:,.1f}"
                )
                if row["pairs"]
                else "—",
            }
        )
    return result


def condition_workspace(region, get_drive):
    baseline, candidate = SCENARIOS[region]
    rows = []
    revisions = 0

    def clear_result():
        nonlocal rows, revisions
        revisions += 1
        rows = []
        detail.clear()
        table.rows = []
        table.update()
        table.set_visibility(False)
        records.set_visibility(source.value == "daily")
        status.set_text("")

    def refresh(entries):
        options = {
            "daily": "하루 기록 묶음",
            **{
                key: f"{'일괄 검증' if item['phase'] == 'validation' else '최종 시험'} · {key[:8]}"
                for key, item in entries.items()
            },
        }
        available = replay_options(region)
        source.set_options(
            options, value=source.value if source.value in options else "daily"
        )
        records.set_options(
            available, value=[key for key in records.value if key in available]
        )
        clear_result()

    def render():
        table.rows = table_rows(rows, direction.value)
        table.update()
        table.set_visibility(bool(rows))

    def collect(key, ids, drive):
        if key == "daily":
            cases, skipped = replay_cases(ids, region)
        else:
            cases, skipped = batch_cases(key, region), []
        return condition_rows(drive, region, cases) if cases else [], skipped

    async def evaluate():
        nonlocal rows
        clear_result()
        current = revisions
        key, ids, drive = source.value, tuple(records.value), get_drive()
        button.disable()
        status.set_text("같은 조건의 정책 기록과 관측 자료를 확인하는 중…")
        try:
            result = await run.io_bound(collect, key, ids, drive)
            if result is None or current != revisions or drive != get_drive():
                return
            rows, skipped = result
            render()
            status.set_text(
                "하루 첫 시도 표본을 정책별로 집계했습니다."
                if key == "daily" and rows
                else "두 정책에서 결과가 확인된 같은 요청만 집계했습니다."
                if rows
                else "비교할 같은 날짜·시드의 정책 기록을 선택하세요."
            )
            if skipped:
                with (
                    detail,
                    ui.expansion(f"비교에서 빠진 기록 · {len(skipped)}쌍").classes(
                        "w-full"
                    ),
                ):
                    for reason in skipped:
                        ui.label(reason).classes("text-xs break-all")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if current == revisions and drive == get_drive():
                status.set_text(f"조건별 비교를 읽을 수 없습니다. {exc}")
        finally:
            button.enable()

    with ui.column().classes("dashboard-card w-full"):
        ui.label(f"조건별 정책 비교 · 규칙 {baseline} / 강화학습 {candidate}").classes(
            "text-lg font-bold"
        )
        with ui.row().classes("items-center w-full gap-2"):
            source = ui.select(
                {"daily": "하루 기록 묶음"}, label="비교 자료", value="daily"
            )
            direction = ui.toggle({"rental": "대여", "return": "반납"}, value="rental")
            button = ui.button("조건별 비교", icon="analytics", on_click=evaluate)
        records = (
            ui.select(
                {}, label=f"{baseline}·{candidate} 하루 기록", multiple=True, value=[]
            )
            .props("use-chips outlined dense")
            .classes("w-full")
        )
        status = ui.label().classes("subtle").props('role="status"')
        table = (
            ui.table(
                columns=[
                    {"name": key, "field": key, "label": title, "align": "left"}
                    for key, title in (
                        ("label", "구분"),
                        ("days", "날짜 수"),
                        ("pairs", "비교 쌍"),
                        ("baseline", f"{baseline} 실패 / 표본"),
                        ("candidate", f"{candidate} 실패 / 표본"),
                        ("difference", "실패율 변화"),
                        ("points", "승인액(P) 기준 → 학습"),
                        ("distance", "주행(km) 기준 → 학습"),
                    )
                ],
                rows=[],
                row_key="label",
            )
            .props("dense flat")
            .classes("w-full")
        )
        table.set_visibility(False)
        detail = ui.column().classes("w-full")
        ui.label(
            "공휴일은 일반 평일·주말에서 뺍니다. 강수는 비·눈 관측을 포함합니다. "
            "날짜 수는 고유 일수이고 표본은 비교 쌍마다 합산합니다."
        ).classes("subtle")
    source.on_value_change(clear_result)
    records.on_value_change(clear_result)
    direction.on_value_change(render)
    return refresh, clear_result
