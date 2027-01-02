"""저장한 PPO 수집 행동과 실제 재생 중에 관찰된 사건을 별도로 표시한다."""

from nicegui import ui

from .seoul_ppo import LABELS

PALETTE = ["#8da29e", "#008875", "#3159b2", "#d58a22", "#a35192"]


def action_rows(saved):
    """E0-A/T의 행동 마스크는 항상 0번을 허용한다. 단일 허용 행은 모두 0번이다."""
    width = len(LABELS[saved.policy])
    rows = []
    steps = 0
    for update in saved.updates:
        counts = update.get("actions")
        forced = update.get("forced_actions")
        if (
            not isinstance(counts, (tuple, list))
            or len(counts) != width
            or any(type(n) is not int or n < 0 for n in counts)
            or type(forced) is not int
            or not 0 <= forced <= counts[0]
        ):
            return []
        steps += update["steps"]
        choices = [counts[0] - forced, *counts[1:]]
        rows.append((steps, choices, forced))
    return rows


def _donut(labels, counts):
    return {
        "animation": False,
        "color": PALETTE,
        "tooltip": {
            "trigger": "item",
            "renderMode": "richText",
            "formatter": "{b}  {c}건 ({d}%)",
        },
        "legend": {"bottom": 0, "type": "scroll"},
        "series": [
            {
                "type": "pie",
                "radius": ["42%", "68%"],
                "center": ["50%", "42%"],
                "label": {"show": False},
                "itemStyle": {"borderColor": "#fff", "borderWidth": 2},
                "data": [
                    {"name": k, "value": n} for k, n in zip(labels, counts, strict=True)
                ],
            }
        ],
    }


def stacked(labels, x, values, *, percent=False):
    return {
        "animation": False,
        # 재생 기록에는 미지급 행이 없어도 같은 제안은 학습 차트와 같은 색으로 표시한다.
        "color": PALETTE[1:] if labels == LABELS["E0-A"][1:] else PALETTE,
        "grid": {"top": 18, "left": 4, "right": 10, "bottom": 46, "containLabel": True},
        "tooltip": {"trigger": "axis", "renderMode": "richText", "confine": True},
        "legend": {"bottom": 0, "type": "scroll"},
        "xAxis": {"type": "category", "data": x, "axisLabel": {"hideOverlap": True}},
        "yAxis": {
            "type": "value",
            **({"max": 100, "axisLabel": {"formatter": "{value}%"}} if percent else {}),
        },
        "series": [
            {
                "type": "bar",
                "stack": "count",
                "name": name,
                "barMaxWidth": 35,
                "data": [
                    (round(v[i] * 100 / sum(v), 2) if sum(v) else None)
                    if percent
                    else v[i]
                    for v in values
                ],
            }
            for i, name in enumerate(labels)
        ],
    }


def action_panel(saved):
    rows = action_rows(saved)
    ui.label(f"{saved.policy} 행동 분포 · 학습 중").classes("text-lg font-bold")
    if not rows:
        ui.label("행동 번호별 건수 또는 강제 행동 기록을 확인할 수 없습니다.").classes(
            "subtle"
        )
        return
    labels = LABELS[saved.policy]
    scope = (
        ui.toggle({"all": "전체 갱신", "last": "마지막 갱신"}, value="all")
        .props("unelevated")
        .mark("rl-action-scope")
    )
    panel = ui.column().classes("w-full gap-2")

    def render():
        selected = rows if scope.value == "all" else rows[-1:]
        counts = [sum(row[1][i] for row in selected) for i in range(len(labels))]
        forced = sum(row[2] for row in selected)
        choices = sum(counts)
        total = choices + forced
        panel.clear()
        with panel:
            ratio = f"{choices / total:.1%}" if total else "미산출"
            ui.label(
                f"실제 선택 {choices:,}건 ({ratio}) · 강제 {forced:,}건 · 전체 {total:,}건"
            ).mark("rl-action-counts")
            if not choices:
                ui.label(
                    "직접 선택할 수 있는 행동이 없어 분포를 계산하지 않습니다."
                ).classes("subtle")
                return
            with ui.element("div").classes("policy-graphs"):
                with ui.column().classes("dashboard-card w-full"):
                    ui.label("실제 선택 비율").classes("font-bold")
                    ui.echart(_donut(labels, counts)).classes("w-full").style(
                        "height:224px"
                    ).mark("rl-action-pie")
                with ui.column().classes("dashboard-card w-full"):
                    ui.label("갱신별 행동 구성 · 누적 단계").classes("font-bold")
                    ui.echart(
                        stacked(
                            labels,
                            [f"{r[0]:,}" for r in selected],
                            [r[1] for r in selected],
                            percent=True,
                        )
                    ).classes("w-full").style("height:224px").mark("rl-action-bars")
            ui.label(
                "  ·  ".join(
                    f"{k} {n:,}건 ({n / choices:.1%})"
                    for k, n in zip(labels, counts, strict=True)
                )
            ).classes("subtle")
            ui.label(
                "선택지가 하나뿐인 지점은 제외했습니다. 실제 시민 수락·지급·배차 결과는 시뮬레이션에서 확인하세요."
            ).classes("subtle")

    scope.on_value_change(render)
    render()
