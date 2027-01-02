"""저장된 6정책 비교 결과를 같은 편성·시민 반응 안에서 시각화한다."""

from nicegui import ui

from ai_backend.rebalancing.regions import SEOUL
from ai_backend.rebalancing.resource_scenario import ResourceScenario

COLORS = {
    "B": "#758883",
    "C": "#3675b6",
    "E0-A": "#008875",
    "T0": "#ab728b",
    "T": "#7459bc",
    "T+E0-A": "#c16a13",
}
RATES = {
    "rental_rate": "첫 대여 실패율 (%)",
    "return_rate": "첫 반납 실패율 (%)",
    "abandonment_rate": "포기율 (%)",
}
RESOURCES = {
    "km": "트럭 주행거리 (km)",
    "approved_points": "승인액 (P)",
    "work_seconds": "작업 시간 (초)",
    "active_peak": "최대 동시 가동 (대)",
    "common_seconds_per_request": "추가 이동 (초/공통 요청)",
    "empty_minutes": "고갈 (대여소·분)",
    "excess_minutes": "과잉 (대여소·분)",
}


def condition_data(batch, condition):
    summary = {
        r["policy"]: r
        for r in batch["analysis"]["summary"]
        if r["condition"] == condition
    }
    pairs = [
        p
        for p in batch["analysis"]["pairs"]
        if p["condition"] == p["base_condition"] == condition
    ]
    resources = dict(RESOURCES)
    if batch["region"] == SEOUL:
        resources["excess_minutes"] = "재고 200% 이상 (대여소·분)"
    # 단가가 저장된 정산 완료 조건에서만 통화 단위로 비교한다.
    prices = {}
    for row in batch["costs"]:
        rate = row["rate_krw_per_km"]
        if (
            row["condition"] != condition
            or row["region"] != batch["region"]
            or rate is None
            or row.get("provisional")
            or row["redemption_ratio"] != 1
        ):
            continue
        key = f"cost-{rate}"
        for side in ("baseline", "candidate"):
            prices.setdefault(key, {})[row[f"{side}_id"]] = (
                row[f"{side}_points"] + row[f"{side}_m"] * rate / 1000
            )
        if set(prices[key]) == set(summary):
            resources[key] = f"추정 비용 (원) · {rate:,}원/km"
    return summary, pairs, resources, prices


def _number(value, spec=",.2f"):
    return "미산출" if value is None else format(value, spec)


def _chart(series, x, y):
    return {
        "animation": False,
        "grid": {
            "top": 22,
            "bottom": 10,
            "left": 10,
            "right": 42,
            "containLabel": True,
        },
        "tooltip": {"trigger": "item", "renderMode": "richText", "confine": True},
        "xAxis": x,
        "yAxis": y,
        "series": series,
    }


def plots(rows, prices, service, resource):
    names = list(rows)
    bars, points = [], []
    for name, r in rows.items():
        color = COLORS[name]
        y = r[service]
        y = None if y is None else round(y * 100, 5)
        x = prices[resource][name] if resource in prices else r[resource]
        bars.append(
            {
                "name": name,
                "value": y,
                "itemStyle": {"color": color, "borderRadius": [0, 5, 5, 0]},
            }
        )
        if x is not None and y is not None:
            points.append(
                {"name": name, "value": [round(x, 4), y], "itemStyle": {"color": color}}
            )
    bar = _chart(
        [
            {
                "type": "bar",
                "data": bars,
                "barMaxWidth": 20,
                "label": {"show": True, "position": "right", "formatter": "{c}%"},
            }
        ],
        {"type": "value", "splitNumber": 4, "boundaryGap": [0, "20%"]},
        {"type": "category", "inverse": True, "data": names},
    )
    scatter = _chart(
        [
            {
                "type": "scatter",
                "symbolSize": 13,
                "data": points,
                "label": {"show": True, "formatter": "{b}", "position": "top"},
                "labelLayout": {"moveOverlap": "shiftY", "hideOverlap": True},
            }
        ],
        {
            "type": "value",
            "scale": True,
            "splitNumber": 3,
            "boundaryGap": ["12%", "15%"],
        },
        {
            "type": "value",
            "scale": True,
            "axisLabel": {"formatter": "{value}%"},
            "boundaryGap": ["10%", "20%"],
        },
    )
    return bar, scatter


def policy_dashboard(batch):
    area = batch["region"]
    default = ResourceScenario(area).label
    conditions = list(batch["matrix"])
    with ui.column().classes("w-full gap-3 policy-overview"):
        with ui.row().classes("w-full items-center"):
            ui.label("정책별 운영 효과").classes("text-lg font-bold mr-auto")
            scenario = (
                ui.select(
                    conditions,
                    value=default if default in conditions else conditions[0],
                    label="편성 · 시민 반응",
                )
                .props("outlined dense")
                .classes("min-w-0 grow")
                .mark("matrix-condition")
            )
        panel = ui.column().classes("w-full gap-3")

    def render():
        rows, pairs, resources, prices = condition_data(batch, scenario.value)
        panel.clear()
        with panel:
            if not pairs:
                ui.label("같은 조건에서 비교한 정책 쌍이 없습니다.")
                return
            options = {i: f"{p['base']} → {p['policy']}" for i, p in enumerate(pairs)}
            selected = next((i for i, s in options.items() if s == "C → T+E0-A"), 0)
            with ui.element("div").classes("policy-controls"):
                pair = (
                    ui.select(options, value=selected, label="기준 → 비교 정책")
                    .props("outlined dense")
                    .mark("matrix-pair")
                )
                measure = (
                    ui.select(RATES, value="rental_rate", label="서비스 지표")
                    .props("outlined dense")
                    .mark("matrix-rate")
                )
                resource = (
                    ui.select(resources, value="km", label="운영 지표")
                    .props("outlined dense")
                    .mark("matrix-resource")
                )
            summary = ui.column().classes("w-full gap-2")
            graphs = ui.element("div").classes("policy-graphs")

            def update():
                p = pairs[pair.value]
                summary.clear()
                with summary:
                    with ui.element("div").classes("policy-stats"):
                        for title, value in (
                            ("첫 대여 실패 (%p)", _number(p["rental_rate_pp"], "+.3f")),
                            ("첫 반납 실패 (%p)", _number(p["return_rate_pp"], "+.3f")),
                            ("승인액 변화 (P)", _number(p["approved_delta"], "+,d")),
                            ("주행거리 절감 (km)", _number(p["km_saved"], "+,.2f")),
                        ):
                            with ui.column().classes("policy-stat"):
                                ui.label(title).classes("subtle")
                                ui.label(value).classes("text-xl font-bold")
                    with ui.row().classes("w-full items-center gap-2"):
                        ui.badge(
                            p["screen"],
                            color="teal" if p["screen"] == "허용 범위" else "orange-9",
                        )
                        ui.label(
                            f"{options[pair.value]} · 대여 실패 감소 {p['better_days']}/{p['valid_days']}일"
                            f" · 증가 {p['worse_days']}일 · 추가 이동 변화 {_number(p['extra_seconds'], '+.2f')}초/건"
                        )
                        if p["reason"]:
                            ui.label(p["reason"]).classes("text-orange-900")
                    ui.label(
                        "실패율·승인액은 비교 정책에서 기준을 뺀 값입니다. 거리 절감은 양수가 개선입니다."
                    ).classes("subtle")
                graphs.clear()
                bar, scatter = plots(rows, prices, measure.value, resource.value)
                with graphs:
                    for title, chart, marker in (
                        (RATES[measure.value], bar, "matrix-bars"),
                        (
                            f"{resources[resource.value]} × {RATES[measure.value]}",
                            scatter,
                            "matrix-scatter",
                        ),
                    ):
                        with ui.column().classes("dashboard-card w-full gap-1"):
                            ui.label(title).classes("font-bold")
                            ui.echart(chart).classes("w-full").style(
                                "height:260px"
                            ).mark(marker)
                            if marker == "matrix-scatter":
                                text = (
                                    "승인액 전액 사용과 거리 단가를 가정한 모의 비용입니다."
                                    if resource.value in prices
                                    else "두 지표를 모두 산출한 정책만 표시합니다."
                                )
                                ui.label(text).classes("subtle")

            for control in (measure, resource, pair):
                control.on_value_change(update)
            update()

    scenario.on_value_change(render)
    render()
