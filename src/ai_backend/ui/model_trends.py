"""성능 검증에서 조회한 학습 기록을 재사용하는 지역별 추이 화면."""

from collections import Counter
from collections.abc import Callable
from datetime import UTC
from functools import partial
from math import ceil, floor

from nicegui import ui

from ai_backend.features.regions import SEOUL
from ai_backend.features.registry import DAEJEON_LABELS
from ai_backend.training.feature_selection import SEOUL_TRAINING_LABELS
from ai_backend.training.model_catalog import ALGORITHMS, ModelRun
from ai_backend.training.model_trends import Point, improvement, timeline
from ai_backend.ui.data_workspace import COLUMN_MEANINGS

COLORS = {
    "lightgbm": "#008875",
    "xgboost": "#5264d9",
    "catboost": "#b86c0a",
    "random_forest": "#a35192",
}
FLOWS = {"rental": "대여량", "return": "반납량", "inventory": "재고"}


def period(months):
    if len(months) < 2:
        return next(iter(months), "미기록")
    start, end = min(months), max(months)
    count = 12 * (int(end[:4]) - int(start[:4])) + int(end[-2:]) - int(start[-2:]) + 1
    return (
        f"{start} ~ {end}"
        if count == len(months)
        else f"{start} 외 {len(months) - 1}개월"
    )


def changes(current: ModelRun, previous: ModelRun):
    if current.training_months != previous.training_months:
        yield f"학습 기간  {period(previous.training_months)} → {period(current.training_months)}"
    groups_known = (
        current.training_features is not None and previous.training_features is not None
    )
    labels = SEOUL_TRAINING_LABELS if current.region == SEOUL else DAEJEON_LABELS
    for label, left, right in (
        ("추가", current, previous),
        ("제외", previous, current),
    ):
        groups = (
            sorted(set(left.training_features) - set(right.training_features))
            if groups_known
            else []
        )
        keys = groups or sorted(set(left.columns) - set(right.columns))
        if keys:
            lookup = labels if groups else COLUMN_MEANINGS
            names = ", ".join(lookup.get(k, k) for k in keys[:2])
            rest = f" 외 {len(keys) - 2}개" if len(keys) > 2 else ""
            yield f"피처 {label}  {names}{rest}"
    before, after = (m.manifest.get("training_settings") for m in (previous, current))
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            if before.get(key) != after.get(key):
                yield f"{key}  {before.get(key, '—')} → {after.get(key, '—')}"
    else:
        yield "이전 설정과 비교할 정보가 부족합니다."


def _delta(delta: float | None, *, percent=False):
    if delta is None:
        ui.label("—").classes("subtle")
        return
    if percent:
        text = f"{delta:+.1f}%"
    else:
        text = f"{delta:+.3f}"
    better = delta > 0 if percent else delta < 0
    color = "#007c68" if better else "#b53c48" if delta else "#516962"
    ui.label(text).style(f"font-weight: 700; color: {color}")


def _sparkline(points):
    values = [p.score for p in points[-16:]]
    low, high = min(values), max(values)
    coords = " ".join(
        f"{2 + 96 * i / (len(values) - 1):.1f},{28 - 25 * (v - low) / (high - low):.1f}"
        if high > low
        else f"{2 + 96 * i / (len(values) - 1):.1f},15"
        for i, v in enumerate(values)
    )
    # Only locally computed numeric coordinates enter the inline SVG.
    ui.html(
        '<svg viewBox="0 0 100 32" aria-hidden="true">'
        f'<polyline points="{coords}" fill="none" stroke="currentColor" '
        'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        sanitize=False,
    ).classes("trend-spark")


def chart_options(lines: dict[str, list[Point]], focus: Point, comparable: bool):
    series = []
    for algo, points in lines.items():
        color = COLORS[algo]
        data = []
        for p in points:
            # ModelRun.created is KST. Display the same wall-clock time in every browser.
            stamp = p.created.replace(tzinfo=UTC).timestamp() * 1000
            data.append(
                {
                    "value": [stamp, p.score],
                    "symbolSize": 13 if p is focus else 8,
                    "itemStyle": {
                        "borderColor": "#fff",
                        "borderWidth": 2 if p is focus else 1,
                    },
                }
            )
        series.append(
            {
                "name": ALGORITHMS[algo],
                "type": "line" if comparable else "scatter",
                "symbol": "circle",
                "showAllSymbol": True,
                "data": data,
                "color": color,
                "z": 3 if algo == focus.model.algorithm else 2,
                "lineStyle": {"width": 3 if algo == focus.model.algorithm else 2},
            }
        )
    bounds = {}
    if comparable and focus.baseline is not None:
        values = [p.score for entries in lines.values() for p in entries]
        padding = max(0.001, max(abs(focus.baseline - y) for y in values) * 0.08)
        scale = 10 if padding >= 0.1 else 100 if padding >= 0.01 else 1000
        bounds = {
            "min": max(
                0, floor((min(*values, focus.baseline) - padding) * scale) / scale
            ),
            "max": ceil((max(*values, focus.baseline) + padding) * scale) / scale,
        }
        series[0]["markLine"] = {
            "symbol": "none",
            "silent": True,
            "label": {"show": False},
            "lineStyle": {"type": "dashed", "color": "#81958e"},
            "data": [{"yAxis": focus.baseline}],
        }
    return {
        "animation": False,
        "useUTC": True,
        "tooltip": {"trigger": "axis", "renderMode": "richText", "confine": True},
        "grid": {"left": 8, "right": 30, "bottom": 6, "top": 16, "containLabel": True},
        "xAxis": {
            "type": "time",
            "boundaryGap": ["4%", "4%"],
            "splitNumber": 5,
            "axisLine": {"show": False},
            "axisTick": {"show": False},
            "axisLabel": {
                "hideOverlap": True,
                "color": "#567069",
                "formatter": "{MM}/{dd}\n{HH}:{mm}",
            },
        },
        "yAxis": {
            **bounds,
            "type": "value",
            "scale": True,
            "axisLabel": {"color": "#567069"},
            "splitLine": {"lineStyle": {"color": "#e4ede9"}},
        },
        "series": series,
    }


class ModelTrends:
    def __init__(self, region: str, open_model: Callable[[ModelRun], None]):
        self.region = region
        self.open_model = open_model
        self.root = ui.column().classes("w-full gap-3 model-trends")
        self.flow, self.minutes, self.metric = "rental", 60, "mae"
        self.cohort = self.focus = None
        self.only = self.paired = False
        self.limit = 5

    def update(self, records: list[tuple[ModelRun, dict]]):
        self.records = records
        self.render()

    def _change(self, key, event):
        setattr(self, key, event.value)
        if self.flow == "inventory" and self.minutes == 30:
            self.minutes = 60
        self.limit = 5
        self.render()

    def _pick(self, point):
        self.focus = point.model.identity
        self.render()

    def _toggle(self):
        self.only = not self.only
        self.render()

    def _more(self):
        self.limit = 5 if self.limit >= self.count else self.limit + 15
        self.render()

    def render(self):
        self.root.clear()
        if not self.records:
            return
        points = timeline(
            self.records,
            self.region,
            self.flow,
            self.minutes,
            self.metric,
            paired=self.paired,
        )
        groups = Counter(p.cohort for p in reversed(points) if p.cohort)
        scopes = {"all": f"전체 기록 · 개별 점수 {len(points)}건"}
        for p in reversed(points):
            if p.cohort and p.cohort not in scopes:
                scopes[p.cohort] = (
                    f"{period(p.model.validation_months)} · {p.policy} · "
                    f"최대 {p.model.horizon.max_minutes}분 · 표본 {p.samples:,} · "
                    f"{p.cohort[:7]} · 실행 {groups[p.cohort]}건"
                )
        if self.cohort not in scopes:
            self.cohort = (
                max(groups, key=groups.get)
                if max(groups.values(), default=0) > 1
                else "all"
            )
        comparable = self.cohort != "all"
        visible = [p for p in points if not comparable or p.cohort == self.cohort]
        with self.root:
            self._controls(scopes)
            if not visible:
                ui.label("이 조건으로 저장된 학습 시 검증 점수가 없습니다.").classes(
                    "subtle"
                )
                return
            focus = next(
                (p for p in visible if p.model.identity == self.focus), visible[-1]
            )
            self.focus = focus.model.identity
            lines = {
                a: [p for p in visible if p.model.algorithm == a] for a in ALGORITHMS
            }
            selected = lines[focus.model.algorithm]
            self.count = len(selected)
            self.unit = "대" if self.flow == "inventory" else "건"
            self.rule = "재고 유지" if self.flow == "inventory" else "56일 평균"
            with ui.element("div").classes("trend-cards"):
                for algo, entries in lines.items():
                    self._card(algo, entries, focus, comparable)
            with ui.element("div").classes("trend-layout"):
                shown = {
                    a: v
                    for a, v in lines.items()
                    if v and (not self.only or v is selected)
                }
                self._plot(shown, focus, comparable)
                self._detail(selected, focus, comparable)
            self._history(selected, focus, comparable)

    def _controls(self, scopes):
        flows = dict(FLOWS)
        if self.region != SEOUL:
            flows.pop("inventory")
        times = {60: "60분", 120: "120분"}
        if self.flow != "inventory":
            times = {30: "30분", **times}
        with ui.row().classes("w-full items-center gap-2"):
            ui.label("모델 성능 추이").classes("text-xl font-bold mr-auto")
            ui.select(
                flows, value=self.flow, on_change=partial(self._change, "flow")
            ).props('outlined dense aria-label="추이 예측 대상"').classes("w-28").mark(
                "trend-flow"
            )
            ui.toggle(
                times, value=self.minutes, on_change=partial(self._change, "minutes")
            ).props("unelevated no-caps").mark("trend-minutes")
            ui.select(
                {"mae": "MAE", "rmse": "RMSE"},
                value=self.metric,
                on_change=partial(self._change, "metric"),
            ).props('outlined dense aria-label="추이 오차 지표"').classes("w-28").mark(
                "trend-metric"
            )
        with ui.row().classes("w-full items-center gap-2"):
            ui.select(
                scopes,
                value=self.cohort,
                label="학습 시 검증 조건",
                on_change=partial(self._change, "cohort"),
            ).props("outlined dense").style("flex:1 1 380px; min-width:0").mark(
                "trend-cohort"
            )
            ui.checkbox(
                "기준선 공통 표본",
                value=self.paired,
                on_change=partial(self._change, "paired"),
            ).mark("trend-paired")
        if self.cohort == "all":
            ui.label(
                "전체 기록은 검증 조건이 섞일 수 있어 점으로 표시합니다. "
                "같은 검증 조건을 고르면 추이와 직전 대비 변화를 볼 수 있습니다."
            ).classes("subtle")

    def _card(self, algo, entries, focus, comparable):
        with (
            ui.element("button")
            .classes("trend-card")
            .style(f"--algo:{COLORS[algo]}")
            .props(f'aria-pressed="{str(focus.model.algorithm == algo).lower()}"')
            .mark(f"trend-{algo}") as card
        ):
            ui.label(ALGORITHMS[algo]).classes("trend-algo")
            if not entries:
                card.props("disabled")
                ui.label("기록 없음").classes("subtle")
                return
            last = entries[-1]
            card.on("click", partial(self._pick, last))
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label(f"{last.score:.3f} {self.unit}").classes("trend-score")
                if comparable and len(entries) > 1:
                    _sparkline(entries)
            with ui.row().classes("items-center gap-2"):
                ui.label(f"최근 {last.created:%m/%d %H:%M}").classes("subtle")
                if comparable and len(entries) > 1:
                    _delta(last.score - entries[-2].score)

    def _plot(self, lines, focus, comparable):
        def select_point(e):
            if e.component_type == "series":
                self._pick(list(lines.values())[e.series_index][e.data_index])

        with ui.element("section").classes("dashboard-card trend-plot"):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.label(
                    f"{self.minutes}분 {FLOWS[self.flow]} · {self.metric.upper()} "
                    f"({self.unit})"
                ).classes("font-bold text-base")
                if comparable and focus.baseline is not None:
                    ui.label(f"┄ {self.rule} {focus.baseline:.3f}").classes("subtle")
            ui.echart(
                chart_options(lines, focus, comparable), on_point_click=select_point
            ).classes("w-full").style("height:284px").mark("trend-chart")
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label("학습 실행 시각 (KST) · 낮을수록 좋음").classes("subtle")
                ui.button(
                    "전체 알고리즘 보기" if self.only else "선택한 모델만 보기",
                    on_click=self._toggle,
                ).props("flat dense no-caps").mark("trend-only")

    def _detail(self, entries, point, comparable):
        model = point.model
        i = entries.index(point)
        with (
            ui.element("aside")
            .classes("dashboard-card trend-detail")
            .props('aria-live="polite"')
        ):
            with ui.row().classes("items-center w-full justify-between gap-1"):
                ui.label(ALGORITHMS[model.algorithm]).classes("trend-algo").style(
                    f"--algo:{COLORS[model.algorithm]}"
                )
                ui.label(f"{point.created:%Y.%m.%d %H:%M}").classes("subtle")
            ui.label(model.title).classes("font-bold break-all").mark("trend-title")
            ui.label(f"{point.score:.3f} {self.unit}").classes("trend-score")
            ui.label(
                f"학습 {period(model.training_months)} · 피처 {len(model.columns)}개"
            ).classes("subtle").tooltip(", ".join(model.training_months) or "미기록")
            ui.label(
                f"검증 {period(model.validation_months)} · {point.policy} · "
                f"표본 {point.samples:,}건"
            ).classes("subtle")
            if comparable and i:
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"직전 {entries[i - 1].score:.3f} → {point.score:.3f}")
                    _delta(point.score - entries[i - 1].score)
                with ui.row().classes("items-center gap-2"):
                    ui.label("첫 실행 대비")
                    _delta(improvement(point.score, entries[0].score), percent=True)
            if point.baseline is not None:
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"{self.rule} {point.baseline:.3f} 대비")
                    _delta(improvement(point.score, point.baseline), percent=True)
            if comparable and i:
                notes = list(changes(model, entries[i - 1].model))
                with ui.column().classes("trend-notes"):
                    ui.label("직전 실행에서 달라진 점").classes("font-bold")
                    for note in notes or ["학습 기간·피처·저장 설정 동일"]:
                        ui.label(note).classes("break-all")
            ui.button(
                "모델 상세 보기",
                icon="arrow_downward",
                on_click=partial(self.open_model, model),
            ).props("flat dense no-caps").mark("trend-open")

    def _history(self, entries, focus, comparable):
        with ui.element("section").classes("dashboard-card w-full gap-2"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(
                    f"{ALGORITHMS[focus.model.algorithm]} 실행 이력 · {len(entries)}건"
                ).classes("font-bold text-base")
                if len(entries) > 5:
                    ui.button(
                        "접기" if self.limit >= len(entries) else "더 보기",
                        on_click=self._more,
                    ).props("flat dense")
            with ui.element("div").classes("trend-table"):
                with ui.element("div").classes("trend-row subtle"):
                    for label in [
                        "실행 시각 ↓",
                        "실행 제목",
                        "검증 월",
                        f"{self.metric.upper()} ({self.unit})",
                        "직전 대비",
                        "기준선 대비",
                    ]:
                        ui.label(label)
                maximum = max(p.score for p in entries) or 1
                for i in reversed(range(len(entries))):
                    p = entries[i]
                    if i < len(entries) - self.limit and p is not focus:
                        continue
                    with (
                        ui.element("button")
                        .classes("trend-row")
                        .props(f'aria-pressed="{str(p is focus).lower()}"')
                        .on("click", partial(self._pick, p))
                        .mark(f"trend-row-{i}")
                    ):
                        ui.label(f"{p.created:%Y.%m.%d %H:%M}")
                        ui.label(p.model.title).classes("truncate").tooltip(
                            p.model.version
                        )
                        ui.label(period(p.model.validation_months))
                        with ui.row().classes("items-center justify-end gap-2"):
                            if comparable:
                                with ui.element("span").classes("trend-track"):
                                    ui.element("span").style(
                                        f"width:{p.score / maximum:.2%};background:{COLORS[p.model.algorithm]}"
                                    )
                            ui.label(f"{p.score:.3f}").classes("font-bold")
                        _delta(
                            p.score - entries[i - 1].score if comparable and i else None
                        )
                        _delta(improvement(p.score, p.baseline), percent=True)
