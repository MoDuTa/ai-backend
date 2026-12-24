"""워크플로우 대기열의 지역별 실험 비교표. 순위는 학습 시 검증 결과만 사용한다."""

import math
import sqlite3
from collections.abc import Callable
from pathlib import Path

from nicegui import run, ui

from ai_backend.features.regions import SEOUL
from ai_backend.flows.rolling_validation import fold_count
from ai_backend.flows.workflow_comparison import ExperimentResult, group_results
from ai_backend.training.model_c_metrics import target_average
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.training_settings import ALGORITHM_LABELS
from ai_backend.ui.model_c_results import EVALUATION_METRICS, comparable_flow_scores
from ai_backend.ui.workflow_queue_panel import STATUS, QueuePanel


def _number(value):
    return "—" if value is None else f"{value:.4f}"


def _inventory(report, minutes):
    key = f"inventory_{minutes}"
    score = report.get("overall", {}).get(key, {})
    if not score.get("samples"):
        return "—"
    value = _number(score.get("mae"))
    monthly = report.get("monthly", {})
    months = report.get("evaluation_months") or monthly
    counts = [monthly.get(m, {}).get(key, {}).get("samples", 0) for m in months]
    if report.get("period_issue") or not all(counts) or sum(counts) != score["samples"]:
        return f"{value} (부분)"
    return value


def comparison_rows(results: tuple[ExperimentResult, ...], metric: str, baseline: str):
    """실험 제목과 관계없이 실행 ID로 비교한다. 동점은 반올림 전 값으로 판정한다."""
    reports = {r.entry.workflow_id: r.report for r in results if r.report}
    scores, note = comparable_flow_scores(reports, metric)
    folds = fold_count(results[0].entry.group_id) if results else None
    if folds:
        scores = []
    elif len({r.versions for r in results if r.report}) > 1:
        scores, note = (
            [],
            "학습·검증 데이터 버전이나 기간이 달라 순위와 개선율을 표시하지 않습니다.",
        )
    ranks = {}
    previous = None
    rank = 0
    for index, (key, value) in enumerate(scores, 1):
        if value != previous:
            rank = index
        ranks[key] = rank
        previous = value
    reference = dict(scores).get(baseline)
    if not reports:
        note = "검증 결과가 있는 완료 실험이 없습니다."
    elif scores and reference is None:
        note = "기준 실험에 비교 가능한 점수가 없습니다. 다른 기준 실험을 선택하세요."
    elif reference == 0:
        note = "기준 오차가 0이므로 개선율을 계산할 수 없습니다."

    rows = []
    values = []
    for result in results:
        entry = result.entry
        key = entry.workflow_id
        report = result.report or {}
        overall = (
            {} if report.get("selection_unavailable_reason") else report.get("overall", {})
        )
        value = target_average(
            overall, metric, PredictionHorizon(report.get("max_minutes", 60))
        )
        if value is not None and math.isfinite(value) and not report.get("period_issue"):
            values.append(value)
        gain = "—"
        if key in ranks and reference:
            change = (reference - value) / reference * 100
            if math.isfinite(change):
                gain = "기준" if key == baseline else f"{change:+.2f}%"
        rows.append(
            {
                "id": key,
                "rank": ranks.get(key, "—"),
                "title": f"#{entry.id} · {entry.title}",
                "algorithm": ALGORITHM_LABELS.get(entry.algorithm, entry.algorithm),
                "state": result.issue or STATUS[result.status],
                "features": result.columns or "—",
                "score": _number(value),
                "gain": gain,
                "demand": _number(
                    target_average(overall, "mae", PredictionHorizon(30))
                ),
                "stock60": _inventory(report, 60),
                "stock120": _inventory(report, 120),
                "duration": "—" if result.seconds is None else f"{result.seconds:,.2f}",
            }
        )
    rows.sort(key=lambda row: ranks.get(row["id"], len(results) + 1))
    if folds:
        note = f"기간별 검증 {len(values)}/{folds}회 · 모든 회차에 유효한 점수가 있어야 집계합니다."
        if len(values) == len(results) == folds:
            note = (
                f"{folds}회 검증 · {metric.upper()} 회차별 단순 평균 {sum(values)/folds:.4f}"
                f" · 최대 오차 점수 {max(values):.4f} · 기간별 점수는 순위에서 제외합니다."
            )
    return rows, note


class WorkflowComparison:
    def __init__(self, queue: QueuePanel, models: Path, labels: Callable):
        self.queue, self.models, self.labels = queue, models, labels
        self.results = ()
        self.revision = 0
        self.seen = self.loaded = self.requested = None
        with ui.element("section").classes("dashboard-card col-span-full min-w-0"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.html("<h2>실험별 성능 비교</h2>").classes("catalog-title")
                ui.button("비교 새로고침", icon="refresh", on_click=self.reload).props(
                    "flat no-caps"
                )
            with ui.row().classes("w-full items-center gap-3"):
                self.group = (
                    ui.select({}, label="실험 그룹")
                    .classes("min-w-56 flex-1")
                    .props("outlined dense")
                    .mark("comparison-group")
                )
                self.metric = (
                    ui.select(EVALUATION_METRICS, value="mae", label="순위 지표")
                    .classes("w-32")
                    .props("outlined dense")
                    .mark("workflow-comparison-metric")
                )
                self.baseline = (
                    ui.select({}, label="기준 실험")
                    .classes("min-w-56 flex-1")
                    .props("outlined dense")
                    .mark("comparison-baseline")
                )
            self.note = (
                ui.label("같은 그룹에 두 실험 이상 등록하면 검증 결과가 표시됩니다.")
                .classes("subtle")
                .props('role="status"')
            )
            self.content = ui.column().classes("w-full min-w-0 gap-2")
        self.group.on_value_change(self.choose)
        self.metric.on_value_change(self.draw)
        self.baseline.on_value_change(self.draw)
        ui.timer(2, self.poll, immediate=True)

    async def poll(self):
        # 대기열의 표시 내용이 바뀐 때만 다시 조회한다. 탭을 닫으면 조회하지 않는다.
        if (
            self.queue.is_current()
            and self.queue.is_visible()
            and self.queue.available
            and self.seen is not self.queue.entries
            and (self.queue.entries or self.results)
        ):
            await self.refresh(self.requested)

    def load(self, selected):
        queue = self.queue.store
        if queue is None:
            return {}, None, ()
        groups = queue.comparison_groups(self.queue.region)
        if selected not in groups:
            selected = next(iter(groups), None)
        results = (
            group_results(queue, self.models, self.queue.region, selected)
            if selected
            else ()
        )
        return groups, selected, results

    async def reload(self):
        if await self.queue.refresh():
            self.seen = self.queue.entries
            await self.refresh()

    async def choose(self):
        if self.group.value != self.requested:
            await self.refresh()

    async def refresh(self, preferred: str | None = None):
        self.revision += 1
        revision = self.revision
        self.seen = self.queue.entries
        self.requested = selected = preferred or self.group.value
        if selected != self.loaded:
            self.results = ()
            self.content.clear()
            self.note.set_text("실험 기록 조회 중")
        try:
            data = await run.io_bound(self.load, selected)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            if revision == self.revision and not self.content.is_deleted:
                self.results = ()
                self.requested = None
                self.content.clear()
                self.note.set_text(
                    "실험 기록을 읽지 못했습니다. 대기열을 확인하고 다시 조회하세요."
                )
            return
        if not data or self.content.is_deleted or revision != self.revision:
            return
        previous = self.loaded
        groups, self.loaded, self.results = data
        self.requested = self.loaded
        self.group.set_options(groups, value=self.loaded)
        if self.results and self.loaded != previous:
            metric = self.results[0].metric
            self.metric.set_value(metric if metric in EVALUATION_METRICS else "mae")
        choices = {
            r.entry.workflow_id: f"#{r.entry.id} · {r.entry.title}"
            for r in self.results
        }
        reference = (
            self.baseline.value
            if self.baseline.value in choices
            else next(iter(choices), None)
        )
        self.baseline.set_options(choices, value=reference)
        self.draw()

    def draw(self):
        self.content.clear()
        if not self.results:
            self.note.set_text(
                "같은 그룹에 두 실험 이상 등록하면 검증 결과가 표시됩니다."
            )
            return
        rows, note = comparison_rows(
            self.results, self.metric.value, self.baseline.value
        )
        self.note.set_text(
            note
            or "학습 시 검증 점수가 낮을수록 좋습니다. 개선율이 양수이면 기준 실험보다 오차가 작습니다."
        )
        titles = {
            "rank": "순위",
            "title": "실험",
            "score": "평균 " + self.metric.value.upper(),
            "gain": "개선율",
            "features": "입력 열 수",
            "demand": "30분 수요 MAE",
        }
        horizons = [r.report["max_minutes"] for r in self.results if r.report]
        if self.queue.region == SEOUL:
            for minutes in (60, 120):
                if max(horizons, default=0) >= minutes:
                    titles[f"stock{minutes}"] = f"{minutes}분 재고 MAE"
        titles.update(
            duration="학습 단계(초)",
            algorithm="알고리즘",
            state="상태",
            groups="학습 피처",
        )
        features = {r.entry.workflow_id: r.groups for r in self.results}
        for row in rows:
            groups = features[row["id"]]
            row["groups"] = "—" if groups is None else self.labels(groups)
        columns = [
            {
                "name": key,
                "field": key,
                "label": label,
                "align": "left"
                if key in ("title", "groups", "algorithm", "state")
                else "right",
            }
            for key, label in titles.items()
        ]
        with self.content:
            count = sum(r.report is not None for r in self.results)
            ui.label(f"검증 결과 {count} / {len(rows)}개 · {self.loaded}").classes(
                "subtle break-all"
            )
            ui.table(columns=columns, rows=rows, row_key="id").props(
                "flat bordered dense"
            ).classes("w-full max-h-96").mark("experiment-scores")
            ui.label(
                "순위는 전체 구간의 대여·반납 모델에 같은 가중치를 줘서 계산합니다. "
                "30분 수요는 첫 구간 대여·반납 MAE의 평균입니다. "
                "값을 계산하거나 비교할 수 없는 칸은 — 로 표시합니다."
            ).classes("subtle")
