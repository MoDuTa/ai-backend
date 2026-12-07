"""Render live training progress and saved Model C comparisons."""

from asyncio import Lock
from collections.abc import Awaitable, Callable
from pathlib import Path

from nicegui import run, ui

from ai_backend.training.inventory_benchmarks import METHODS
from ai_backend.training.model_c_data import TARGET_BASIS_LABELS
from ai_backend.training.run_history import HISTORY_ERRORS, list_training_failures
from ai_backend.training.train_model_c import MODEL_LABELS, Progress

TRAINING_STEPS = {
    "data": ("데이터 검증", "rule"),
    "fit": ("모델 4개 학습", "model_training"),
    "score": ("검증 지표와 기준 모델 계산", "analytics"),
    "save": ("모델·검증 결과 저장", "save"),
}
INVENTORY_LABELS = {
    "model_c": "모델 C",
    "persistence": "현재 재고 유지",
    "historical": "평소 이용량 반영",
}
PERIOD_LABELS = {
    "overnight": "새벽",
    "morning": "출근 시간대",
    "evening": "퇴근 시간대",
    "other": "기타 시간대",
}


def progress_panel() -> Callable[[Progress], None]:
    badges = {}
    active_stage = None
    with ui.element("section").classes("dashboard-card"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>작업 진행</h2>")
            state = ui.badge("대기", color="blue-grey-2", text_color="blue-grey-10")
        with ui.element("div").classes("steps"):
            for key, (label, icon) in TRAINING_STEPS.items():
                with ui.element("div").classes("step-row"):
                    with ui.element("div").classes("step-icon"):
                        ui.icon(icon, size="19px")
                    ui.label(label).classes("step-name")
                    badges[key] = ui.label("대기").classes("subtle")
        with ui.column().classes("w-full gap-2 training-state"):
            with ui.row().classes("w-full justify-between items-center gap-2"):
                ui.label("모델 C 학습").classes("font-semibold")
                counter = ui.label("0 / 4").classes("subtle")
            bar = ui.linear_progress(value=0, show_value=False).classes("w-full")
            message = ui.label("학습 월과 검증 기간을 선택하세요.").classes(
                "subtle break-words"
            )
            message.props('aria-live="polite"')

    def update(progress: Progress) -> None:
        nonlocal active_stage
        stage = progress.stage
        if stage in TRAINING_STEPS:
            active_stage = stage
        state.set_text({"done": "완료", "error": "실패"}.get(stage, "실행 중"))
        counter.set_text(f"{progress.fitted} / 4")
        bar.set_value(progress.fraction)
        message.set_text(progress.message)
        for index, (key, badge) in enumerate(badges.items()):
            if stage == "done":
                badge.set_text("완료")
            elif key == active_stage:
                badge.set_text("실패" if stage == "error" else "실행 중")
            elif active_stage and index < list(TRAINING_STEPS).index(active_stage):
                badge.set_text("완료")
            else:
                badge.set_text("대기")

    return update


def training_failure_history(directory: Path) -> Callable[[], Awaitable[None]]:
    load_lock = Lock()
    stage_labels = {key: label for key, (label, _) in TRAINING_STEPS.items()}
    stage_labels["tracking"] = "MLflow 기록"
    with ui.element("section").classes("dashboard-card col-span-full"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>학습 실패 기록</h2>")
            refresh = ui.button("새로고침", icon="refresh").props("flat no-caps")
        feedback = ui.label().classes("subtle").props('role="status"')
        feedback.set_visibility(False)
        table = (
            ui.table(
                columns=[
                    {"name": key, "field": key, "label": label, "align": "left"}
                    for key, label in (
                        ("failed_at", "실패 시각 (KST)"),
                        ("run_id", "모두타 실행 ID"),
                        ("stage", "실패 단계"),
                        ("summary", "오류 요약"),
                    )
                ],
                rows=[],
                row_key="mlflow_run_id",
                pagination=10,
            )
            .classes("w-full")
            .props('flat wrap-cells no-data-label="저장된 학습 실패가 없습니다."')
        )
        table.set_visibility(False)

    async def reload() -> None:
        async with load_lock:
            refresh.disable()
            try:
                failures = await run.io_bound(list_training_failures, directory)
            except HISTORY_ERRORS:
                feedback.set_text("로컬 MLflow에서 학습 실패 기록을 읽지 못했습니다.")
                feedback.set_visibility(True)
                return
            finally:
                refresh.enable()
            table.rows = [
                {
                    "mlflow_run_id": failure.mlflow_run_id,
                    "run_id": failure.run_id,
                    "failed_at": failure.failed_at.strftime("%Y-%m-%d %H:%M:%S")
                    if failure.failed_at is not None
                    else "미기록",
                    "stage": stage_labels.get(failure.stage, "미기록"),
                    "summary": failure.summary or "오류 요약 미기록",
                }
                for failure in failures
            ]
            table.set_visibility(True)
            feedback.set_visibility(False)

    refresh.on_click(reload)
    return reload


def formatted(value: float | None, unit: str = "") -> str:
    return f"{value:.2f}{unit}" if value is not None else "산출 불가"


def inventory_details(comparison: dict) -> None:
    overall = comparison["overall"]
    coverage = formatted(overall["observation_coverage_pct"], "%")
    ui.label(
        f"양쪽 정각 실측 {overall['observed_samples']:,} / "
        f"{overall['candidate_samples']:,}행 · 확보율 {coverage}"
    ).classes("text-sm")
    if not overall["samples"]:
        ui.label(
            "양쪽 정각 실측과 평소 이용량이 모두 있는 공통 표본이 없습니다."
        ).classes("subtle")
        return
    ui.label(f"세 방법의 공통 표본 {overall['samples']:,}행").classes("font-semibold")
    columns = [
        {"name": key, "label": title, "field": key, "align": "left"}
        for key, title in (
            ("method", "예측 방법"),
            ("mae", "MAE (대)"),
            ("rmse", "RMSE (대)"),
            ("bias", "평균 편향 (대)"),
            ("gain", "이 기준 대비 모델 C 개선율"),
        )
    ]
    ui.table(
        columns=columns,
        rows=[
            {
                "method": INVENTORY_LABELS[method],
                **{
                    key: formatted(overall[method][key])
                    for key in ("mae", "rmse", "bias")
                },
                "gain": formatted(overall["improvement_pct"][method], "%")
                if method != "model_c"
                else "—",
            }
            for method in METHODS
        ],
        row_key="method",
    ).props("flat bordered dense").classes("w-full")
    with ui.expansion("시간대별 공통 표본과 MAE", icon="schedule").classes("w-full"):
        for period, title in PERIOD_LABELS.items():
            row = comparison["periods"][period]
            details = " · ".join(
                f"{INVENTORY_LABELS[method]} {formatted(row[method]['mae'], '대')}"
                for method in METHODS
            )
            ui.label(f"{title} · {row['samples']:,}행 · {details}").classes("text-sm")


def monthly_mae_series(
    report: dict, label: str, months: list[str], metric: str, *, common: bool = False
) -> list[dict]:
    if common:
        comparison = report.get("inventory_comparison")
        if not comparison or not comparison["overall"]["samples"]:
            return []
        return [
            {
                "name": f"공통 표본 · {INVENTORY_LABELS[method]} · {label}",
                "type": "line",
                "lineStyle": {"type": "solid" if method == "model_c" else "dashed"},
                "data": [
                    comparison["monthly"].get(month, {}).get(method, {}).get("mae")
                    for month in months
                ],
            }
            for method in METHODS
        ]
    if metric == "inventory_60":
        label = f"전체 실측 표본 · {label}"
    return [
        {
            "name": label,
            "type": "line",
            "data": [
                report["monthly"].get(month, {}).get(metric, {}).get("mae")
                for month in months
            ],
        }
    ]


def comparison_panel(
    reports: dict[str, dict],
    labels: dict[str, str],
    latest: str | None = None,
) -> None:
    with ui.element("section").classes("w-full dashboard-card comparison-card"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>모델 비교</h2>")
        if not reports:
            ui.label(
                "저장된 지표를 불러오거나 검증을 실행하면 MAE가 표시됩니다."
            ).classes("subtle")
            return
        labels = {
            key: f"{label} · {TARGET_BASIS_LABELS.get(reports[key].get('target_basis'), '정답 기준 미기록')}"
            for key, label in labels.items()
        }
        initial = latest if latest in reports else next(iter(reports))
        initial_inventory = (
            reports[initial]
            .get("inventory_comparison", {})
            .get("overall", {})
            .get("samples", 0)
            > 0
        )
        selected_runs = (
            ui.select(
                labels,
                value=[initial],
                label="학습 실행",
                multiple=True,
            )
            .props("outlined dense use-chips options-dense")
            .classes("w-full")
        )
        basis_notice = (
            ui.label()
            .classes("w-full rounded bg-amber-50 px-3 py-2 text-sm text-amber-950")
            .props('role="status"')
        )
        with ui.row().classes("w-full items-center justify-between gap-2"):
            metric = ui.toggle(
                {"rental": "대여량", "return": "반납량", "inventory": "실측 재고"},
                value="inventory" if initial_inventory else "rental",
            ).props("dense no-caps")
            horizon = ui.toggle(
                {30: "30분", 60: "60분"}, value=60 if initial_inventory else 30
            ).props("dense no-caps")
        inventory_sample = ui.toggle(
            {"all": "전체 실측 표본", "common": "기준 비교 공통 표본"},
            value="common" if initial_inventory else "all",
        ).props("dense no-caps")
        summary = ui.label().classes("subtle")
        chart = ui.echart(
            {
                "animation": False,
                "tooltip": {"trigger": "axis"},
                "legend": {"bottom": 0, "type": "scroll"},
                "grid": {"top": 18, "right": 17, "bottom": 54, "left": 44},
                "xAxis": {"type": "category", "data": []},
                "yAxis": {"type": "value", "min": 0},
            }
        ).classes("w-full h-[245px] overflow-hidden")
        overall = ui.column().classes("w-full gap-2")

        def refresh_chart() -> None:
            selected = [key for key in selected_runs.value or [] if key in reports]
            bases = {reports[run].get("target_basis") for run in selected}
            notice = ""
            if len(bases - {None}) > 1:
                notice = (
                    "선택한 실행의 정답 기준이 달라 대여·반납 MAE의 평가 표본이 다를 수 있습니다. "
                    "수치를 직접 비교할 때 주의하세요."
                )
            elif len(selected) > 1 and None in bases:
                notice = "정답 기준이 미기록인 실행이 있어 평가 표본의 기준을 확인할 수 없습니다."
            basis_notice.set_text(notice)
            basis_notice.set_visibility(bool(notice))
            mode, minutes = metric.value, horizon.value
            key = "inventory_60" if mode == "inventory" else f"{mode}_0_{minutes}"
            months = sorted(
                {month for run in selected for month in reports[run]["monthly"]}
            )
            show_inventory = mode != "inventory" or minutes == 60
            inventory_sample.set_visibility(mode == "inventory" and show_inventory)
            use_common = mode == "inventory" and inventory_sample.value == "common"
            chart.options["xAxis"]["data"] = months
            series = [
                item
                for run in (selected if show_inventory else ())
                for item in monthly_mae_series(
                    reports[run], labels[run], months, key, common=use_common
                )
            ]
            chart.options["series"] = series
            chart.update()
            overall.clear()
            if not selected:
                summary.set_text("비교할 학습 실행을 선택하세요.")
                return
            if not show_inventory:
                summary.set_text(
                    "실측 재고 비교는 정각에서 다음 정각까지의 60분 예측에 제공돼요."
                )
                return
            if mode != "inventory":
                summary.set_text("검증 월별 평균 절대 오차(MAE)")
            elif use_common and not series:
                summary.set_text(
                    "선택한 실행에 기준 모델과 비교할 공통 표본이 없습니다."
                )
            else:
                sample = "기준 비교 공통 표본" if use_common else "전체 실측 표본"
                summary.set_text(f"검증 월별 MAE · {sample}")
            with overall:
                for run in selected:
                    report = reports[run]
                    score = report["overall"][key]
                    value = score["mae"]
                    text = (
                        f"{value:.3f}대 · {score['samples']:,}행"
                        if value is not None
                        else "평가 가능한 관측 없음"
                    )
                    if mode == "inventory" and value is not None:
                        text = f"전체 실측 표본 MAE {text}"
                    ui.label(f"{labels[run]} · {text}").classes(
                        "font-semibold break-words"
                    )
                    if mode == "inventory":
                        if comparison := report.get("inventory_comparison"):
                            inventory_details(comparison)
                        if notes := report.get("inventory_notes"):
                            with ui.expansion("평가 입력 확인", icon="info").classes(
                                "w-full"
                            ):
                                for note in notes:
                                    ui.label(str(note)).classes("subtle break-all")
                    with ui.expansion("구간별 모델 MAE", icon="analytics").classes(
                        "w-full"
                    ):
                        for target, title in MODEL_LABELS.items():
                            model_score = report["overall"][target]
                            mae = model_score["mae"]
                            value = (
                                f"{mae:.3f}대 · {model_score['samples']:,}행"
                                if mae is not None
                                else "평가 가능한 관측 없음"
                            )
                            ui.label(f"{title} · {value}")

        def change_metric() -> None:
            if metric.value == "inventory":
                horizon.set_value(60)
            horizon.set_enabled(metric.value != "inventory")
            refresh_chart()

        selected_runs.on_value_change(refresh_chart)
        metric.on_value_change(change_metric)
        horizon.on_value_change(refresh_chart)
        inventory_sample.on_value_change(refresh_chart)
        change_metric()
