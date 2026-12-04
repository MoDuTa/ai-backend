"""Render live training progress and saved Model C comparisons."""

from collections.abc import Callable

from nicegui import ui

from ai_backend.training.model_c_data import TARGET_BASIS_LABELS
from ai_backend.training.train_model_c import MODEL_LABELS, Progress


def progress_panel() -> Callable[[Progress], None]:
    steps = {
        "data": ("데이터 검증", "rule"),
        "fit": ("모델 4개 학습", "model_training"),
        "score": ("검증 MAE 계산", "analytics"),
        "save": ("모델·검증 결과 저장", "save"),
    }
    badges = {}
    active_stage = None
    with ui.element("section").classes("dashboard-card"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>작업 진행</h2>")
            state = ui.badge("대기", color="blue-grey-2", text_color="blue-grey-10")
        with ui.element("div").classes("steps"):
            for key, (label, icon) in steps.items():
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
        if stage in steps:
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
            elif active_stage and index < list(steps).index(active_stage):
                badge.set_text("완료")
            else:
                badge.set_text("대기")

    return update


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
        selected_runs = (
            ui.select(
                labels,
                value=[latest if latest in reports else next(iter(reports))],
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
                value="rental",
            ).props("dense no-caps")
            horizon = ui.toggle({30: "30분", 60: "60분"}, value=30).props(
                "dense no-caps"
            )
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
            chart.options["xAxis"]["data"] = months
            chart.options["series"] = [
                {
                    "name": labels[run],
                    "type": "line",
                    "data": [
                        reports[run]["monthly"].get(month, {}).get(key, {}).get("mae")
                        for month in months
                    ],
                    "showSymbol": True,
                }
                for run in selected
                if show_inventory
            ]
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
            summary.set_text("검증 월별 평균 절대 오차(MAE)")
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
                    ui.label(f"{labels[run]} · {text}").classes(
                        "font-semibold break-words"
                    )
                    if mode == "inventory" and report.get("inventory_notes"):
                        ui.label("일부 월의 정각 재고 파일을 읽지 못했습니다.").classes(
                            "subtle"
                        )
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

        selected_runs.on_value_change(refresh_chart)
        metric.on_value_change(refresh_chart)
        horizon.on_value_change(refresh_chart)
        refresh_chart()
