"""Render live training progress and saved Model C comparisons."""

import math
import re
from asyncio import Lock
from collections.abc import Awaitable, Callable
from pathlib import Path

from nicegui import run, ui

from ai_backend.features.regions import DAEJEON, REGION_ID
from ai_backend.training import daejeon_policy
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.inventory_benchmarks import METHODS
from ai_backend.training.model_c_data import TARGET_BASIS_LABELS
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    rank_reports,
    target_average,
)
from ai_backend.training.model_catalog import EVALUATION_LABELS, flow_counts_match
from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)
from ai_backend.training.run_history import HISTORY_ERRORS, list_training_failures
from ai_backend.training.seoul_weight import saved_weight, weight_label
from ai_backend.training.train_model_c import Progress

EVALUATION_METRICS = {key: key.upper() for key in SELECTION_METRICS}

TRAINING_STEPS = {
    "data": ("데이터 검증", "rule"),
    "fit": ("구간별 모델 학습", "model_training"),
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


def progress_panel() -> Callable[..., None]:
    badges = {}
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
                title = ui.label("모델 C 학습").classes("font-semibold")
                counter = ui.label("0 / 4").classes("subtle")
            bar = ui.linear_progress(value=0, show_value=False).classes("w-full")
            message = ui.label("학습 월과 검증 기간을 선택하세요.").classes(
                "subtle break-words"
            )
            targets = ui.column().classes("w-full gap-1")
            message.props('aria-live="polite"')

    def update(
        progress: Progress, active_stage: str = "data", label: str = "모델 C 학습"
    ) -> None:
        stage = progress.stage
        title.set_text(label)
        state.set_text({"done": "완료", "error": "실패"}.get(stage, "실행 중"))
        horizon = PredictionHorizon(progress.max_minutes)
        counter.set_text(f"{progress.fitted} / {horizon.model_count}")
        targets.clear()
        with targets:
            for i, name in enumerate(horizon.model_labels.values()):
                status = "대기"
                if i < progress.fitted:
                    status = "완료"
                elif i == progress.fitted and active_stage == "fit":
                    status = "중단" if stage == "error" else "진행 중"
                ui.label(f"{name} · {status}").classes("text-xs")

        bar.set_value(progress.fraction)
        message.set_text(progress.message)
        active_index = tuple(TRAINING_STEPS).index(active_stage)
        for index, (key, badge) in enumerate(badges.items()):
            if stage == "done":
                badge.set_text("완료")
            elif key == active_stage:
                badge.set_text("실패" if stage == "error" else "실행 중")
            elif index < active_index:
                badge.set_text("완료")
            else:
                badge.set_text("대기")

    return update


def training_failure_history(directory: Path, *, region: str | None = None) -> Callable[[], Awaitable[None]]:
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
                        ("run_title", "실행 제목"),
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
                failures = await run.io_bound(list_training_failures, directory, region=region)
            except HISTORY_ERRORS:
                feedback.set_text("로컬 MLflow에서 학습 실패 기록을 읽지 못했습니다.")
                feedback.set_visibility(True)
                return
            finally:
                refresh.enable()
            table.rows = [
                {
                    "mlflow_run_id": failure.mlflow_run_id,
                    "run_title": failure.title,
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
    candidates = overall["candidate_samples"]
    detail = (
        "후보 집계 미완료 · 확보율 산정 불가"
        if candidates is None
        else f"전체 후보 {candidates:,}행 · 확보율 {coverage}"
    )
    ui.label(f"양쪽 정각 실측 {overall['observed_samples']:,}행 · {detail}").classes(
        "text-sm"
    )
    with ui.expansion("월별 재고 실측과 공통 표본").classes("w-full"):
        for month, row in sorted(comparison["monthly"].items()):
            count = row["candidate_samples"]
            candidates_text = "미확정" if count is None else f"{count:,}행"
            coverage_text = formatted(row["observation_coverage_pct"], "%")
            ui.label(
                f"{month} · 실측 {row['observed_samples']:,}행 · 후보 {candidates_text}"
                f" · 확보율 {coverage_text} · 공통 {row['samples']:,}행"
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
    report: dict,
    label: str,
    months: list[str],
    metric: str,
    *,
    common: bool = False,
    error_metric: str = "mae",
) -> list[dict]:
    if common:
        comparison = report.get(
            "inventory_comparison_120"
            if metric == "inventory_120"
            else "inventory_comparison"
        )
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
    if metric in ("inventory_60", "inventory_120"):
        label = f"전체 실측 표본 · {label}"
    return [
        {
            "name": label,
            "type": "line",
            "data": [
                report["monthly"].get(month, {}).get(metric, {}).get(error_metric)
                for month in months
            ],
        }
    ]


def comparable_flow_scores(
    selected: dict[str, dict], metric: str
) -> tuple[list[tuple[str, float]], str]:
    """Only rank reports from the same split, data versions, target rows and scoring rules."""
    if not selected:
        return [], ""
    if reasons := {
        item["selection_unavailable_reason"]
        for item in selected.values()
        if item.get("selection_unavailable_reason")
    }:
        return [], " ".join(sorted(reasons))
    if len(selected) == 1:
        return [], "같은 평가 조건의 기록을 두 개 이상 선택하면 순위를 볼 수 있습니다."
    durations = {row.get("max_minutes", 60) for row in selected.values()}
    if len(durations) > 1:
        return [], "최대 예측 시간이 달라 개별 점수만 표시합니다."
    horizon = PredictionHorizon(next(iter(durations)))
    targets = horizon.targets
    reference = None
    candidate_counts: dict[tuple[str, str], int] = {}
    for report in selected.values():
        context = report.get("comparison_context")
        if not isinstance(context, dict):
            return [], "평가 조건이 기록되지 않은 실행이 있어 개별 점수만 표시합니다."
        datasets = context.get("datasets")
        monthly = report["monthly"]
        if (
            not isinstance(context.get("region"), str)
            or not REGION_ID.fullmatch(context["region"])
            or report.get("region", context["region"]) != context["region"]
            or (
                report.get("evaluation_months")
                and set(report["evaluation_months"]) != monthly.keys()
            )
            or context.get("profile") != report.get("profile")
            or not report.get("profile")
            or report.get("target_basis") not in TARGET_BASIS_LABELS
            or context.get("target_basis") != report["target_basis"]
            or report.get("evaluation_kind") not in EVALUATION_LABELS
            or context.get("evaluation_kind") != report["evaluation_kind"]
            or context.get("scoring_version") != FLOW_SCORING_VERSION
            or not isinstance(datasets, dict)
            or not monthly
            or datasets.keys() != monthly.keys()
            or any(
                not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                for digest in datasets.values()
            )
        ):
            return (
                [],
                "평가 조건 또는 데이터 버전을 확인할 수 없는 기록이 있어 개별 점수만 표시합니다.",
            )
        counts = tuple(
            tuple(monthly[month][target]["samples"] for target in targets)
            for month in sorted(monthly)
        )
        if not flow_counts_match(report):
            return (
                [],
                "월별·전체 표본 수가 일치하지 않는 기록이 있어 개별 점수만 표시합니다.",
            )
        conditions = (context, counts)
        if reference is not None and conditions != reference:
            return (
                [],
                "평가 종류·지역·피처·정답·월별 데이터 버전·표본 또는 계산 방식이 다른 기록은 개별 점수만 표시합니다.",
            )
        reference = conditions
        # 첫 기록이 구버전이어도 각 월·타깃에서 처음 확인한 후보 수와 대조한다.
        for month, row in monthly.items():
            for target in targets:
                count = row[target].get("candidate_samples")
                if count is None:
                    continue
                if candidate_counts.setdefault((month, target), count) != count:
                    label = horizon.model_labels[target]
                    return (
                        [],
                        f"{month} {label} 후보 표본 수가 달라 순위와 개선율 없이 개별 점수만 표시합니다.",
                    )
    ranked = rank_reports(selected, metric)
    if len(ranked) < 2:
        return (
            [],
            f"전체 타깃 모두 {metric.upper()}가 기록된 실행이 두 개 이상이어야 순위를 표시합니다.",
        )
    return ranked, ""


def tuning_improvement(
    first: dict, second: dict, metric: str
) -> tuple[dict | None, str]:
    """Compare a default and a tuned model on exactly the same independent observations."""
    if any(r.get("evaluation_kind") != "independent_test" for r in (first, second)):
        return None, "두 모델을 같은 독립 테스트 월로 평가하세요."
    paired = {}
    for report in (first, second):
        source = report.get("comparison_model")
        if not isinstance(source, dict) or source.get("role") not in (
            "default",
            "tuned",
        ):
            return (
                None,
                "기본 설정 또는 원본 Trial과 학습 데이터 버전을 확인할 수 없습니다.",
            )
        paired[source["role"]] = report
    if paired.keys() != {"default", "tuned"}:
        return None, "기본 설정 모델 한 개와 튜닝 모델 한 개를 선택하세요."
    conditions = paired["default"]["comparison_model"].get("conditions")
    tuned = paired["tuned"]["comparison_model"].get("conditions")
    if not all(isinstance(c, dict) and "datasets" in c for c in (conditions, tuned)):
        return None, "학습·검증 데이터 버전을 확인할 수 없습니다."
    # 초기 T02 평가본은 가중치를 평가 기록에만 저장했다. 일반 점수는 계속 비교한다.
    try:
        if saved_weight(conditions) != saved_weight(tuned) or saved_weight(
            paired["default"]
        ) != saved_weight(paired["tuned"]):
            return None, "추정 0건 학습 가중치가 달라 튜닝 개선율을 표시하지 않습니다."
    except ValueError:
        return None, "추정 0건 학습 가중치를 확인할 수 없습니다."
    if conditions != tuned:
        return (
            None,
            "알고리즘·라이브러리 버전·피처·학습 표본 또는 학습·검증 데이터 버전이 다릅니다.",
        )
    if any(
        paired["default"].get(key) != paired["tuned"].get(key)
        for key in ("model_training_months", "model_validation_months")
    ):
        return None, "모델 학습 또는 튜닝 검증 기간이 다릅니다."
    for report in paired.values():
        context = report.get("comparison_context") or {}
        if any(
            context.get(field) != conditions.get(field)
            for field in ("region", "profile", "target_basis")
        ):
            return (
                None,
                "독립 테스트의 지역·피처·정답 기준이 모델 학습 기록과 다릅니다.",
            )
        test_months = report.get("evaluation_months")
        training = report.get("model_training_months")
        validation = report.get("model_validation_months")
        if (
            not training
            or not validation
            or not test_months
            or sorted(test_months) != sorted(report["monthly"])
            or min(test_months) <= max(*training, *validation)
        ):
            return (
                None,
                "학습과 튜닝 검증 이후의 독립 테스트 기간을 확인할 수 없습니다.",
            )
    scores, reason = comparable_flow_scores(paired, metric)
    if reason:
        return None, reason
    values = dict(scores)
    baseline = values["default"]
    if baseline == 0:
        return {
            **values,
            "improvement_pct": None,
        }, "기본 설정 점수가 0이라 개선율을 계산할 수 없습니다."
    gain = (baseline - values["tuned"]) / baseline * 100
    if not math.isfinite(gain):
        return {
            **values,
            "improvement_pct": None,
        }, "계산 범위를 벗어나 개선율을 표시할 수 없습니다."
    return {**values, "improvement_pct": gain}, ""


def tuning_improvement_panel(selected: dict[str, dict], metric: str) -> None:
    ui.label("기본 설정 대비 튜닝 개선율").classes("font-semibold")
    if len(selected) != 2:
        ui.label(
            "같은 알고리즘의 기본 설정 모델과 튜닝 모델의 독립 테스트 기록을 한 개씩 선택하세요."
        ).classes("subtle")
        return
    result, reason = tuning_improvement(*selected.values(), metric)
    if result is not None:
        ui.label(
            f"전체 타깃 평균 {metric.upper()} · 기본 설정 {result['default']:.4g} · 튜닝 {result['tuned']:.4g}"
        ).mark("tuning-baseline-scores")
        gain = result["improvement_pct"]
        if gain is not None:
            ui.label(f"오차 개선율 {gain:+.2f}%").classes("font-semibold").mark(
                "tuning-improvement"
            )
    if reason:
        ui.label(reason).classes("subtle")


REPORT_METRICS = {
    "mae": "MAE (건)",
    "mse": "MSE (건²)",
    "rmse": "RMSE (건)",
    "wape": "WAPE (%)",
    "r2": "R²",
    "bias": "Bias (건)",
}


def flow_rows(report: dict, month: str | None = None) -> list[dict]:
    horizon = PredictionHorizon(report.get("max_minutes", 60))
    scores = report["monthly"][month] if month else report["overall"]
    labels = horizon.model_labels
    for _, minutes in horizon.intervals[1:]:
        for mode, name in (("rental", "대여"), ("return", "반납")):
            labels[f"{mode}_0_{minutes}"] = f"0~{minutes}분 누적 {name}"
    if not month and not report.get("selection_unavailable_reason"):
        labels = {"pooled_flows": "구간 전체 표본", **labels}
    rows = []
    for key, label in labels.items():
        row = report.get(key, {}) if key == "pooled_flows" else scores.get(key, {})
        count, candidates = row.get("samples"), row.get("candidate_samples")
        rows.append(
            {
                "id": f"{month}-{key}",
                "target": f"{month} · {label}" if month else label,
                "samples": f"{count:,}" if count is not None else "미기록",
                "candidates": f"{candidates:,}" if candidates is not None else "미기록",
                "coverage": f"{100 * count / candidates:.1f}%" if candidates else "—",
                **{
                    name: f"{row[name]:.4f}"
                    if row.get(name) is not None
                    else "산출 불가"
                    if name in row
                    else "미계산"
                    for name in REPORT_METRICS
                },
            }
        )
    return rows


def inventory_status(report: dict, minutes: int) -> str:
    if report.get("inventory_included") is False:
        return "설정으로 제외"
    comparison = report.get(
        "inventory_comparison" if minutes == 60 else "inventory_comparison_120"
    )
    if not comparison:
        return "완료 여부 미기록"
    months = report.get("evaluation_months") or sorted(report["monthly"])
    failures = comparison.get("failures", {})
    complete, issues = [], []
    for month in months:
        row = comparison["monthly"].get(month)
        if failures.get(month) == "stock":
            issues.append(f"{month} 실측 조회 실패")
        elif not row:
            issues.append(f"{month} 기록 누락")
        else:
            if row["observed_samples"]:
                complete.append(month)
            elif row["candidate_samples"] == 0:
                issues.append(f"{month} 후보 없음")
            else:
                issues.append(f"{month} 실측 부족")
            if row["candidate_samples"] is None:
                issues.append(f"{month} 후보 집계 미완료")
            observed = report["monthly"].get(month, {}).get(f"inventory_{minutes}", {})
            if observed.get("samples") != row["observed_samples"]:
                issues.append(f"{month} 실측 표본 수 확인 필요")
        if failures.get(month) == "history":
            issues.append(f"{month} 과거 이용량 조회 실패")
    if total := comparison.get("overall"):
        rows = comparison["monthly"].values()
        observed = report["overall"].get(f"inventory_{minutes}", {}).get("samples")
        if (
            total["observed_samples"] != observed
            or sum(r["observed_samples"] for r in rows) != observed
            or sum(r["samples"] for r in rows) != total["samples"]
        ):
            issues.append("월별·전체 재고 표본 수 불일치")
        if total["candidate_samples"] is not None and (
            any(r["candidate_samples"] is None for r in rows)
            or sum(r["candidate_samples"] for r in rows) != total["candidate_samples"]
        ):
            issues.append("월별·전체 재고 후보 수 불일치")
    if report.get("period_issue"):
        issues.append(report["period_issue"])
    if set(comparison["monthly"]) - set(months):
        issues.append("요청 외 월 포함")
    if (
        report.get("inventory_notes")
        and "failures" not in comparison
        and "inventory_included" not in report
    ):
        issues.append("평가 입력 오류 기록 확인 필요")
    if not months or not report.get("evaluation_months"):
        issues.append("요청 기간 미기록")
    if not issues:
        status = "완료"
    elif complete:
        status = "부분 평가"
    else:
        status = "미완료"
    return " · ".join(
        [status, "실측 평가 월 " + (", ".join(complete) or "없음"), *issues]
    )


def flow_status(report: dict) -> tuple[str, str]:
    requested = report.get("evaluation_months", [])
    monthly = report["monthly"]
    horizon = PredictionHorizon(report.get("max_minutes", 60))
    missing = sorted(set(requested) - monthly.keys())
    incomplete = [
        month
        for month, row in sorted(monthly.items())
        if any(not row.get(t, {}).get("samples") for t in horizon.targets)
    ]
    status = "완료" if requested else "완료 여부 미확인"
    inconsistent = not flow_counts_match(report)
    if (
        report.get("period_issue")
        or missing
        or incomplete
        or inconsistent
        or (requested and set(requested) != monthly.keys())
    ):
        status = "부분 평가"
    return status, (
        f"요청 월 {', '.join(requested) or '미기록'}"
        f" · 처리 월 {', '.join(sorted(monthly)) or '없음'}"
        + (f" · {report['period_issue']}" if report.get("period_issue") else "")
        + (" · 월별·전체 표본 수 불일치" if inconsistent else "")
        + (f" · 누락 {', '.join(missing)}" if missing else "")
        + (f" · 구간별 유효 표본 부족 {', '.join(incomplete)}" if incomplete else "")
    )


def evaluation_summary(report: dict) -> str:
    """Do not announce full completion when only some months have stock scores."""
    status, _ = flow_status(report)
    if status != "완료":
        return status
    if report.get("inventory_notes"):
        return "부분 평가"
    if report.get("inventory_included"):
        horizon = PredictionHorizon(report.get("max_minutes", 60))
        for minutes in horizon.inventory_minutes:
            if any(
                not row.get(f"inventory_{minutes}", {}).get("samples")
                for row in report["monthly"].values()
            ):
                return "대여·반납 완료 · 재고 실측 부족"
    return status


def demand_details(report: dict, horizon: PredictionHorizon) -> None:
    with ui.expansion("대여·반납량 기준선 비교").classes("w-full"):
        comparison = report.get("demand_comparison")
        if not comparison:
            ui.label("기준선 기록 없음 · 모델을 다시 검증하면 계산합니다.").classes("subtle")
            return
        ui.label(
            "같은 대여소·요일·시간대의 직전 56일 관측 평균과 0건 예측을 비교합니다. "
            "모든 점수는 세 방법의 공통 표본으로 계산합니다."
        ).classes("text-sm")
        names = {"model": "모델 C", "zero_demand": "0건", "historical_mean": "56일 평균"}
        columns = {
            "target": "예측 구간",
            "method": "방법",
            "samples": "공통 / 유효 정답",
            "mae": "MAE (건)",
            "rmse": "RMSE (건)",
            "wape": "WAPE (%)",
            "improvement": "모델 C MAE 개선율 (%)",
        }
        months = {"전체": comparison["overall"], **comparison["monthly"]}
        notes = comparison.get("notes", {})

        def note_for(month):
            if month != "전체":
                return notes.get(month, "")
            return "\n".join(f"{m} · {note}" for m, note in sorted(notes.items()))

        def rows_for(month):
            rows = []
            for target, result in months[month].items():
                direction, _, end = target.split("_")
                fallback = f"누적 {end}분 {'대여' if direction == 'rental' else '반납'}"
                for method, score in result["methods"].items():
                    rows.append({
                        "id": f"{target}/{method}",
                        "target": horizon.model_labels.get(target, fallback),
                        "method": names[method],
                        "samples": f"{score['samples']:,} / {score['candidate_samples']:,}",
                        **{k: formatted(score[k]) for k in ("mae", "rmse", "wape")},
                        "improvement": formatted(result["mae_improvement_pct"].get(method)),
                    })
            return rows

        period = ui.select(list(months), value="전체", label="평가 월")
        note = ui.label(note_for("전체")).classes("subtle whitespace-pre-line")
        table = ui.table(
            columns=[{"name": k, "label": v, "field": k} for k, v in columns.items()],
            rows=rows_for("전체"), row_key="id", pagination=15,
        ).props("flat bordered dense").classes("w-full").mark("demand-comparison")
        def change_month(event):
            table.update_rows(rows_for(event.value))
            note.set_text(note_for(event.value))

        period.on_value_change(change_month)


def flow_details(report: dict, label: str) -> None:
    monthly = report["monthly"]
    horizon = PredictionHorizon(report.get("max_minutes", 60))
    status, detail = flow_status(report)
    kind = EVALUATION_LABELS.get(report.get("evaluation_kind"), "평가 구분 미기록")
    selection = EVALUATION_METRICS.get(report.get("selection_metric"), "미기록")
    ui.label(
        f"{label} · {kind} · {horizon.max_minutes}분 · 저장된 선택 지표 {selection}"
    ).classes("font-semibold break-all")
    ui.label(f"대여·반납 {status} · {detail}").classes("text-sm")
    if report.get("region") != DAEJEON:
        if not horizon.inventory_minutes:
            ui.label("30분 예측은 실측 재고 평가를 지원하지 않습니다.").classes(
                "subtle"
            )
        for minutes in horizon.inventory_minutes:
            ui.label(
                f"실측 재고 {minutes}분 · {inventory_status(report, minutes)}"
            ).classes("text-sm")
    columns = {
        "target": "평가 대상",
        **REPORT_METRICS,
        "samples": "유효",
        "candidates": "후보",
        "coverage": "확보율",
    }

    def table(rows, marker):
        ui.table(
            columns=[
                {
                    "name": k,
                    "label": v,
                    "field": k,
                    "align": "left" if k == "target" else "right",
                }
                for k, v in columns.items()
            ],
            rows=rows,
            row_key="id",
            pagination=len(horizon.flow_metrics) + int(marker == "flow-report"),
        ).props("flat bordered dense").classes("w-full").mark(marker)

    table(flow_rows(report), "flow-report")
    demand_details(report, horizon)
    with ui.expansion("월별 대여·반납 지표와 표본").classes("w-full"):
        table(
            [row for month in sorted(monthly) for row in flow_rows(report, month)],
            "monthly-flow-report",
        )


def flow_score_table(
    selected: dict[str, dict], labels: dict[str, str], metric: str
) -> None:
    if not selected:
        return
    ranked, notice = comparable_flow_scores(selected, metric)
    if notice:
        ui.label(notice).classes("subtle").props('role="status"')
    order = dict(ranked)
    unit = "건²" if metric == "mse" else "건"
    ui.label(f"전체 타깃의 {metric.upper()} 산술평균 · 낮을수록 좋음 ({unit})").classes(
        "font-semibold"
    )
    model_labels = PredictionHorizon(
        max((r.get("max_minutes", 60) for r in selected.values()), default=60)
    ).model_labels
    columns = {"label": "평가 기록", "average": "전체 타깃 평균", **model_labels}
    if ranked:
        columns = {"rank": "순위", **columns}
    rows = []
    for run_key in (*order, *(key for key in selected if key not in order)):
        overall = selected[run_key]["overall"]
        average = (
            None
            if selected[run_key].get("selection_unavailable_reason")
            else target_average(
                overall,
                metric,
                PredictionHorizon(selected[run_key].get("max_minutes", 60)),
            )
        )
        row = {
            "key": run_key,
            "label": labels[run_key],
            "average": f"{average:.3f}" if average is not None else "산출 불가",
        }
        if ranked:
            row["rank"] = (
                str(1 + sum(score < order[run_key] for score in order.values()))
                if run_key in order
                else "—"
            )
        for target in model_labels:
            if target not in overall:
                row[target] = "—"
                continue
            counts = overall[target]
            score = counts.get(metric)
            text = (
                f"{score:.3f}"
                if score is not None
                else "미기록"
                if metric not in counts
                else "산출 불가"
            )
            row[target] = f"{text} · {counts['samples']:,}행"
        rows.append(row)
    ui.table(
        columns=[
            {"name": key, "label": label, "field": key, "align": "left"}
            for key, label in columns.items()
        ],
        rows=rows,
        row_key="key",
        pagination=10,
    ).props("flat bordered dense wrap-cells").classes("w-full").mark("flow-scores")


def comparison_panel(
    reports: dict[str, dict],
    labels: dict[str, str],
    latest: str | None = None,
    *,
    models: dict | None = None,
    initial_metric: str = "mae",
    on_metric_change: Callable[[str], None] | None = None,
) -> None:
    from ai_backend.ui.model_diagnostics import parameter_panel, segment_panel

    with ui.element("section").classes("w-full dashboard-card comparison-card"):
        with ui.element("div").classes("panel-heading"):
            ui.html("<h2>모델 비교</h2>")
        if not reports:
            ui.label(
                "저장된 평가 기록을 불러오거나 모델 검증을 실행하면 지표가 표시됩니다."
            ).classes("subtle")
            return
        labels = {
            key: f"{label} · " + (
                f"정답 정책 {daejeon_policy.label(reports[key].get('target_basis'))}"
                if reports[key].get("region") == DAEJEON
                else TARGET_BASIS_LABELS.get(reports[key].get("target_basis"), "정답 기준 미기록")
                + weight_label(reports[key])
            )
            for key, label in labels.items()
        }
        for key, report in reports.items():
            source = report.get("comparison_model", {})
            if source.get("role") == "default":
                labels[key] += " · 기본 설정"
            elif (
                source.get("role") == "tuned"
                and type(source.get("trial_number")) is int
            ):
                labels[key] += f" · 튜닝 Trial #{source['trial_number']}"
        initial = latest if latest in reports else next(iter(reports))
        maximum = max(row.get("max_minutes", 60) for row in reports.values())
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
                label="비교할 평가 기록",
                multiple=True,
            )
            .props("outlined dense use-chips options-dense")
            .classes("w-full")
        )
        score_metric = (
            ui.select(EVALUATION_METRICS, value=initial_metric, label="비교 지표")
            .props("outlined dense")
            .classes("w-full")
            .mark("comparison-metric")
        )
        score_table = ui.column().classes("w-full min-w-0")
        basis_notice = (
            ui.label()
            .classes("w-full rounded bg-amber-50 px-3 py-2 text-sm text-amber-950")
            .props('role="status"')
        )
        with ui.row().classes("w-full items-center justify-between gap-2"):
            choices = {"rental": "대여량", "return": "반납량"}
            if (
                maximum >= 60
                and all(report.get("region") != DAEJEON for report in reports.values())
                and any(
                    r.get("inventory_included") is not False for r in reports.values()
                )
            ):
                choices["inventory"] = "실측 재고"
            metric = ui.toggle(
                choices,
                value="inventory" if initial_inventory else "rental",
            ).props("dense no-caps")
            horizon = ui.toggle(
                {n: f"{n}분" for n in SUPPORTED_HORIZONS if n <= maximum},
                value=60 if initial_inventory else 30,
            ).props("dense no-caps")
        inventory_sample = ui.toggle(
            {"all": "전체 실측 표본", "common": "기준 비교 공통 표본"},
            value="common" if initial_inventory else "all",
        ).props("dense no-caps")
        summary = ui.label().classes("subtle")
        chart = ui.echart(
            {
                "animation": False,
                "tooltip": {"trigger": "axis", "renderMode": "richText"},
                "legend": {"bottom": 0, "type": "scroll"},
                "grid": {"top": 18, "right": 17, "bottom": 54, "left": 44},
                "xAxis": {"type": "category", "data": []},
                "yAxis": {"type": "value", "min": 0},
            }
        ).classes("w-full h-[245px] overflow-hidden")
        overall = ui.column().classes("w-full gap-2")

        def refresh_chart() -> None:
            selected = [key for key in selected_runs.value or [] if key in reports]
            score_table.clear()
            with score_table:
                comparisons = {key: reports[key] for key in selected}
                flow_score_table(comparisons, labels, score_metric.value)
                if comparisons:
                    ui.label("대여·반납 전체 지표").classes("font-semibold")
                    ui.label(
                        "학습 목적함수는 모델 설정을 따릅니다. 모델과 Optuna는 선택 지표로 평가하며, "
                        "화면의 비교 지표는 순위와 차트에 적용됩니다. "
                        "R²는 높을수록, Bias는 0에 가까울수록 좋습니다(양수 과대·음수 과소). 나머지는 낮을수록 좋습니다."
                    ).classes("subtle")
                    ui.label(
                        "후보는 구간 정답이 하나 이상 유효한 행입니다. 구간 전체 표본은 행과 타깃의 쌍을 합산하며 누적 구간은 제외합니다. "
                        "미계산 지표는 저장 모델을 재평가하세요."
                    ).classes("subtle")
                    for run, report in comparisons.items():
                        flow_details(report, labels[run])
                tuning_improvement_panel(comparisons, score_metric.value)
                parameter_panel(comparisons, labels, models)
                for run, report in comparisons.items():
                    if report.get("inventory_breakdown"):
                        ui.label(labels[run]).classes("text-sm font-semibold break-all")
                        segment_panel(report)
            bases = {reports[run].get("target_basis") for run in selected}
            notice = ""
            if bases == set(daejeon_policy.LABELS):
                notice = "B와 C의 정답 생성 규칙은 같고 학습 가중치가 다릅니다. 검증 월과 표본 수도 확인하세요."
            elif len(bases - {None}) > 1:
                notice = (
                    "선택한 실행의 정답 기준이 달라 대여·반납 지표의 평가 표본이 다를 수 있습니다. "
                    "서울 T01·T02는 Q04 공통 실측 표본으로 비교하세요."
                )
            elif len(selected) > 1 and None in bases:
                notice = "정답 기준이 미기록인 실행이 있어 평가 표본의 기준을 확인할 수 없습니다."
            basis_notice.set_text(notice)
            basis_notice.set_visibility(bool(notice))
            mode, minutes = metric.value, horizon.value
            key = (
                f"inventory_{minutes}" if mode == "inventory" else f"{mode}_0_{minutes}"
            )
            months = sorted(
                {month for run in selected for month in reports[run]["monthly"]}
            )
            show_inventory = mode != "inventory" or minutes in (60, 120)
            inventory_sample.set_visibility(mode == "inventory" and show_inventory)
            use_common = mode == "inventory" and inventory_sample.value == "common"
            chart.options["xAxis"]["data"] = months
            displayed_metric = "mae" if mode == "inventory" else score_metric.value
            series = [
                item
                for run in (selected if show_inventory else ())
                for item in monthly_mae_series(
                    reports[run],
                    labels[run],
                    months,
                    key,
                    common=use_common,
                    error_metric=displayed_metric,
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
                    "실측 재고 비교는 정각 기준 60분·120분 예측에서 지원합니다."
                )
                return
            if mode != "inventory":
                summary.set_text(
                    f"월별 {displayed_metric.upper()} · {'건²' if displayed_metric == 'mse' else '건'}"
                )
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
                    if (
                        mode == "inventory"
                        and report.get("inventory_included") is False
                    ):
                        ui.label(f"{labels[run]} · 재고 평가 설정으로 제외").classes(
                            "subtle"
                        )
                        continue
                    if key not in report["overall"]:
                        ui.label(f"{labels[run]} · {minutes}분 평가 기록 없음").classes(
                            "subtle"
                        )
                        continue
                    score = report["overall"][key]
                    value = score.get(displayed_metric)
                    unit = (
                        "대"
                        if mode == "inventory"
                        else ("건²" if displayed_metric == "mse" else "건")
                    )
                    text = (
                        f"{value:.3f}{unit} · {score['samples']:,}행"
                        if value is not None
                        else (
                            f"{displayed_metric.upper()} 미기록"
                            if displayed_metric not in score
                            else "평가 가능한 관측 없음"
                        )
                    )
                    if mode == "inventory":
                        if value is not None:
                            text = f"실측 표본 MAE {text}"
                        text = f"{text} · {inventory_status(report, minutes)}"
                    ui.label(f"{labels[run]} · {text}").classes(
                        "font-semibold break-words"
                    )
                    if mode == "inventory":
                        if comparison := report.get(
                            "inventory_comparison_120"
                            if minutes == 120
                            else "inventory_comparison"
                        ):
                            inventory_details(comparison)
                        if notes := report.get("inventory_notes"):
                            with ui.expansion("평가 입력 확인", icon="info").classes(
                                "w-full"
                            ):
                                for note in notes:
                                    ui.label(str(note)).classes("subtle break-all")

        def change_metric() -> None:
            if (
                metric.value == "inventory"
                and maximum >= 60
                and horizon.value not in (60, 120)
            ):
                horizon.set_value(60)
            horizon.set_enabled(metric.value != "inventory" or maximum >= 120)
            refresh_chart()

        def choose_score() -> None:
            if on_metric_change:
                on_metric_change(score_metric.value)
            refresh_chart()

        score_metric.on_value_change(choose_score)
        selected_runs.on_value_change(refresh_chart)
        metric.on_value_change(change_metric)
        horizon.on_value_change(refresh_chart)
        inventory_sample.on_value_change(refresh_chart)
        change_metric()
