"""Show Model C tuning progress and reuse one of the ranked trials."""

import json
from collections.abc import Callable

from nicegui import ui

from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import DAEJEON_LABELS
from ai_backend.training import daejeon_policy
from ai_backend.training.feature_selection import SEOUL_TRAINING_LABELS
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.period_evidence import optuna_period_evidence
from ai_backend.training.prediction_horizons import (
    PredictionHorizon,
)
from ai_backend.training.run_history import redact_user_home
from ai_backend.training.seoul_weight import saved_weight, weight_label
from ai_backend.training.tuning_options import saved_tuning_options
from ai_backend.training.tuning_origin import refit_digest
from ai_backend.training.tuning_progress import TuningProgress, valid_stage_seconds
from ai_backend.training.tuning_pruning import pruning_comparison_text
from ai_backend.ui.training_settings_form import ALGORITHM_LABELS
from ai_backend.ui.tuning_form import PRESET_LABELS

STUDY_STATUS = {
    "PREPARING": "입력 준비 중",
    "RUNNING": "탐색 중",
    "COMPLETE": "탐색 완료",
    "PARTIAL": "일부 완료",
    "STOPPED": "중지 완료",
    "INTERRUPTED": "실행 중단",
    "FAILED": "실행 실패",
}
TRIAL_STATUS = {
    "RUNNING": "학습 중",
    "COMPLETE": "성공",
    "FAIL": "실패",
    "INTERRUPTED": "중단",
    "PRUNED": "조기 종료",
    "WAITING": "대기",
}


def score_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def search_description(summary: dict) -> str:
    """Describe the saved strategy, independent of the current form and execution."""
    if not summary.get("sampler"):
        return ""
    options = saved_tuning_options(summary)
    preset = PRESET_LABELS[options.preset] if options.version == 2 else "기존 탐색 (v1)"
    parts = [preset, summary["sampler"].upper()]
    if summary["sampler"] == "tpe":
        startup = options.tpe_startup_trials
        parts.append("초기 후보 Optuna 기본값" if startup is None else f"초기 후보 {startup}개")
    if spec := options.early_stopping:
        parts.append(
            f"Early Stopping · 최소 {spec.min_rounds}회 · 대기 {spec.patience}회 · "
            f"최소 개선 폭 {spec.min_delta} · 표본 최대 {options.monitor.max_rows}행/타깃"
        )
    if options.pruning:
        mode = "30분 보고 전용" if summary.get("max_minutes") == 30 else "동일 단계 중앙값"
        parts.append(f"Pruning · {mode} · 최소 비교 {options.pruning.min_references}개")
    if "seed" in summary:
        parts.append(f"시드 {summary['seed']}")
    return " · ".join(parts)


def pruning_description(trial: dict) -> str:
    steps = trial.get("pruning_steps")
    if trial["state"] != "PRUNED" or not steps or not steps[-1].get("pruned"):
        return ""
    last = steps[-1]
    return (
        f"{last['step']}단계 · {pruning_comparison_text(last)} · "
        f"모델 {last['completed_targets']}개 완료, {last['skipped_targets']}개 생략"
    )


def cumulative_rows(overall: dict) -> list[dict]:
    """Use pooled validation metrics. Missing directions cannot form a mean."""
    directions = [
        ("대여", overall.get("rental_0_120") or {}),
        ("반납", overall.get("return_0_120") or {}),
    ]
    fields = ("mae", "rmse", "bias")
    rows = [
        {"label": label, **{key: score_text(row.get(key)) for key in fields}}
        for label, row in directions
    ]
    mean = {"label": "두 방향 평균"}
    for key in fields:
        values = [row.get(key) for _, row in directions]
        mean[key] = score_text(None if None in values else sum(values) / 2)
    return [*rows, mean]


def trial_loss(trial: dict) -> str:
    settings = trial.get("training_settings", {})
    return settings.get("loss_function") or settings.get("objective", "")


def columns(fields: dict[str, str]) -> list[dict]:
    return [
        {"name": key, "field": key, "label": label, "align": "left"}
        for key, label in fields.items()
    ]


STAGES = {
    "prepare": "입력 준비",
    "matrix": "행렬 준비",
    "fit": "모델 학습",
    "monitor": "중간 검증",
    "validate": "전체 검증",
    "record": "결과 기록",
    "done": "실행 종료",
    "error": "오류 종료",
    "mlflow": "MLflow",
}


def duration_text(seconds):
    hours, rest = divmod(round(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def progress_text(event: TuningProgress) -> str:
    parts = [
        event.study_id,
        f"시도 {event.attempt}",
        STAGES.get(event.stage, event.stage),
    ]
    if event.stage == "prepare" and event.study_uuid is None:
        parts.append(f"목표 {event.total} Trial")
    if event.trial_number is not None:
        parts.append(f"Trial #{event.trial_number} ({event.ordinal}/{event.total}번째)")
    if event.target:
        label = PredictionHorizon(120).model_labels.get(event.target, event.target)
        parts.append(f"{label} ({event.target_index}/{event.model_count})")
    if event.max_iterations and event.target:
        parts.append(f"반복 {event.iteration or '—'}/{event.max_iterations}")
    if event.validation_month:
        parts.append(f"검증 월 {event.validation_month}")
    parts.extend(
        [
            f"전체 경과 {duration_text(event.elapsed_s)}",
            f"단계 경과 {duration_text(event.stage_elapsed_s)}",
        ]
    )
    if event.status == "RUNNING":
        eta = (
            "산정 중"
            if event.eta_low_s is None
            else (
                f"{duration_text(event.eta_low_s)} ~ {duration_text(event.eta_high_s)}"
            )
        )
        parts.append(f"예상 잔여 {eta}")
    else:
        parts.append(STUDY_STATUS.get(event.status, event.status))
    parts.append(f"마지막 갱신 {event.updated_at_utc[:19].replace('T', ' ')} UTC")
    return " · ".join(parts)


class TuningResults:
    def __init__(self, on_apply: Callable[[dict, dict], None]):
        self.on_apply = on_apply
        self.report: dict = {}
        self.recommendations: dict[int, dict] = {}
        self.manual_trial: int | None = None
        self.active = False
        self._timings = None
        self.live = (
            ui.label().classes("font-medium break-words").mark("tuning-progress")
        )
        with ui.expansion("회차·Trial별 소요 시간", icon="timer").classes(
            "w-full"
        ) as self.timing:
            self.breakdown = ui.label().classes("whitespace-pre-line text-sm")
        with ui.element("section").classes("dashboard-card") as self.panel:
            with ui.row().classes("w-full items-center justify-between"):
                ui.html("<h2>Optuna 탐색 결과</h2>")
                self.status = ui.label().classes("font-semibold text-primary")
            self.identity = ui.label().classes("subtle break-all")
            self.split = ui.label().classes("subtle break-words")
            self.strategy = ui.label().classes("subtle").mark("study-strategy")
            with ui.expansion("저장된 탐색 범위", icon="tune").classes("w-full") as self.space_panel:
                self.space = ui.label().classes("training-config-json w-full")
            self.progress_text = ui.label().classes("font-medium")
            self.bar = ui.linear_progress(value=0, show_value=False).classes("w-full")
            self.running = ui.label().classes("subtle")
            self.feedback = ui.label().classes("text-negative text-sm")
            self.best = ui.label().classes("font-semibold")
            self.chart = (
                ui.echart(
                    {
                        "animation": False,
                        "tooltip": {"trigger": "axis"},
                        "legend": {"bottom": 0},
                        "grid": {"left": 55, "right": 28, "top": 36, "bottom": 64},
                        "xAxis": {
                            "type": "category",
                            "name": "Trial",
                            "nameLocation": "center",
                            "nameGap": 24,
                            "data": [],
                        },
                        "yAxis": {"type": "value", "scale": True},
                        "series": [],
                    }
                )
                .classes("w-full h-[250px]")
                .mark("tuning-chart")
            )
            with ui.expansion("전체 Trial 이력", icon="history").classes(
                "w-full"
            ) as self.history:
                self.table = (
                    ui.table(
                        columns=columns(
                            {
                                "number": "Trial",
                                "state": "상태",
                                "score": "검증 점수",
                                "duration": "소요 시간",
                                "pruning": "Pruning 탈락 근거",
                                "error": "오류",
                            }
                        ),
                        rows=[],
                        row_key="number",
                        pagination=10,
                    )
                    .props("flat dense wrap-cells")
                    .classes("w-full")
                )
            with ui.column().classes("w-full gap-3") as self.ranked:
                ui.label("추천 TOP 5").classes("text-lg font-semibold")
                self.top = (
                    ui.table(
                        columns=columns(
                            {
                                "rank": "순위",
                                "number": "Trial",
                                "loss": "손실함수",
                                "score": "검증 점수",
                            }
                        ),
                        rows=[],
                        row_key="number",
                    )
                    .props("flat bordered dense")
                    .classes("w-full")
                )
                self.picker = (
                    ui.select(
                        {},
                        label="사용할 추천 설정",
                        on_change=self._choose_trial,
                    )
                    .props("outlined dense options-dense")
                    .classes("w-full")
                    .mark("recommended-trial")
                )
                self.metrics = (
                    ui.table(
                        columns=columns(
                            {
                                "label": "학습 타깃",
                                "samples": "검증 표본",
                                **{m: m.upper() for m in SELECTION_METRICS},
                            }
                        ),
                        rows=[],
                        row_key="label",
                    )
                    .props("flat bordered dense")
                    .classes("w-full")
                )
                with ui.column().classes("w-full gap-1") as self.cumulative_panel:
                    ui.label("0~120분 누적 이용량 · 전체 유효 행 기준")
                    self.cumulative = ui.table(
                        columns=columns({
                            "label": "방향", "mae": "MAE", "rmse": "RMSE",
                            "bias": "Bias (예측−실제)",
                        }),
                        rows=[], row_key="label",
                    ).props("flat bordered dense").classes("w-full").mark("tuning-cumulative")
                    ui.label(
                        "재배치 목적이라면 누적 RMSE도 비교하세요. 순위는 선택한 구간 지표를 따릅니다. "
                        "— 표시는 미산출입니다."
                    ).classes("subtle")
                self.rounds = ui.label().classes("whitespace-pre-line").mark("trial-rounds")
                self.config = (
                    ui.label()
                    .classes("training-config-json w-full")
                    .mark("trial-settings")
                )
                with ui.row().classes("w-full gap-2"):
                    self.apply = (
                        ui.button(
                            "학습 설정으로 불러오기", icon="edit", on_click=self._apply
                        )
                        .props("unelevated no-caps")
                        .mark("apply-trial")
                    )
                    self.copy = (
                        ui.button(
                            "추천 설정 복사", icon="content_copy", on_click=self._copy
                        )
                        .props("outline no-caps")
                        .mark("copy-trial")
                    )
        self.clear()

    def show_progress(
        self, event: TuningProgress | None, timings: dict, *, retrying: bool = False
    ) -> None:
        if retrying and event and event.status == "FAILED":
            text = f"{event.study_id} · 시도 {event.attempt} 실패"
        else:
            text = progress_text(event) if event else ""
        attempts = timings.get("attempts", [])
        if (
            event
            and event.study_uuid is None
            and event.stage == "error"
            and attempts
            and attempts[-1].get("resume_uuid")
        ):
            text = f"최근 재개 시도 · {text}"
        self.live.set_text(text)
        self.live.set_visibility(event is not None)
        if timings == self._timings:
            return
        self._timings = timings
        rows = []
        for attempt in timings.get("attempts", []):
            rows.append(
                (f"{attempt['execution_id'][:8]} · 시도 {attempt['attempt']}", attempt)
            )
        rows.extend(
            (f"Trial #{number}", trial)
            for number, trial in timings.get("trials", {}).items()
        )
        rows = [
            (label, row["seconds"])
            for label, row in rows
            if isinstance(row, dict) and valid_stage_seconds(row.get("seconds"))
        ]
        self.breakdown.set_text(
            "\n".join(
                label
                + " · "
                + " · ".join(
                    f"{STAGES.get(key, key)} {value:.3f}초"
                    for key, value in seconds.items()
                )
                for label, seconds in rows
            )
        )
        self.timing.set_visibility(bool(rows))

    def clear(self) -> None:
        """Remove the previous study and disable stale actions during a new lookup."""
        self.show_progress(None, {})
        self.report = {}
        self.recommendations = {}
        self.manual_trial = None
        self.active = False
        self.panel.set_visibility(False)
        for element in (
            self.bar,
            self.cumulative_panel,
            self.space_panel,
            self.history,
            self.ranked,
            self.chart,
            self.feedback,
            self.split,
            self.running,
        ):
            element.set_visibility(False)
        for element in (
            self.status,
            self.identity,
            self.strategy,
            self.space,
            self.progress_text,
            self.best,
            self.rounds,
            self.config,
        ):
            element.set_text("")
        self.picker.set_options({}, value=None)
        self.apply.disable()
        self.copy.disable()

    def start(
        self, study_name: str, algorithm: str, selection_metric: str, n_trials: int
    ) -> None:
        self.clear()
        self.update(
            {
                "study_id": study_name,
                "algorithm": algorithm,
                "selection_metric": selection_metric,
                "status": "RUNNING",
                "n_trials": n_trials,
                "remaining_trials": n_trials,
                "trial_counts": {},
                "ranking": [],
                "trials": [],
            },
            active=True,
        )
        self.status.set_text("입력 준비 중")

    def show_status(self, *, active: bool, override: str | None = None) -> None:
        status = self.report["status"]
        label = STUDY_STATUS.get(status, status)
        if not active and status == "RUNNING":
            label = "실행 중으로 기록됨"
        self.status.set_text(override or label)

    def update(self, summary: dict, *, active: bool = False) -> None:
        """Refresh using one Optuna snapshot; the ranking and each detail share that snapshot."""
        if self.report.get("study_id") != summary["study_id"]:
            self.manual_trial = None
        self.report = summary
        self.active = active or summary["status"] in {"PREPARING", "RUNNING"}
        self.panel.set_visibility(True)
        self.show_status(active=active)
        self.feedback.set_text("")
        self.feedback.set_visibility(False)
        metric = summary["selection_metric"].upper()
        algorithm = ALGORITHM_LABELS.get(summary["algorithm"], summary["algorithm"])
        self.identity.set_text(
            f"{summary['study_id']} · {algorithm} · 모델 C · {metric}"
        )
        self.strategy.set_text(search_description(summary))
        space = summary.get("search_space")
        self.space_panel.set_visibility(bool(space))
        self.space.set_text(json.dumps(space, ensure_ascii=False, indent=2) if space else "")
        months, validation = (
            summary.get("training_months"),
            summary.get("validation_months"),
        )
        if months and validation:
            policy = (
                f" · 정답 정책 {daejeon_policy.label(summary.get('target_basis'))}"
                if summary.get("region") == DAEJEON else weight_label(summary)
            )
            labels = DAEJEON_LABELS if summary.get("region") == DAEJEON else SEOUL_TRAINING_LABELS
            self.split.set_text(
                f"{summary['profile']} · 학습 {', '.join(months)} · 검증 {validation[0]} ~ {validation[-1]}"
                + policy
                + (
                    " · 학습 피처 "
                    + (", ".join(labels.get(k, k) for k in summary["training_features"]) or "필수 입력만")
                    if "training_features" in summary
                    else ""
                )
                + (
                    " · 그룹 " + summary["workflow_experiment"]["group_id"]
                    if summary.get("workflow_experiment")
                    else ""
                )
            )
        self.split.set_visibility(bool(months and validation))
        total = summary["n_trials"]
        processed = total - summary["remaining_trials"]
        counts = summary["trial_counts"]
        details = " · ".join(
            f"{label} {counts.get(state, 0)}개"
            for state, label in TRIAL_STATUS.items()
            if counts.get(state) or state in {"COMPLETE", "FAIL"}
        )
        self.progress_text.set_text(
            f"{processed} / {total} Trial 처리 · 남은 {summary['remaining_trials']}개"
            + (f" · {details}" if details else "")
        )
        self.bar.set_visibility(True)
        self.bar.set_value(processed / total)

        trials = sorted(summary["trials"], key=lambda trial: trial["number"])
        running = next((t for t in reversed(trials) if t["state"] == "RUNNING"), None)
        if running is not None:
            objective = trial_loss(running)
            self.running.set_text(
                f"Trial #{running['number']} 학습 중"
                + (f" · {objective}" if objective else "")
            )
        self.running.set_visibility(running is not None)
        ranking = summary["ranking"]
        scores = {entry["trial"]: entry["score"] for entry in ranking}
        best_so_far = None
        best_series = []
        rows = []
        for t in trials:
            number = t["number"]
            if number in scores:
                best_so_far = (
                    scores[number]
                    if best_so_far is None
                    else min(best_so_far, scores[number])
                )
            best_series.append(best_so_far)
            duration = t.get("duration_seconds")
            rows.append(
                {
                    "number": number,
                    "state": TRIAL_STATUS.get(t["state"], t["state"]),
                    "score": score_text(scores.get(number)),
                    "duration": "—" if duration is None else f"{duration:.1f}초",
                    "pruning": pruning_description(t),
                    "error": redact_user_home(t.get("error") or ""),
                }
            )
        self.table.rows = rows
        self.history.set_visibility(bool(rows))
        self.best.set_text(
            f"최저 검증 {metric} {score_text(ranking[0]['score'])} · Trial #{ranking[0]['trial']}"
            if ranking
            else f"검증 {metric} 점수가 있는 Trial이 없습니다."
        )
        self.chart.set_visibility(bool(ranking))
        self.chart.options["xAxis"]["data"] = [str(t["number"]) for t in trials]
        self.chart.options["yAxis"]["name"] = metric
        self.chart.options["series"] = [
            {
                "type": "line",
                "name": f"Trial {metric}",
                "data": [scores.get(t["number"]) for t in trials],
                "color": "#597dba",
            },
            {
                "type": "line",
                "name": f"누적 최저 {metric}",
                "data": best_series,
                "step": "end",
                "color": "#087765",
            },
        ]
        self.chart.update()

        by_number = {t["number"]: t for t in trials}
        self.recommendations = {e["trial"]: by_number[e["trial"]] for e in ranking[:5]}
        options = {
            number: f"{rank}위 · Trial #{number} · {trial_loss(t)} · {metric} {score_text(scores[number])}"
            for rank, (number, t) in enumerate(self.recommendations.items(), 1)
        }
        self.top.columns = columns(
            {"rank": "순위", "number": "Trial", "loss": "손실함수", "score": metric}
        )
        self.top.rows = [
            {
                "rank": index,
                "number": number,
                "loss": trial_loss(t),
                "score": score_text(scores[number]),
            }
            for index, (number, t) in enumerate(self.recommendations.items(), 1)
        ]
        self.ranked.set_visibility(bool(options))
        # NiceGUI fires on_change for set_options too. Retain only a choice
        # made before this refresh. Otherwise follow the current best candidate.
        pinned = self.manual_trial if self.manual_trial in options else None
        self.picker.set_options(
            options, value=pinned if pinned is not None else next(iter(options), None)
        )
        self.manual_trial = pinned
        self._show_trial()

    def show_origin_trial(self, number: int | None) -> None:
        """Show the saved model's source candidate, including one outside the current top five."""
        if type(number) is not int:
            raise ValueError("모델에 원본 Trial 번호가 없습니다.")
        if number not in self.recommendations:
            ranks = {
                entry["trial"]: i for i, entry in enumerate(self.report["ranking"], 1)
            }
            if number not in ranks:
                raise ValueError(
                    f"공유 Study에서 완료한 Trial #{number}를 찾을 수 없습니다."
                )
            trial = next(t for t in self.report["trials"] if t["number"] == number)
            self.recommendations[number] = trial
            options = dict(self.picker.options)
            options[number] = f"원본 Trial #{number} · {ranks[number]}위"
            self.picker.set_options(options, value=number)
        else:
            self.picker.set_value(number)
        self.manual_trial = number
        self._show_trial()

    def _choose_trial(self) -> None:
        self.manual_trial = self.picker.value
        self._show_trial()

    def _show_trial(self) -> None:
        self.rounds.set_text("")
        self.cumulative_panel.set_visibility(False)
        self.cumulative.rows = []
        trial = self.recommendations.get(self.picker.value)
        self.apply.set_enabled(bool(trial) and not self.active)
        self.copy.set_enabled(bool(trial and self.report.get("validation_months")))
        if trial is None:
            self.config.set_text("")
            self.metrics.rows = []
            return
        self.config.set_text(
            json.dumps(
                trial["training_settings"],
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        validation = trial["validation"]
        rows = []
        try:
            horizon = PredictionHorizon(self.report.get("max_minutes", 60))
            compatible = set(horizon.targets).issubset(validation["overall"])
        except ValueError:
            compatible = False
        if not compatible:
            # 다른 Study의 지표나 적용 버튼이 남아 있지 않게 한다.
            self.metrics.rows = []
            self.config.set_text("")
            self.copy.disable()
            self.apply.disable()
            self.feedback.set_text(
                "이전 예측 구간으로 생성된 Study입니다. 같은 조건으로 새로 탐색하세요."
            )
            self.feedback.set_visibility(True)
            return
        if best := trial.get("best_rounds_by_target"):
            executed = trial["executed_rounds_by_target"]
            self.rounds.set_text("\n".join([
                f"반복 상한 {trial['training_settings']['rounds']}회 · 재학습에 최적 반복 수 사용",
                *(f"{label} · 실제 실행 {executed[key]}회 · 최적 {best[key]}회"
                  for key, label in horizon.model_labels.items()),
            ]))
        for key, label in horizon.model_labels.items():
            row = validation["overall"][key]
            rows.append(
                {
                    "label": label,
                    "samples": f"{row['samples']:,}",
                    **{m: score_text(row.get(m)) for m in SELECTION_METRICS},
                }
            )
        averages = validation["target_averages"]["overall"]
        rows.append(
            {
                "label": "전체 타깃 평균",
                "samples": "—",
                **{m: score_text(averages.get(m)) for m in SELECTION_METRICS},
            }
        )
        self.metrics.rows = rows
        if horizon.max_minutes == 120:
            self.cumulative.rows = cumulative_rows(validation["overall"])
            self.cumulative_panel.set_visibility(True)

    def _apply(self) -> None:
        trial = self.recommendations.get(self.picker.value)
        if trial is not None and not self.active and self.apply.enabled:
            self.on_apply(self.report, trial)

    def _copy(self) -> None:
        trial = self.recommendations.get(self.picker.value)
        months = self.report.get("validation_months")
        if trial is not None and months and self.copy.enabled:
            payload = {
                "training_settings": trial["training_settings"],
                "tuning_validation_months": months,
            }
            from ai_backend.features.target_bundle import policy_for
            if (factor := saved_weight(self.report)) != 1:
                payload["seoul_weight"] = factor
            if choice := policy_for(self.report):
                payload["target_choice"] = choice
            if "training_features" in self.report:
                payload["training_features"] = self.report["training_features"]
            if "region" in self.report:
                payload["region"] = self.report["region"]
            if self.report.get("local_only"):
                payload["local_only"] = True
            if evidence := optuna_period_evidence(self.report):
                payload["optuna_period_evidence"] = evidence
            if "best_rounds_by_target" in trial:
                payload["best_rounds_by_target"] = trial["best_rounds_by_target"]
                payload["refit_sha256"] = refit_digest(payload)
            ui.clipboard.write(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            )

    def error(self, message: str) -> None:
        self.panel.set_visibility(True)
        self.status.set_text("오류")
        self.feedback.set_text(redact_user_home(message))
        self.feedback.set_visibility(True)
        self.active = True
        self.apply.disable()
