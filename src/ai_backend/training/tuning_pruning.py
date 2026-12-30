"""LightGBM 탐색에서 같은 검증 표본과 완료 구간 수를 가진 후보만 비교한다."""

import json
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from statistics import median
from time import monotonic
from typing import Protocol

import numpy as np
import optuna
from numpy.typing import ArrayLike
from optuna.pruners import BasePruner, NopPruner
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from ai_backend.training.model_c_metrics import normalize_selection_metric
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.tuning_control import StopCheck


@dataclass(frozen=True)
class PruningSpec:
    """None이면 비활성. TPE의 초기 탐색 수와 독립적인 하한이다."""

    min_references: int = 3
    method: str = "same_step_median"
    version: int = 1

    def __post_init__(self):
        if (
            self.method != "same_step_median"
            or type(self.version) is not int
            or self.version != 1
        ):
            raise ValueError("지원하지 않는 Pruning 규칙입니다.")
        if type(self.min_references) is not int or self.min_references < 3:
            raise ValueError("Pruning에는 유효한 완료 후보가 최소 3개 필요합니다.")


@dataclass(frozen=True)
class PruningDecision:
    step: int
    value: float
    threshold: float | None
    reference_count: int

    @property
    def prune(self) -> bool:
        return self.threshold is not None and self.value > self.threshold

    def record(self, context: dict) -> dict:
        total = len(context["targets"])
        completed = self.step * 2
        reason = "insufficient_references"
        if self.threshold is not None:
            reason = "above_same_step_median" if self.prune else "at_or_below_median"
        return {
            **{
                k: context[k]
                for k in ("method", "version", "selection_metric", "sample_id")
            },
            **asdict(self),
            "completed_targets": completed,
            "skipped_targets": total - completed if self.prune else 0,
            "total_targets": total,
            "pruned": self.prune,
            "reason": reason,
        }


def pruning_comparison_text(step: Mapping) -> str:
    """Keep a strict comparison visible even when six significant digits coincide."""
    value, threshold = step["value"], step["threshold"]
    score, median_text = f"{value:.6g}", f"{threshold:.6g}"
    if score == median_text:
        score, median_text = str(value), str(threshold)
    return f"중간 오차 {score} > 완료 {step['reference_count']}개 중앙값 {median_text}"


def _digest(data: object) -> str:
    return sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


# 재개 시 변하는 예산·실행 상태는 제외한다. 원본 입력이나 표본 키는 기록하지 않는다.
_STUDY_KEYS = (
    "study_uuid",
    "region",
    "profile",
    "algorithm",
    "algorithm_version",
    "code_version",
    "training_months",
    "validation_months",
    "datasets",
    "training_features",
    "feature_columns",
    "target_basis",
    "target_policy",
    "selected_policy",
    "target_policy_version",
    "estimated_weight",
    "zero_rule",
    "target_boundaries",
    "scoring_version",
    "selection_metric",
    "max_minutes",
    "tuning_options",
    "search_space",
    "sampler",
    "seed",
)


def _context(study: optuna.Study, spec: PruningSpec, sample_id: str) -> dict:
    attrs = study.user_attrs
    if (
        study.directions != [StudyDirection.MINIMIZE]
        or attrs.get("algorithm") != "lightgbm"
    ):
        raise ValueError(
            "Pruning은 단일 지표를 최소화하는 LightGBM 탐색에서만 지원합니다."
        )
    if not all(
        attrs.get(key)
        for key in (
            "study_uuid",
            "datasets",
            "region",
            "training_months",
            "validation_months",
            "target_basis",
            "selection_metric",
            "scoring_version",
            "max_minutes",
        )
    ):
        raise ValueError("Pruning 비교에 필요한 Study 정보가 없습니다.")
    horizon = PredictionHorizon(attrs["max_minutes"])
    if horizon.max_minutes == 120 and not attrs.get("target_boundaries"):
        raise ValueError("120분 정답 경계 정보가 없습니다.")
    if "tuning_options" in attrs and (
        attrs["tuning_options"].get("pruning") != asdict(spec)
        or sample_id != _digest(attrs.get("monitor_metadata"))
    ):
        raise ValueError("Study와 Pruning 설정 또는 검증 표본이 다릅니다.")
    return _comparison(attrs, spec, sample_id, horizon)


def _comparison(attrs, spec, sample_id, horizon):
    return {
        **asdict(spec),
        "selection_metric": normalize_selection_metric(attrs["selection_metric"]),
        "max_minutes": horizon.max_minutes,
        "targets": list(horizon.targets),
        "sample_id": sample_id,
        "study_context_id": _digest({k: attrs[k] for k in _STUDY_KEYS if k in attrs}),
    }


def _valid(value: float | None) -> bool:
    return value is not None and isfinite(value) and value >= 0


def _references(
    study: optuna.Study, number: int, context: dict, step: int
) -> list[float]:
    # 저장소 → 설정 → 명세 import 순환을 피하고 공용 순위 검증을 그대로 쓴다.
    from ai_backend.training.tuning_storage import ranked_trials, trial_states

    attrs = study.user_attrs
    candidates = [
        t
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.number < number
        and t.user_attrs.get("pruning_context") == context
        and _valid(t.intermediate_values.get(step))
    ]
    eligible = dict(ranked_trials(candidates, trial_states(candidates, attrs), attrs))
    return [t.intermediate_values[step] for t in candidates if t.number in eligible]


# should_prune의 반환형은 bool이다. 호출 범위에서만 같은 판정 원본을 전달한다.
_capture: ContextVar[list[PruningDecision] | None] = ContextVar(
    "pruning_decision", default=None
)


class SameStepMedianPruner(BasePruner):
    def __init__(self, spec: PruningSpec):
        self.spec = spec

    def prune(self, study: optuna.Study, trial: FrozenTrial) -> bool:
        step = trial.last_step
        if step is None:
            return False
        context = trial.user_attrs.get("pruning_context")
        if (
            not isinstance(context, dict)
            or not context.get("sample_id")
            or context != _context(study, self.spec, context["sample_id"])
        ):
            raise ValueError("현재 Trial의 Pruning 비교 조건을 확인하세요.")
        value = trial.intermediate_values[step]
        if step < 1 or not _valid(value):
            raise ValueError("유효하지 않은 Pruning 단계 또는 중간 점수입니다.")
        if step * 2 >= len(context["targets"]):
            return False
        values = _references(study, trial.number, context, step)
        decision = _decide(self.spec, step, value, values)
        if (capture := _capture.get()) is not None:
            capture.append(decision)
        return decision.prune


def _decide(spec, step, value, values):
    threshold = median(values) if len(values) >= spec.min_references else None
    if threshold is not None and not isfinite(threshold):
        raise ValueError("비교 중앙값이 유한하지 않습니다.")
    return PruningDecision(step, value, threshold, len(values))


def validate_pruning_history(
    attrs: dict,
    spec: PruningSpec,
    trials: list[dict],
    ranked: set[int],
    *,
    reports: dict[int, dict[int, float]] | None = None,
) -> None:
    """재개·공유 전 공개 기록을 순서대로 대조한다. 로컬에서는 Optuna 보고값도 확인한다."""
    horizon = PredictionHorizon(attrs["max_minutes"])
    context = _comparison(attrs, spec, _digest(attrs["monitor_metadata"]), horizon)
    final = len(horizon.intervals)
    history = {step: [] for step in range(1, final)}
    for trial in sorted(trials, key=lambda item: item["number"]):
        if trial["state"] not in {"PRUNED", "COMPLETE"}:
            continue
        number = trial["number"]
        pruned = trial["state"] == "PRUNED"
        steps = trial.get("pruning_steps", [])
        if (
            _digest(trial.get("pruning_context")) != _digest(context)
            or not isinstance(steps, list)
            or (pruned and not 0 < len(steps) < final)
            or (not pruned and len(steps) != final - 1)
        ):
            raise ValueError(
                f"Trial {number}의 Pruning 비교 조건 또는 단계가 다릅니다."
            )
        if reports is not None:
            reported = reports[number]
            end = len(steps) if pruned else final
            if set(reported) != set(range(1, end + 1)) or not all(
                _valid(v) for v in reported.values()
            ):
                raise ValueError(f"Trial {number}의 Pruning 보고 단계가 다릅니다.")
        for step, row in enumerate(steps, 1):
            value = row.get("value") if isinstance(row, dict) else None
            if type(value) not in (int, float) or not _valid(value):
                raise ValueError(f"Trial {number}의 Pruning 점수가 올바르지 않습니다.")
            decision = _decide(spec, step, value, history[step])
            if (
                decision.prune != (pruned and step == len(steps))
                or _digest(row) != _digest(decision.record(context))
                or (reports is not None and reports[number][step] != value)
            ):
                raise ValueError(f"Trial {number}의 Pruning 판정 기록이 다릅니다.")
            if not pruned and number in ranked:
                history[step].append(value)


def make_pruner(spec: PruningSpec | None = None) -> BasePruner:
    return NopPruner() if spec is None else SameStepMedianPruner(spec)


class _Sample(Protocol):
    @property
    def X(self) -> np.ndarray: ...


class Monitor(Protocol):
    def for_target(self, target: str) -> _Sample: ...
    def score(self, target: str, predictions: ArrayLike) -> float: ...
    def average(self, scores: Mapping[str, float]) -> float: ...
    def metadata(self) -> dict: ...


class Predictor(Protocol):
    def predict(self, data: np.ndarray, *, num_threads: int) -> ArrayLike: ...


def _check(trial: optuna.Trial, step: int, value: float) -> PruningDecision:
    decisions: list[PruningDecision] = []
    token = _capture.set(decisions)
    try:
        prune = trial.should_prune()
    finally:
        _capture.reset(token)
    if len(decisions) != 1:
        raise ValueError("Pruning 판단 결과를 확인할 수 없습니다.")
    decision = decisions[0]
    if (decision.step, decision.value, decision.prune) != (step, value, prune):
        raise ValueError("보고한 단계·점수와 Pruning 판단이 다릅니다.")
    return decision


class TrialPruning:
    """Trial마다 생성한다. fit_model_c가 정상 반환하면 전체 검증 전에 finish를 호출한다."""

    def __init__(
        self,
        trial: optuna.Trial,
        monitor: Monitor,
        *,
        check_stop: StopCheck | None = None,
        on_monitor_seconds: Callable[[float], None] | None = None,
        on_decision_seconds: Callable[[float], None] | None = None,
    ):
        pruner = trial.study.pruner
        if not isinstance(pruner, SameStepMedianPruner):
            raise TypeError("동일 단계 중앙값 Pruner가 필요합니다.")
        metadata = monitor.metadata()
        context = _context(trial.study, pruner.spec, _digest(metadata))
        self._targets = tuple(context["targets"])
        samples = metadata.get("targets")
        if (
            not metadata.get("version")
            or not metadata.get("max_rows")
            or metadata.get("selection_metric") != context["selection_metric"]
            or not isinstance(samples, dict)
            or set(samples) != set(self._targets)
            or any(
                not isinstance(sample, dict)
                or not sample.get("digest")
                or type(sample.get("count")) is not int
                or sample["count"] <= 0
                or not sample.get("monthly_counts")
                for sample in samples.values()
            )
        ):
            raise ValueError("Study와 검증 표본의 지표·타깃·식별 정보를 확인하세요.")
        self._trial = trial
        self._monitor = monitor
        self._check_stop = check_stop
        self._on_monitor = on_monitor_seconds
        self._on_decision = on_decision_seconds
        self._context = context
        self._scores: dict[str, float] = {}
        self._steps: list[dict] = []
        self._closed = False
        current = self._current()
        if "pruning_context" in current.user_attrs or current.intermediate_values:
            raise ValueError("이미 중간 점수를 관리하는 Trial입니다.")
        trial.set_user_attr("pruning_context", context)

    def _current(self) -> FrozenTrial:
        running = self._trial.study.get_trials(
            deepcopy=False, states=(TrialState.RUNNING,)
        )
        for trial in running:
            if trial.number == self._trial.number:
                return trial
        raise ValueError("종료된 Trial의 콜백을 재사용할 수 없습니다.")

    def on_model(self, target: str, model: Predictor) -> None:
        index = len(self._scores)
        if self._closed or index == len(self._targets):
            raise ValueError("이미 종료된 Pruning 콜백입니다.")
        if target != self._targets[index]:
            raise ValueError(f"타깃 순서 오류: {self._targets[index]} 대신 {target}")
        if self._check_stop:
            self._check_stop(force=True)
        current = self._current()
        if set(current.intermediate_values) != set(range(1, index // 2 + 1)):
            raise ValueError("중간 점수 단계가 누락되거나 중복되었습니다.")
        started = monotonic()
        sample = self._monitor.for_target(target)
        predictions = model.predict(sample.X, num_threads=1)
        score = float(self._monitor.score(target, predictions))
        if not _valid(score):
            raise ValueError(f"{target} 중간 점수가 유효하지 않습니다.")
        self._scores[target] = score
        paired = len(self._scores) % 2 == 0
        if paired:
            value = float(self._monitor.average(self._scores))
            if not _valid(value):
                raise ValueError("누적 중간 점수가 유효하지 않습니다.")
        if self._on_monitor:
            self._on_monitor(monotonic() - started)
        if self._check_stop:
            self._check_stop(force=True)
        if not paired:
            return
        step = len(self._scores) // 2
        started = monotonic()
        try:
            self._trial.report(value, step=step)
            if len(self._scores) == len(self._targets):
                return
            decision = _check(self._trial, step, value)
        finally:
            if self._on_decision:
                self._on_decision(monotonic() - started)
        record = decision.record(self._context)
        if decision.prune:
            self._closed = True
            # #112의 저장 승인 경계. 이후 요청은 다음 Trial 시작만 막는다.
            if self._check_stop:
                self._check_stop(final=True)
        self._steps.append(record)
        self._trial.set_user_attr("pruning_steps", self._steps.copy())
        if decision.prune:
            raise optuna.TrialPruned(
                f"step {step}: {value} > {decision.threshold} "
                f"({decision.reference_count}개 완료 후보 중앙값)"
            )

    def finish(self) -> None:
        if (
            self._closed
            or tuple(self._scores) != self._targets
            or len(self._current().intermediate_values) != len(self._targets) // 2
        ):
            raise ValueError("완료되지 않은 Pruning 타깃 쌍이 있습니다.")
        self._closed = True
