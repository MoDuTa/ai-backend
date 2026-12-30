"""실제 Optuna의 공개 API를 사용한다. 검증 표본과 Booster만 고정값으로 대체한다."""

import json
from dataclasses import dataclass
from statistics import mean
from types import SimpleNamespace

import numpy as np
import optuna
import pytest
from optuna.trial import TrialState

from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.tune_model_c import study_summary
from ai_backend.training.tuning_pruning import PruningSpec, TrialPruning, make_pruner

HORIZON = PredictionHorizon(120)


class FixedMonitor:
    def __init__(self, horizon=HORIZON, metric="mae"):
        self.targets = horizon.targets
        self.info = {
            "version": "v1",
            "max_rows": 4096,
            "selection_metric": metric,
            "targets": {
                target: {
                    "digest": f"{i:064x}",
                    "count": 1,
                    "monthly_counts": {"2025-07": 1},
                }
                for i, target in enumerate(self.targets)
            },
        }
        self.samples = []
        self.scores = []
        self.groups = []

    def metadata(self):
        return self.info

    def for_target(self, target):
        self.samples.append(target)
        return SimpleNamespace(
            X=np.array([[self.targets.index(target)]], dtype=np.float32)
        )

    def score(self, target, predictions):
        self.scores.append(target)
        assert predictions.shape == (1,)
        return predictions[0]

    def average(self, scores):
        self.groups.append(tuple(scores))
        return mean(scores.values())


@dataclass(frozen=True)
class FixedModel:
    value: float
    best_iteration: int = 0

    def predict(self, data, *, num_threads):
        assert num_threads == 1 and data.dtype == np.float32
        return np.array([self.value], dtype=np.float64)


def new_study(horizon=HORIZON, *, storage=None, region="seoul", metric="mae", **kwargs):
    study = optuna.create_study(
        study_name="demo", storage=storage, pruner=make_pruner(PruningSpec()), **kwargs
    )
    attrs = {
        "study_uuid": "id",
        "algorithm": "lightgbm",
        "selection_metric": metric,
        "max_minutes": horizon.max_minutes,
        "n_trials": 20,
        "region": region,
        "training_months": ["2025-06"],
        "validation_months": ["2025-07"],
        "datasets": [{"name": "fixture", "sha256": "a" * 64, "context": "training"}],
        "target_basis": "recorded",
        "scoring_version": "v1",
    }
    if horizon.max_minutes == 120:
        attrs["target_boundaries"] = [{"minutes": 120, "partition": "validation"}]
    for key, value in attrs.items():
        study.set_user_attr(key, value)
    return study


def validated(trial, score=10.0):
    attrs = trial.study.user_attrs
    metric = attrs["selection_metric"]
    horizon = PredictionHorizon(attrs["max_minutes"])
    trial.set_user_attr("training_settings", {"rounds": 50})
    trial.set_user_attr(
        "validation",
        {
            "selection_metric": metric,
            "max_minutes": horizon.max_minutes,
            "overall": {key: {"samples": 1, metric: score} for key in horizon.targets},
            "selection_score": score,
        },
    )
    return score


def reference(study, values, *, monitor=None, score=10.0):
    trial = study.ask()
    TrialPruning(trial, monitor or FixedMonitor())
    for step, value in enumerate(values, 1):
        if value is not None:
            trial.report(value, step=step)
    return study.tell(trial, validated(trial, score))


def run_models(trial, values, *, monitor=None, check_stop=None):
    monitor = monitor or FixedMonitor()
    callback = TrialPruning(trial, monitor, check_stop=check_stop)
    for target, value in zip(monitor.targets, values, strict=True):
        callback.on_model(target, FixedModel(value))
    callback.finish()
    return validated(trial)


@pytest.mark.parametrize("count", range(5))
@pytest.mark.parametrize("offset", [-0.5, 0, 0.5])
def test_same_step_median(count, offset):
    study = new_study()
    for value in [2, 3, 4, 9][:count]:
        reference(study, [value])
    median = 3.5 if count == 4 else 3.0
    value = median + offset
    study.optimize(lambda t: run_models(t, [value] * 6), n_trials=1)
    result = study.trials[-1]
    record = result.user_attrs["pruning_steps"][0]
    assert record["reference_count"] == count
    assert record["threshold"] == (median if count >= 3 else None)
    pruned = count >= 3 and offset > 0
    assert record["pruned"] == pruned
    assert result.state == (TrialState.PRUNED if pruned else TrialState.COMPLETE)
    assert record["skipped_targets"] == (4 if pruned else 0)
    json.dumps(result.user_attrs, allow_nan=False)


@pytest.mark.parametrize("minutes", [30, 60, 120])
@pytest.mark.parametrize("best", [0, 17])
def test_one_prediction_per_target_and_final_report_only(minutes, best):
    horizon = PredictionHorizon(minutes)
    study = new_study(horizon, metric="rmse")
    monitor = FixedMonitor(horizon, "rmse")
    trial = study.ask()
    callback = TrialPruning(trial, monitor)
    with pytest.raises(ValueError, match="이미"):
        TrialPruning(trial, monitor)
    for i, target in enumerate(horizon.targets):
        model = FixedModel([2, 4, 5, 7, 8, 10][i], best)
        callback.on_model(target, model)
        assert model.best_iteration == best
        assert len(study.trials[0].intermediate_values) == (i + 1) // 2
    callback.finish()
    with pytest.raises(ValueError, match="종료"):
        callback.on_model(horizon.targets[0], model)
    result = study.tell(trial, validated(trial))
    pairs = len(horizon.intervals)
    assert result.intermediate_values == dict(enumerate([3, 4.5, 6][:pairs], 1))
    assert monitor.samples == monitor.scores == list(horizon.targets)
    assert monitor.groups == [horizon.targets[: 2 * k] for k in range(1, pairs + 1)]
    assert [r["step"] for r in result.user_attrs.get("pruning_steps", [])] == list(
        range(1, pairs)
    )


def test_invalid_order_missing_pair_duplicate_report_and_stale_callback():
    study = new_study()
    trial = study.ask()
    monitor = FixedMonitor()
    callback = TrialPruning(trial, monitor)
    a, b, c = HORIZON.targets[:3]
    model = FixedModel(1)
    for target in ["unknown", b]:
        with pytest.raises(ValueError, match="순서"):
            callback.on_model(target, model)
    callback.on_model(a, model)
    for target in [a, c]:
        with pytest.raises(ValueError, match="순서"):
            callback.on_model(target, model)
    with pytest.raises(ValueError, match="타깃 쌍"):
        callback.finish()
    trial.report(1, step=1)
    with pytest.raises(ValueError, match="중복"):
        callback.on_model(b, model)
    study.tell(trial, state=TrialState.FAIL)
    other = study.ask()
    with pytest.raises(ValueError, match="재사용"):
        callback.on_model(b, model)
    assert monitor.scores == [a]
    study.tell(other, run_models(other, [9] * 6))
    assert study.trials[-1].intermediate_values == {1: 9, 2: 9, 3: 9}


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), -1])
def test_invalid_current_score_fails_without_reporting(invalid):
    study = new_study()
    with pytest.raises(ValueError, match="중간 점수"):
        study.optimize(lambda t: run_models(t, [invalid] * 6), n_trials=1)
    [failed] = study.trials
    assert failed.state == TrialState.FAIL and not failed.intermediate_values
    assert "pruning_steps" not in failed.user_attrs


def test_only_prior_comparable_ranked_trials_count():
    study = new_study()
    first = reference(study, [1])
    reference(study, [2])
    for invalid in [None, -1, float("nan"), float("inf"), -float("inf")]:
        reference(study, [invalid, 9])
    for field, value in [
        ("targets", list(reversed(HORIZON.targets))),
        ("selection_metric", "mse"),
        ("max_minutes", 60),
        ("version", 2),
        ("method", "other"),
    ]:
        trial = study.ask()
        trial.set_user_attr(
            "pruning_context", {**first.user_attrs["pruning_context"], field: value}
        )
        trial.report(0, step=1)
        study.tell(trial, validated(trial))
    for key, change in [
        ("digest", "f" * 64),
        ("monthly_counts", {"2025-08": 1}),
    ]:
        monitor = FixedMonitor()
        monitor.info["targets"][HORIZON.targets[-1]][key] = change
        reference(study, [0], monitor=monitor)
    for field, change in [
        ("training_months", ["2025-04"]),
        ("datasets", [{"sha256": "b" * 64}]),
        ("target_basis", "estimated"),
        ("target_boundaries", [{"minutes": 60}]),
    ]:
        saved = study.user_attrs[field]
        study.set_user_attr(field, change)
        reference(study, [0])
        study.set_user_attr(field, saved)
    for state in (
        TrialState.COMPLETE,
        TrialState.RUNNING,
        TrialState.FAIL,
        TrialState.PRUNED,
    ):
        trial = study.ask()
        TrialPruning(trial, FixedMonitor())
        trial.report(0, step=1)
        if state == TrialState.COMPLETE:
            study.tell(trial, 1)  # 전체 검증 누락
        elif state.is_finished():
            study.tell(trial, state=state)
    legacy = study.ask()
    legacy.report(0, step=1)
    study.tell(legacy, validated(legacy))
    marked = study.ask()
    TrialPruning(marked, FixedMonitor())
    marked.report(0, step=1)
    marked.set_user_attr("interrupted", True)
    study.tell(marked, validated(marked))
    repaired = reference(study, [0])
    study.set_user_attr("interrupted_trial_numbers", [repaired.number])
    candidate = study.ask()
    reference(study, [0])  # 현재 Trial보다 늦게 시작한 완료 후보
    study.enqueue_trial({}, user_attrs=first.user_attrs)
    result = study.tell(candidate, run_models(candidate, [9] * 6))
    assert [r["reference_count"] for r in result.user_attrs["pruning_steps"]] == [2, 5]
    assert result.state == TrialState.COMPLETE
    assert study.trials[-1].state == TrialState.WAITING


def test_disabled_and_invalid_configuration():
    study = optuna.create_study(pruner=make_pruner())
    assert isinstance(study.pruner, optuna.pruners.NopPruner)
    trial = study.ask()
    trial.report(99, step=1)
    assert not trial.should_prune()
    assert not trial.user_attrs
    for options in [{"min_references": 2}, {"min_references": 3.5}, {"version": 2}]:
        with pytest.raises(ValueError):
            PruningSpec(**options)
    for invalid in [
        new_study(direction="maximize"),
        new_study(directions=["minimize"] * 2),
    ]:
        with pytest.raises(ValueError, match="LightGBM"):
            TrialPruning(invalid.ask(), FixedMonitor())
    study = new_study()
    with pytest.raises(ValueError, match="표본"):
        TrialPruning(study.ask(), FixedMonitor(metric="mse"))
    study.set_user_attr("algorithm", "xgboost")
    with pytest.raises(ValueError, match="LightGBM"):
        TrialPruning(study.ask(), FixedMonitor())


def test_sqlite_reopen_and_prune_only_at_second_step(tmp_path):
    storage = f"sqlite:///{(tmp_path / 'study.db').as_posix()}"
    study = new_study(storage=storage, region="daejeon")
    for value in [2, 3, 4]:
        reference(study, [1, value])
    resumed = optuna.load_study(
        study_name="demo", storage=storage, pruner=make_pruner(PruningSpec())
    )
    resumed.set_user_attr("n_trials", 21)
    ended = []

    def objective(trial):
        monitor = FixedMonitor()
        monitor.info["targets"] = dict(reversed(monitor.info["targets"].items()))
        if trial.number == 3:
            with pytest.raises(optuna.TrialPruned) as error:
                run_models(trial, [0, 0, 8, 8, 1, 1], monitor=monitor)
            assert monitor.scores == list(HORIZON.targets[:4])
            raise error.value
        return run_models(trial, [1, 1, 1, 1, 100, 100], monitor=monitor)

    resumed.optimize(
        objective, n_trials=2, n_jobs=1, callbacks=[lambda s, t: ended.append(t.number)]
    )
    assert ended == [3, 4]
    persisted = optuna.load_study(study_name="demo", storage=storage)
    pruned, complete = persisted.trials[-2:]
    assert pruned.state == TrialState.PRUNED and pruned.value == 4
    assert pruned.intermediate_values == {1: 0, 2: 4}
    assert not pruned.user_attrs.get("interrupted")
    context = pruned.user_attrs["pruning_context"]
    assert pruned.user_attrs["pruning_steps"][-1] == {
        "method": "same_step_median",
        "version": 1,
        "selection_metric": "mae",
        "sample_id": context["sample_id"],
        "step": 2,
        "value": 4,
        "threshold": 3,
        "reference_count": 3,
        "completed_targets": 4,
        "skipped_targets": 2,
        "total_targets": 6,
        "pruned": True,
        "reason": "above_same_step_median",
    }
    assert (
        complete.state == TrialState.COMPLETE and complete.intermediate_values[3] == 34
    )
    assert complete.user_attrs["pruning_steps"][1]["reference_count"] == 3
    assert [r["trial"] for r in study_summary(persisted)["ranking"]] == [0, 1, 2, 4]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_pruner_rejects_invalid_report_even_without_references(value):
    trial = new_study().ask()
    TrialPruning(trial, FixedMonitor())
    trial.report(value, step=1)
    with pytest.raises(ValueError, match="중간 점수"):
        trial.should_prune()


def test_incomplete_metadata_cannot_open_comparison():
    study = new_study()
    trial = study.ask()
    monitor = FixedMonitor()
    del monitor.info["targets"][HORIZON.targets[-1]]["digest"]
    with pytest.raises(ValueError, match="표본"):
        TrialPruning(trial, monitor)
    study.set_user_attr("target_boundaries", [])
    with pytest.raises(ValueError, match="경계"):
        TrialPruning(trial, FixedMonitor())
    assert not trial.user_attrs


def test_policy_changes_and_budget_changes_have_different_effects():
    study = new_study(region="daejeon", metric="mse")
    monitor = FixedMonitor(metric="mse")
    study.set_user_attr("target_policy_version", "v1")
    for policy, weight in [("B", 1), ("C", 0.5), ("C", 1), ("C", 1)]:
        study.set_user_attr("target_policy", policy)
        study.set_user_attr("estimated_weight", weight)
        reference(study, [1], monitor=monitor)
    study.set_user_attr("n_trials", 30)
    study.set_user_attr("timeout_seconds", 60)
    study.optimize(lambda t: run_models(t, [2] * 6, monitor=monitor), n_trials=1)
    current = study.trials[-1]
    assert current.state == TrialState.COMPLETE
    assert current.user_attrs["pruning_steps"][0]["reference_count"] == 2


def test_pruned_callback_rejects_further_models():
    study = new_study()
    for _ in range(3):
        reference(study, [1])
    trial = study.ask()
    monitor = FixedMonitor()
    callback = TrialPruning(trial, monitor)
    first, second, third = HORIZON.targets[:3]
    model = FixedModel(2)
    callback.on_model(first, model)
    with pytest.raises(optuna.TrialPruned):
        callback.on_model(second, model)
    with pytest.raises(ValueError, match="종료"):
        callback.on_model(third, model)
    result = study.tell(trial, state=TrialState.PRUNED)
    assert len(result.user_attrs["pruning_steps"]) == 1
    assert monitor.scores == [first, second]
