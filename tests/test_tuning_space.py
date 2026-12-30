import json

import optuna
import pytest
from optuna.trial import FixedTrial

from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    resolve_training_settings,
    training_schema,
)
from ai_backend.training.tuning_space import build_tuning_space


@pytest.mark.parametrize("algorithm", TRAINING_ALGORITHMS)
def test_common_space_samples_each_loss_and_replays_on_locked_engine_settings(
    algorithm,
):
    schema = training_schema(algorithm)
    ratio = "max_samples" if algorithm == "random_forest" else "learning_rate"
    space = build_tuning_space(
        algorithm,
        ranges={
            "n_estimators": [1, 2],
            ratio: {"low": 0.01, "high": 0.2, "log": True},
        },
        fixed_settings={schema.thread_key: 1},
    )
    assert (
        build_tuning_space(**json.loads(json.dumps(space.to_dict()))).to_dict()
        == space.to_dict()
    )
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=123))
    for objective in schema.objectives:
        study.enqueue_trial({"objective": objective})

    def objective(trial):
        sampled = space.sample(trial)
        assert sampled == resolve_training_settings(algorithm, sampled)
        assert sampled["rounds"] in (1, 2) and sampled[schema.thread_key] == 1
        trial.set_user_attr("settings", sampled)
        return sampled[ratio]

    study.optimize(objective, n_trials=len(schema.objectives))
    assert [t.params["objective"] for t in study.trials] == list(schema.objectives)
    for trial in study.trials:
        assert space.sample(FixedTrial(trial.params)) == trial.user_attrs["settings"]
        space.validate_trial(trial.params, trial.user_attrs["settings"])
    default = build_tuning_space(algorithm)
    if algorithm == "random_forest":
        assert set(default.ranges) == {
            "rounds",
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "max_samples",
        }
        assert not default.ranges["max_samples"].log
    else:
        assert default.ranges["learning_rate"].log
    assert set(default.objectives) == set(schema.objectives)


def test_inactive_catboost_selectors_never_generate_invalid_settings():
    space = build_tuning_space(
        "catboost",
        objectives=["MAE", "Huber"],
        ranges={
            "rounds": [1, 1],
            "bagging_temperature": [0.2, 0.9],
            "subsample": [0.5, 0.8],
            "delta": [0.5, 1.5],
        },
        choices={
            "bootstrap_type": ["Bayesian", "Bernoulli"],
            "grow_policy": ["SymmetricTree", "Depthwise"],
            "boosting_type": ["Ordered", "Plain"],
        },
    )
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=123))
    for objective in space.objectives:
        for bootstrap, grow in (
            ("Bayesian", "SymmetricTree"),
            ("Bernoulli", "Depthwise"),
        ):
            study.enqueue_trial(
                {
                    "objective": objective,
                    "bootstrap_type": bootstrap,
                    "grow_policy": grow,
                }
            )

    def evaluate(trial):
        settings = space.sample(trial)
        assert ("bagging_temperature" in trial.params) == (
            settings["bootstrap_type"] == "Bayesian"
        )
        assert ("subsample" in trial.params) == (
            settings["bootstrap_type"] == "Bernoulli"
        )
        assert ("delta" in trial.params) == settings["loss_function"].startswith(
            "Huber:"
        )
        if settings["grow_policy"] == "Depthwise":
            assert (
                settings["boosting_type"] == "Plain"
                and "boosting_type" not in trial.params
            )
        return 1.0

    study.optimize(evaluate, n_trials=4)
    for trial in study.trials:
        space.validate_trial(trial.params, space.sample(FixedTrial(trial.params)))


@pytest.mark.parametrize("freq", [0, 1, 2])
def test_lightgbm_replay_checks_conditional_bagging_range(freq):
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        ranges={"bagging_freq": [0, 2], "bagging_fraction": [0.5, 0.9]},
    )
    params = {"objective": "regression", "bagging_freq": freq}
    if freq:
        params["bagging_fraction"] = 0.7
    settings = resolve_training_settings("lightgbm", params)
    if freq == 0:
        with pytest.raises(ValueError, match="bagging_freq"):
            space.validate_trial(params, settings)
    else:
        space.validate_trial(params, settings)


def test_lightgbm_only_proposes_jointly_valid_bagging_values():
    space = build_tuning_space(
        "lightgbm",
        objectives=["mae"],
        ranges={
            "bagging_fraction": [0.5, 1.0],
            "bagging_freq": [0, 2],
        },
    )
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=22))
    study.enqueue_trial({"bagging_freq": 0})
    study.enqueue_trial({"bagging_freq": 2})

    def evaluate(trial):
        settings = space.sample(trial)
        assert (settings["bagging_freq"] == 0) == (settings["bagging_fraction"] == 1.0)
        assert ("bagging_fraction" in trial.params) == (settings["bagging_freq"] > 0)
        return 0.0

    study.optimize(evaluate, n_trials=2)
    for trial in study.trials:
        space.validate_trial(trial.params, space.sample(FixedTrial(trial.params)))


@pytest.mark.parametrize(
    ("algorithm", "args", "field"),
    [
        ("xgboost", {"objectives": []}, "objective"),
        ("lightgbm", {"ranges": {"rounds": [3, 1]}}, "rounds"),
        ("lightgbm", {"ranges": {"rounds": [0, 1]}}, "rounds"),
        (
            "catboost",
            {"ranges": {"learning_rate": {"low": 0.1, "high": 0.2, "log": "true"}}},
            "log",
        ),
        (
            "xgboost",
            {"ranges": {"learning_rate": {"low": 0, "high": 0.2, "log": True}}},
            "log",
        ),
        ("xgboost", {"ranges": {"rounds": [1.25, 5]}}, "rounds"),
        ("lightgbm", {"ranges": {"seed": [1, 3]}}, "seed"),
        ("catboost", {"ranges": {"thread_count": [1, 2]}}, "thread_count"),
        ("catboost", {"ranges": {"delta": [1, 2]}, "objectives": ["MAE"]}, "delta"),
        ("lightgbm", {"objectives": ["MAE", "regression_l1"]}, "중복"),
        (
            "catboost",
            {"choices": {"boosting_type": ["Ordered"], "grow_policy": ["Depthwise"]}},
            "SymmetricTree",
        ),
        ("lightgbm", {"fixed_settings": {"bagging_fraction": 0.8}}, "bagging_freq"),
        (
            "lightgbm",
            {"fixed_settings": {"rounds": 2}, "ranges": {"n_estimators": [1, 4]}},
            "중복",
        ),
    ],
)
def test_invalid_study_space_fails_before_any_trial(algorithm, args, field):
    with pytest.raises(ValueError, match=field):
        build_tuning_space(algorithm, **args)


def test_native_catboost_huber_settings_and_range_order_round_trip():
    native = resolve_training_settings(
        "catboost", {"loss": "Huber", "delta": 1.25}, rounds=1, threads=1
    )
    frozen = build_tuning_space("catboost", fixed_settings=native, ranges={})
    assert frozen.sample(FixedTrial({"objective": "Huber"})) == native
    with pytest.raises(ValueError, match="delta"):
        build_tuning_space("catboost", fixed_settings={**native, "delta": 2}, ranges={})

    # A JSON export may sort keys. Each parameter should still consume the same draw.
    space = build_tuning_space(
        "xgboost",
        ranges={"max_depth": [2, 5], "learning_rate": [0.01, 0.1], "rounds": [1, 4]},
    )
    restored = build_tuning_space(
        **json.loads(json.dumps(space.to_dict(), sort_keys=True))
    )
    assert tuple(space.ranges) == tuple(restored.ranges)
