import pytest

from ai_backend.training.training_settings import (
    resolve_training_settings,
    training_schema,
)


def test_random_forest_defaults_and_sklearn_aliases():
    defaults = resolve_training_settings("random_forest")
    assert defaults == {
        "objective": "squared_error",
        "rounds": 100,
        "max_depth": 12,
        "min_samples_leaf": 30,
        "max_features": 0.7,
        "max_samples": 0.2,
        "bootstrap": True,
        "random_state": 42,
        "n_jobs": 2,
    }
    assert training_schema("random_forest").thread_key == "n_jobs"
    selected = resolve_training_settings(
        "random_forest",
        {"criterion": "mae", "n_estimators": 7, "seed": 123},
        threads=1,
    )
    assert selected == defaults | {
        "objective": "absolute_error",
        "rounds": 7,
        "random_state": 123,
        "n_jobs": 1,
    }
    assert resolve_training_settings("random_forest", selected) == selected
    with pytest.raises(ValueError, match="rounds"):
        resolve_training_settings("random_forest", {"n_estimators": 3}, rounds=4)


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_estimators", 0),
        ("max_features", 0),
        ("max_samples", 1.1),
        ("max_samples", float("nan")),
        ("max_depth", None),
        ("min_samples_leaf", True),
        ("n_jobs", -1),
        ("bootstrap", False),
        ("criterion", "gini"),
        ("learning_rate", 0.1),
    ],
)
def test_random_forest_rejects_invalid_parameters(name, value):
    with pytest.raises(ValueError):
        resolve_training_settings("random_forest", {name: value})
