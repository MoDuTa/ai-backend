import json

import pytest

from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    resolve_training_settings,
    training_schema,
)
from ai_backend.ui.training_settings_state import TrainingSettingsState


@pytest.mark.parametrize("algorithm", TRAINING_ALGORITHMS)
def test_form_defaults_are_exactly_the_backend_settings(algorithm):
    state = TrainingSettingsState()
    state.set_algorithm(algorithm)
    assert state.schema is training_schema(algorithm)
    assert (
        state.mode == "default"
        and state.values["objective"] == state.schema.default_objective
    )
    assert state.resolved() == resolve_training_settings(algorithm)
    state.set_mode("custom")
    assert state.resolved() == resolve_training_settings(algorithm)


def test_drafts_survive_algorithm_and_mode_switches_and_reset_is_local():
    state = TrainingSettingsState()
    with pytest.raises(ValueError, match="사용자 정의"):
        state.set_value("rounds", "8")
    state.set_mode("custom")
    state.set_value("rounds", "41")
    state.set_algorithm("catboost")
    state.set_value("rounds", "")
    with pytest.raises(ValueError, match="rounds"):
        state.resolved()
    state.set_mode("default")
    assert state.resolved() == resolve_training_settings("catboost")
    assert state.values["rounds"] == state.schema.numeric["rounds"].default
    state.set_mode("custom")
    assert state.values["rounds"] == ""
    state.reset()
    assert state.resolved() == resolve_training_settings("catboost")
    state.set_algorithm("lightgbm")
    assert state.values["rounds"] == "41" and state.resolved()["rounds"] == 41


@pytest.mark.parametrize(
    ("algorithm", "objective", "field", "value"),
    [
        ("lightgbm", "huber", "alpha", "1.7"),
        ("xgboost", "reg:pseudohubererror", "huber_slope", 1.7),
        ("xgboost", "count:poisson", "max_delta_step", 0.4),
        ("catboost", "Huber", "delta", "0.7"),
    ],
)
def test_conditional_fields_are_omitted_and_restore_when_active(
    algorithm, objective, field, value
):
    state = TrainingSettingsState()
    state.set_mode("custom")
    state.set_algorithm(algorithm)
    assert field not in state.visible_numeric()
    state.set_value("objective", objective)
    assert field in state.visible_numeric()
    state.set_value(field, value)
    expected = resolve_training_settings(
        algorithm, {"objective": objective, field: float(value)}
    )
    assert state.resolved() == expected
    state.set_value(field, "")
    with pytest.raises(ValueError, match=field):
        state.resolved()
    state.set_value("objective", state.schema.default_objective)
    assert state.resolved() == resolve_training_settings(algorithm)
    state.set_value("objective", objective)
    assert state.values[field] == ""


def test_catboost_bootstrap_only_submits_relevant_values():
    state = TrainingSettingsState()
    state.set_mode("custom")
    state.set_algorithm("catboost")
    state.set_value("bagging_temperature", "")
    state.set_value("bootstrap_type", "Bernoulli")
    state.set_value("subsample", "0.34")
    assert (
        "subsample" in state.visible_numeric()
        and "bagging_temperature" not in state.visible_numeric()
    )
    assert state.resolved() == resolve_training_settings(
        "catboost", {"bootstrap_type": "Bernoulli", "subsample": 0.34}
    )
    state.set_value("bootstrap_type", "No")
    assert (
        "subsample" not in state.resolved()
        and "bagging_temperature" not in state.resolved()
    )


@pytest.mark.parametrize(
    ("value", "expected"), [("4", 4), (4.0, 4), ("4.000", 4), ("5e1", 50)]
)
def test_integer_controls_accept_integral_browser_values(value, expected):
    state = TrainingSettingsState()
    state.set_mode("custom")
    state.set_value("rounds", value)
    assert (
        state.resolved()["rounds"] == expected
        and type(state.resolved()["rounds"]) is int
    )


@pytest.mark.parametrize(
    "value",
    [True, False, -1, "", None, "0", 2.9, "7.000000000000000001", "2147483648", "NaN"],
)
def test_invalid_numeric_draft_does_not_block_editing_other_fields(value):
    state = TrainingSettingsState()
    state.set_mode("custom")
    state.set_value("rounds", value)
    state.set_value("learning_rate", "0.06")
    assert state.values["rounds"] is value
    with pytest.raises(ValueError, match="rounds"):
        state.resolved()
    state.set_value("rounds", "3.0")
    assert json.loads(json.dumps(state.resolved()))["learning_rate"] == 0.06


def test_backend_bounds_and_cross_field_conditions_still_apply():
    state = TrainingSettingsState()
    state.set_mode("custom")
    state.set_value("bagging_fraction", ".7")
    with pytest.raises(ValueError, match="bagging_freq"):
        state.resolved()
    state.set_value("bagging_freq", 1.0)
    assert state.resolved()["bagging_fraction"] == 0.7
    state.set_value("learning_rate", "0.0")
    with pytest.raises(ValueError, match="learning_rate"):
        state.resolved()
    with pytest.raises(ValueError, match="편집"):
        state.set_value("some_other_setting", 1)
