import json

import pytest

from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    resolve_training_settings,
    training_schema,
)
from ai_backend.training.tuning_space import build_tuning_space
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


@pytest.mark.parametrize("algorithm", TRAINING_ALGORITHMS)
def test_tuning_form_starts_with_the_exact_backend_space(algorithm):
    state = TrainingSettingsState()
    state.set_algorithm(algorithm)
    state.set_mode("optuna")
    assert state.trial_count == 20
    assert state.tuning_space().to_dict() == build_tuning_space(algorithm).to_dict()
    state.trial_input = "5"
    assert state.trial_count == 5
    state.trial_input = "5.9"
    with pytest.raises(ValueError, match="Trial"):
        _ = state.trial_count


def test_random_forest_recommendation_opens_in_custom_form():
    state = TrainingSettingsState()
    settings = resolve_training_settings(
        "random_forest",
        {"criterion": "mae", "n_estimators": 51, "max_samples": 0.33, "n_jobs": 1},
    )
    state.load_trial("random_forest", settings)
    assert state.algorithm == "random_forest" and state.mode == "custom"
    assert state.resolved() == settings
    state.set_value("max_samples", "0.5")
    assert state.resolved() == settings | {"max_samples": 0.5}


def test_tuning_edits_persist_per_algorithm_and_follow_selected_objectives():
    state = TrainingSettingsState()
    state.set_mode("optuna")
    draft = state.tuning_draft
    draft["objectives"] = ["huber"]
    draft["ranges"]["alpha"].update(low="0.15", high="0.2")
    draft["ranges"]["rounds"].update(low="2", high="1")
    with pytest.raises(ValueError, match="rounds"):
        state.tuning_space()
    state.set_algorithm("catboost")
    assert state.tuning_space().to_dict() == build_tuning_space("catboost").to_dict()
    state.set_algorithm("lightgbm")
    draft["ranges"]["rounds"]["high"] = "3"
    assert state.tuning_space().ranges["alpha"].low == 0.15
    draft["objectives"] = ["regression"]
    assert "alpha" not in state.tuning_space().ranges
    draft["objectives"] = []
    with pytest.raises(ValueError, match="후보"):
        state.tuning_space()


@pytest.mark.parametrize(
    ("algorithm", "overrides"),
    [
        ("lightgbm", {"objective": "huber", "alpha": 1.75}),
        ("xgboost", {"objective": "count:poisson", "max_delta_step": 0.9}),
        (
            "catboost",
            {
                "loss_function": "Huber:delta=0.37",
                "bootstrap_type": "Bernoulli",
                "subsample": 0.73,
            },
        ),
    ],
)
def test_loading_a_recommendation_restores_all_native_settings(algorithm, overrides):
    state = TrainingSettingsState()
    state.set_mode("optuna")
    effective = resolve_training_settings(algorithm, {"rounds": 11, **overrides})
    source = ({"validation_months": ["2024-03"]}, {"training_settings": effective})
    state.load_trial(algorithm, effective, source=source)
    assert state.mode == "custom" and state.algorithm == algorithm
    assert state.resolved() == effective
    state.set_value("rounds", "12")
    assert state.resolved() == {**effective, "rounds": 12}
    with pytest.raises(ValueError, match="전체"):
        state.load_trial(algorithm, {"rounds": 11})
    assert state.resolved()["rounds"] == 12
    assert state.recommendation == source
    state.set_mode("default")
    assert state.recommendation is None
    state.set_mode("custom")
    other = "xgboost" if algorithm == "lightgbm" else "lightgbm"
    state.set_algorithm(other)
    assert state.recommendation is None
    state.set_algorithm(algorithm)
    assert state.recommendation == source
    state.reset()
    assert state.recommendation is None


@pytest.mark.parametrize("algorithm", TRAINING_ALGORITHMS)
@pytest.mark.parametrize("mode", ["custom", "optuna"])
def test_tab_settings_round_trip(algorithm, mode):
    state = TrainingSettingsState()
    state.set_algorithm(algorithm)
    state.set_mode(mode)
    if mode == "optuna":
        state.trial_input = "37"
        spec = next(iter(state.active_tuning_ranges().values()))
        spec["high"] = str(spec["low"])
    restored = TrainingSettingsState.from_tab(
        json.loads(json.dumps(state.tab_snapshot()))
    )
    assert restored.algorithm == algorithm and restored.mode == mode
    if mode == "optuna":
        assert restored.trial_count == 37
        assert restored.tuning_space() == state.tuning_space()
    else:
        assert restored.resolved() == state.resolved()


def test_tab_cannot_restore_unverified_study_or_invalid_bounds():
    state = TrainingSettingsState()
    state.load_trial("lightgbm", state.resolved(), source=({}, {}))
    assert TrainingSettingsState.from_tab(state.tab_snapshot()).mode == "default"
    with pytest.raises(ValueError):
        TrainingSettingsState.from_tab(
            {"mode": "optuna", "bounds": {"missing": [0, 1]}}
        )
