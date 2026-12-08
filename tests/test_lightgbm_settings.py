import json
import math
import os

import lightgbm as lgb
import numpy as np
import pytest

from ai_backend.training.lightgbm_settings import (
    DEFAULT_ROUNDS,
    load_lightgbm_settings,
    resolve_lightgbm_settings,
)


def test_resolve_default_and_aliases_without_mutating_input():
    defaults = resolve_lightgbm_settings()
    assert defaults["objective"] == "regression_l1"
    assert defaults["rounds"] == DEFAULT_ROUNDS == 120
    assert defaults["seed"] == 42
    assert defaults["num_threads"] == min(4, os.cpu_count() or 1)
    assert defaults["learning_rate"] == 0.1
    assert defaults["min_data_in_leaf"] == 20
    assert "alpha" not in defaults and "poisson_max_delta_step" not in defaults
    overrides = {
        "loss": "MSE",
        "n_estimators": 21,
        "n_jobs": 2,
        "reg_alpha": 1,
        "subsample": 0.8,
        "subsample_freq": 1,
    }
    resolved = resolve_lightgbm_settings(overrides, rounds=21, threads=2)
    assert resolved["objective"] == "regression" and resolved["metric"] == "mae"
    assert resolved["rounds"] == 21 and resolved["num_threads"] == 2
    assert resolved["lambda_l1"] == 1.0 and resolved["bagging_fraction"] == 0.8
    assert "reg_alpha" in overrides and "reg_alpha" not in resolved
    assert resolve_lightgbm_settings(json.loads(json.dumps(resolved))) == resolved


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"min_data_in_leaf": -1}, "min_data_in_leaf"),
        ({"learning_rate": math.inf}, "learning_rate"),
        ({"lambda_l2": math.nan}, "lambda_l2"),
        ({"num_leaves": 1}, "num_leaves"),
        ({"num_leaves": 131073}, "num_leaves"),
        ({"num_threads": True}, "num_threads"),
        ({"seed": 2**40}, "seed"),
        ({"rounds": 2.5}, "rounds"),
        ({"max_bin": "31"}, "max_bin"),
        ({"subsample": 0}, "bagging_fraction"),
        ({"subsample": 0.8}, "bagging_freq"),
        ({"subsample_freq": 2}, "bagging_fraction"),
        ({"force_col_wise": 1}, "force_col_wise"),
        ({"objective": ["huber"]}, "objective"),
        ({"objective": "binary"}, "objective"),
        ({"objective": "regression", "alpha": 1.1}, "huber"),
        ({"objective": "huber", "poisson_max_delta_step": 1}, "poisson"),
        ({"max_bins_typo": 12}, "max_bins_typo"),
        ({"rounds": 20, "n_estimators": 10}, "rounds"),
    ],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        resolve_lightgbm_settings(settings)


def test_legacy_arguments_cannot_silently_override_settings():
    with pytest.raises(ValueError, match="rounds"):
        resolve_lightgbm_settings({"n_estimators": 3}, rounds=2)
    with pytest.raises(ValueError, match="num_threads"):
        resolve_lightgbm_settings({"n_jobs": 4}, threads=3)


@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("regression", {}),
        ("regression_l1", {}),
        ("huber", {"alpha": 1.2}),
        ("poisson", {"poisson_max_delta_step": 0.8}),
    ],
)
def test_locked_engine_accepts_resolved_objectives(objective, extra):
    settings = resolve_lightgbm_settings(
        {"objective": objective, **extra}, rounds=2, threads=1
    )
    assert resolve_lightgbm_settings(settings) == settings
    engine_params = settings.copy()
    rounds = engine_params.pop("rounds")
    features = np.arange(100, dtype=np.float32).reshape(100, 1)
    model = lgb.train(
        engine_params,
        lgb.Dataset(features, label=features[:, 0] % 5 + 1),
        num_boost_round=rounds,
    )
    assert np.isfinite(model.predict(features, num_threads=1)).all()


def test_load_lightgbm_settings_from_utf8_bom_and_report_invalid_json(tmp_path):
    path = tmp_path / "학습 설정.json"
    path.write_text('{"objective":"huber","alpha":0.6}', encoding="utf-8-sig")
    assert load_lightgbm_settings(path) == {"objective": "huber", "alpha": 0.6}
    for invalid in ("[]", "{"):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="학습 설정.json"):
            load_lightgbm_settings(path)
