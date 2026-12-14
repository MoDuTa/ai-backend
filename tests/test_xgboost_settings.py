import json
import math
import os

import numpy as np
import pytest
import xgboost as xgb

from ai_backend.training.lightgbm_settings import resolve_lightgbm_settings
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
    resolve_training_settings,
)
from ai_backend.training.xgboost_settings import resolve_xgboost_settings


def test_dispatch_uses_only_selected_algorithm_and_preserves_lightgbm():
    assert TRAINING_ALGORITHMS == ("lightgbm", "xgboost", "catboost", "random_forest")
    assert resolve_training_settings("lightgbm") == resolve_lightgbm_settings()
    defaults = resolve_training_settings("xgboost")
    assert defaults["tree_method"] == "hist" and defaults["device"] == "cpu"
    assert defaults["objective"] == "reg:squarederror" and defaults["rounds"] == 120
    assert defaults["seed"] == 42 and defaults["nthread"] == min(4, os.cpu_count() or 1)
    assert "num_threads" not in defaults and "huber_slope" not in defaults
    with pytest.raises(ValueError, match="알고리즘"):
        resolve_training_settings("unknown")
    with pytest.raises(ValueError, match="num_leaves"):
        resolve_training_settings("xgboost", {"num_leaves": 16})


def test_resolved_xgboost_settings_round_trip(tmp_path):
    settings_file = tmp_path / "학습 설정.json"
    settings_file.write_text(
        json.dumps(
            {
                "loss": "MAE",
                "eta": 0.12,
                "n_estimators": 21,
                "min_split_loss": 1,
                "lambda": 1.7,
                "n_jobs": 2,
                "grow_policy": "lossguide",
                "max_leaves": 20,
            }
        ),
        encoding="utf-8-sig",
    )
    settings = load_training_settings(settings_file)
    resolved = resolve_training_settings("xgboost", settings, rounds=21, threads=2)
    assert resolved["grow_policy"] == "lossguide" and resolved["max_leaves"] == 20
    assert resolved["objective"] == "reg:absoluteerror"
    assert resolved["gamma"] == 1.0 and resolved["reg_lambda"] == 1.7
    assert resolved["nthread"] == 2 and resolved["learning_rate"] == 0.12
    assert "n_estimators" not in resolved and "n_estimators" in settings
    assert (
        resolve_training_settings("xgboost", json.loads(json.dumps(resolved)))
        == resolved
    )


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"objective": "binary:logistic"}, "objective"),
        ({"learning_rate": math.inf}, "learning_rate"),
        ({"max_depth": True}, "max_depth"),
        ({"subsample": 0}, "subsample"),
        ({"tree_method": "exact"}, "tree_method"),
        ({"device": "cuda"}, "device"),
        ({"max_bin": 1}, "max_bin"),
        ({"grow_policy": "invalid"}, "grow_policy"),
        ({"huber_slope": 1.1}, "reg:pseudohubererror"),
        ({"max_delta_step": 0.1}, "count:poisson"),
        ({"nthread": 1, "n_jobs": 2}, "nthread"),
        ({"loss": "huber", "huber_slope": 0}, "huber_slope"),
    ],
)
def test_xgboost_rejects_invalid_settings(settings, field):
    with pytest.raises(ValueError, match=field):
        resolve_xgboost_settings(settings)


@pytest.mark.parametrize(
    ("objective", "extra"),
    [
        ("reg:squarederror", {}),
        ("reg:absoluteerror", {}),
        ("reg:pseudohubererror", {"huber_slope": 0.8}),
        ("count:poisson", {"max_delta_step": 0.8}),
    ],
)
def test_locked_xgboost_accepts_resolved_objectives(objective, extra):
    settings = resolve_training_settings(
        "xgboost", {"objective": objective, **extra}, rounds=2, threads=1
    )
    assert resolve_xgboost_settings(settings) == settings
    features = np.arange(60, dtype=np.float32).reshape(-1, 1)
    matrix = xgb.DMatrix(features, label=features[:, 0] % 6 + 1, nthread=1)
    rounds = settings.pop("rounds")
    model = xgb.train(settings, matrix, num_boost_round=rounds)
    assert model.num_boosted_rounds() == 2
    assert np.isfinite(model.predict(matrix)).all()
