import json
import math

import numpy as np
import pytest
from catboost import CatBoostRegressor

from ai_backend.training.training_settings import resolve_training_settings


def resolve(settings=None, **options):
    return resolve_training_settings("catboost", settings, **options)


def test_resolved_catboost_settings_use_native_loss_and_round_trip():
    options = {
        "loss": "huber",
        "huber_delta": 1.3,
        "n_estimators": 15,
        "seed": 7,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.5,
    }
    settings = resolve(options, rounds=15, threads=2)
    assert settings["loss_function"] == "Huber:delta=1.3"
    assert settings["rounds"] == 15 and settings["thread_count"] == 2
    assert settings["random_seed"] == 7 and settings["task_type"] == "CPU"
    assert not settings["allow_writing_files"] and settings["allow_const_label"]
    assert "delta" not in settings and "objective" not in settings
    assert "bagging_temperature" not in settings
    assert resolve(json.loads(json.dumps(settings))) == settings
    assert "n_estimators" in options and "rounds" not in options


@pytest.mark.parametrize(
    ("bootstrap", "sampling"),
    [
        ("Bayesian", {"bagging_temperature": 1.0}),
        ("Bernoulli", {"subsample": 0.8}),
        ("MVS", {"subsample": 0.8}),
        ("No", {}),
    ],
)
def test_bootstrap_returns_only_applicable_engine_options(bootstrap, sampling):
    settings = resolve({"bootstrap_type": bootstrap})
    assert {
        key: value
        for key, value in settings.items()
        if key in ("bagging_temperature", "subsample")
    } == sampling


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"bootstrap_type": "Bernoulli", "bagging_temperature": 1}, "bootstrap_type"),
        ({"bootstrap_type": "No", "subsample": 1}, "bootstrap_type"),
        ({"bootstrap_type": "Bayesian", "subsample": 0.5}, "bootstrap_type"),
        ({"bootstrap_type": "Poisson"}, "bootstrap_type"),
        ({"subsample": 0}, "subsample"),
        ({"grow_policy": "Lossguide", "boosting_type": "Ordered"}, "SymmetricTree"),
        ({"depth": 17}, "depth"),
        ({"loss": "RMSE", "delta": 0.8}, "Huber"),
        ({"loss_function": "Huber:delta=0"}, "delta"),
        ({"loss_function": "Huber:alpha=2"}, "delta"),
        ({"loss_function": "Huber:delta=1.3", "delta": 1.2}, "delta"),
        ({"loss_function": "Huber:delta=1.3", "huber_delta": True}, "delta"),
        ({"loss_function": "Huber:delta=1", "loss": "MAE"}, "objective"),
        ({"learning_rate": math.nan}, "learning_rate"),
        ({"allow_writing_files": True}, "allow_writing_files"),
    ],
)
def test_catboost_rejects_invalid_or_inactive_settings(settings, field):
    with pytest.raises(ValueError, match=field):
        resolve(settings)


@pytest.mark.parametrize("loss", ["MSE", "MAE", "Poisson", "Huber:delta=0.7"])
def test_locked_catboost_trains_with_supported_losses(tmp_path, monkeypatch, loss):
    monkeypatch.chdir(tmp_path)
    settings = resolve({"loss": loss}, rounds=2, threads=1)
    assert resolve(settings) == settings
    settings["iterations"] = settings.pop("rounds")
    features = np.arange(40, dtype=np.float32).reshape(20, 2)
    for labels in (np.arange(20) % 5, np.zeros(20)):
        model = CatBoostRegressor(**settings).fit(features, labels)
        assert model.tree_count_ == 2
        assert np.isfinite(model.predict(features)).all()
    assert list(tmp_path.iterdir()) == []
