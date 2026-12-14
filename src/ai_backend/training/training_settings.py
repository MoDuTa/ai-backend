"""Select a supported Model C training algorithm and resolve its settings."""

from collections.abc import Mapping

from ai_backend.training.catboost_settings import (
    CATBOOST_SCHEMA,
    resolve_catboost_settings,
)
from ai_backend.training.lightgbm_settings import (
    LIGHTGBM_SCHEMA,
    resolve_lightgbm_settings,
)
from ai_backend.training.random_forest_settings import (
    RANDOM_FOREST_SCHEMA,
    resolve_random_forest_settings,
)
from ai_backend.training.settings_schema import SettingsSchema, load_training_settings
from ai_backend.training.xgboost_settings import (
    XGBOOST_SCHEMA,
    resolve_xgboost_settings,
)

__all__ = [
    "MODEL_ALGORITHMS",
    "TRAINING_ALGORITHMS",
    "load_training_settings",
    "resolve_training_settings",
    "training_schema",
]

_ALGORITHMS = {
    "lightgbm": (LIGHTGBM_SCHEMA, resolve_lightgbm_settings),
    "xgboost": (XGBOOST_SCHEMA, resolve_xgboost_settings),
    "catboost": (CATBOOST_SCHEMA, resolve_catboost_settings),
    "random_forest": (RANDOM_FOREST_SCHEMA, resolve_random_forest_settings),
}
MODEL_ALGORITHMS = tuple(_ALGORITHMS)
# Keep the dashboard, Prefect and Optuna on their supported subset.
TRAINING_ALGORITHMS = ("lightgbm", "xgboost", "catboost")


def _algorithm_config(algorithm: str):
    if not isinstance(algorithm, str) or algorithm not in _ALGORITHMS:
        raise ValueError(
            f"지원하는 학습 알고리즘은 {', '.join(MODEL_ALGORITHMS)}입니다."
        )
    return _ALGORITHMS[algorithm]


def training_schema(algorithm: str) -> SettingsSchema:
    """The settings, defaults and dependencies used by the selected training backend."""
    schema, _ = _algorithm_config(algorithm)
    return schema


def resolve_training_settings(
    algorithm: str,
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    _, resolve = _algorithm_config(algorithm)
    return resolve(settings, rounds=rounds, threads=threads)
