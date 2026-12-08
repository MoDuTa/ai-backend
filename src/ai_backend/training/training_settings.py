"""Select a supported Model C training algorithm and resolve its settings."""

from collections.abc import Mapping

from ai_backend.training.catboost_settings import resolve_catboost_settings
from ai_backend.training.lightgbm_settings import resolve_lightgbm_settings
from ai_backend.training.settings_schema import load_training_settings
from ai_backend.training.xgboost_settings import resolve_xgboost_settings

__all__ = ["TRAINING_ALGORITHMS", "load_training_settings", "resolve_training_settings"]

_RESOLVERS = {
    "lightgbm": resolve_lightgbm_settings,
    "xgboost": resolve_xgboost_settings,
    "catboost": resolve_catboost_settings,
}
TRAINING_ALGORITHMS = tuple(_RESOLVERS)


def resolve_training_settings(
    algorithm: str,
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    if not isinstance(algorithm, str) or algorithm not in _RESOLVERS:
        raise ValueError(
            f"지원하는 학습 알고리즘은 {', '.join(TRAINING_ALGORITHMS)}입니다."
        )
    return _RESOLVERS[algorithm](settings, rounds=rounds, threads=threads)
