"""Select a supported Model C training algorithm and resolve its settings."""

import unicodedata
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
    "ALGORITHM_LABELS",
    "MODEL_ALGORITHMS",
    "RUN_TITLE_LIMIT",
    "TRAINING_ALGORITHMS",
    "load_training_settings",
    "resolve_training_settings",
    "training_schema",
    "validate_run_title",
]

RUN_TITLE_LIMIT = 80


def validate_run_title(raw: str) -> str:
    """웹·CLI와 모델 학습기가 같은 한 줄 제목을 사용한다."""
    title = raw.strip()
    # 양끝의 탭·개행도 거부하고 이모지를 잇는 ZWJ는 허용한다.
    if len(title) > RUN_TITLE_LIMIT or any(
        unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in raw
    ):
        raise ValueError(f"실행 제목은 한 줄에 {RUN_TITLE_LIMIT}자 이내로 입력하세요.")
    return title


_ALGORITHMS = {
    "lightgbm": (LIGHTGBM_SCHEMA, resolve_lightgbm_settings),
    "xgboost": (XGBOOST_SCHEMA, resolve_xgboost_settings),
    "catboost": (CATBOOST_SCHEMA, resolve_catboost_settings),
    "random_forest": (RANDOM_FOREST_SCHEMA, resolve_random_forest_settings),
}
ALGORITHM_LABELS = {key: schema.algorithm for key, (schema, _) in _ALGORITHMS.items()}
TRAINING_ALGORITHMS = MODEL_ALGORITHMS = tuple(_ALGORITHMS)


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
