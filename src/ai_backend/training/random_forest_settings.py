"""CPU Random Forest settings for the four Model C count regressions."""

from collections.abc import Mapping

from ai_backend.training.settings_schema import NumericSetting, SettingsSchema

RANDOM_FOREST_SCHEMA = SettingsSchema(
    algorithm="Random Forest",
    objectives={
        "squared_error": "제곱오차 (MSE)",
        "absolute_error": "절대오차 (MAE)",
    },
    default_objective="squared_error",
    objective_aliases={"mse": "squared_error", "mae": "absolute_error"},
    aliases={
        "criterion": "objective",
        "loss": "objective",
        "n_estimators": "rounds",
        "seed": "random_state",
        "num_threads": "n_jobs",
    },
    numeric={
        "rounds": NumericSetting("트리 개수", 100, 1, search_range=(50, 300)),
        "max_depth": NumericSetting("트리 최대 깊이", 12, 1, search_range=(6, 16)),
        "min_samples_leaf": NumericSetting(
            "잎 노드의 최소 표본 수", 30, 1, search_range=(5, 100)
        ),
        "max_features": NumericSetting(
            "분할 시 고려할 피처 비율",
            0.7,
            0,
            1,
            open_minimum=True,
            search_range=(0.3, 1.0),
        ),
        "max_samples": NumericSetting(
            "트리별 복원 추출 비율",
            0.2,
            0,
            1,
            open_minimum=True,
            search_range=(0.05, 0.5),
        ),
        "random_state": NumericSetting("난수 시드", 42, 0, advanced=True),
        "n_jobs": NumericSetting("동시에 학습할 트리 수", 2, 1, advanced=True),
    },
    fixed={"bootstrap": True},
    thread_key="n_jobs",
)


def resolve_random_forest_settings(
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    return RANDOM_FOREST_SCHEMA.resolve(settings, rounds=rounds, threads=threads)
