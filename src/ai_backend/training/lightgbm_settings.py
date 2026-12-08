"""Validated LightGBM settings shared by Model C training, stored runs and retries."""

import os
from collections.abc import Mapping

from ai_backend.training.settings_schema import (
    DEFAULT_ROUNDS,
    NumericSetting,
    SettingsSchema,
    load_training_settings,
)

load_lightgbm_settings = load_training_settings
LIGHTGBM_OBJECTIVES = {
    "regression_l1": "절대오차 (MAE)",
    "regression": "제곱오차 (MSE)",
    "huber": "Huber",
    "poisson": "Poisson",
}
_FIXED_SETTINGS = {"metric": "mae", "force_col_wise": True, "verbosity": -1}

# sklearn 별칭과 네이티브 파라미터가 섞여도 저장 형식은 항상 오른쪽 키를 사용한다.
_ALIASES = {
    "loss": "objective",
    "n_estimators": "rounds",
    "num_iterations": "rounds",
    "min_child_samples": "min_data_in_leaf",
    "min_split_gain": "min_gain_to_split",
    "subsample": "bagging_fraction",
    "subsample_freq": "bagging_freq",
    "colsample_bytree": "feature_fraction",
    "reg_alpha": "lambda_l1",
    "reg_lambda": "lambda_l2",
    "random_state": "seed",
    "n_jobs": "num_threads",
}
LIGHTGBM_NUMERIC_SETTINGS = {
    "rounds": NumericSetting(
        "모델별 학습 반복 횟수", DEFAULT_ROUNDS, 1, search_range=(100, 1500)
    ),
    "seed": NumericSetting("난수 시드", 42, -(2**31), advanced=True),
    "num_threads": NumericSetting(
        "학습에 사용할 스레드 수", min(4, os.cpu_count() or 1), 1, advanced=True
    ),
    "learning_rate": NumericSetting(
        "학습률", 0.1, 0, open_minimum=True, search_range=(0.01, 0.2)
    ),
    "num_leaves": NumericSetting(
        "트리당 최대 잎 수", 31, 2, 131072, search_range=(15, 127)
    ),
    "max_depth": NumericSetting(
        "트리 최대 깊이 (0 이하는 무제한)", -1, -(2**31), search_range=(3, 12)
    ),
    "min_data_in_leaf": NumericSetting(
        "잎 하나에 필요한 최소 표본 수", 20, 0, search_range=(5, 100)
    ),
    "min_gain_to_split": NumericSetting(
        "분할에 필요한 최소 이득", 0.0, 0, search_range=(0, 1), advanced=True
    ),
    "bagging_fraction": NumericSetting(
        "행 샘플링 비율",
        1.0,
        0,
        1,
        open_minimum=True,
        search_range=(0.5, 1),
        advanced=True,
    ),
    "bagging_freq": NumericSetting(
        "행 샘플링 주기 (0은 끔)", 0, 0, search_range=(1, 10), advanced=True
    ),
    "feature_fraction": NumericSetting(
        "트리마다 사용할 피처 비율",
        1.0,
        0,
        1,
        open_minimum=True,
        search_range=(0.5, 1),
        advanced=True,
    ),
    "lambda_l1": NumericSetting(
        "L1 정규화 강도", 0.0, 0, search_range=(0, 10), advanced=True
    ),
    "lambda_l2": NumericSetting(
        "L2 정규화 강도", 0.0, 0, search_range=(0, 10), advanced=True
    ),
    "max_bin": NumericSetting(
        "피처를 나눌 최대 구간 수", 255, 2, search_range=(31, 255), advanced=True
    ),
    "alpha": NumericSetting(
        "Huber 손실 전환점",
        0.9,
        0,
        open_minimum=True,
        search_range=(0.1, 2),
        objective="huber",
    ),
    "poisson_max_delta_step": NumericSetting(
        "Poisson 최적화 안정화 계수",
        0.7,
        0,
        open_minimum=True,
        search_range=(0.1, 2),
        objective="poisson",
        advanced=True,
    ),
}

_LIGHTGBM_SCHEMA = SettingsSchema(
    algorithm="LightGBM",
    objectives=LIGHTGBM_OBJECTIVES,
    default_objective="regression_l1",
    objective_aliases={"mae": "regression_l1", "mse": "regression"},
    aliases=_ALIASES,
    numeric=LIGHTGBM_NUMERIC_SETTINGS,
    fixed=_FIXED_SETTINGS,
    thread_key="num_threads",
)


def resolve_lightgbm_settings(
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    effective = _LIGHTGBM_SCHEMA.resolve(settings, rounds=rounds, threads=threads)
    if effective["max_depth"] <= 0:
        effective["max_depth"] = -1
    if (effective["bagging_fraction"] < 1) != (effective["bagging_freq"] > 0):
        raise ValueError(
            "행 샘플링은 bagging_fraction < 1과 bagging_freq > 0을 함께 지정해야 합니다."
        )
    return effective
