"""CPU histogram tree settings supported by XGBoost Model C training."""

import os
from collections.abc import Mapping

from ai_backend.training.settings_schema import (
    DEFAULT_ROUNDS,
    NumericSetting,
    SettingsSchema,
)

XGBOOST_OBJECTIVES = {
    "reg:squarederror": "제곱오차 (MSE)",
    "reg:absoluteerror": "절대오차 (MAE)",
    "reg:pseudohubererror": "Pseudo-Huber",
    "count:poisson": "Poisson",
}

XGBOOST_NUMERIC_SETTINGS = {
    "rounds": NumericSetting(
        "모델별 학습 반복 횟수", DEFAULT_ROUNDS, 1, search_range=(100, 1500)
    ),
    "seed": NumericSetting("난수 시드", 42, 0, advanced=True),
    "nthread": NumericSetting(
        "학습에 사용할 스레드 수", min(4, os.cpu_count() or 1), 1, advanced=True
    ),
    "learning_rate": NumericSetting("학습률", 0.3, 0, 1, search_range=(0.01, 0.2)),
    "max_depth": NumericSetting(
        "트리 최대 깊이 (0은 무제한)", 6, 0, search_range=(3, 12)
    ),
    "min_child_weight": NumericSetting(
        "자식 노드의 최소 헤시안 합", 1.0, 0, search_range=(0.1, 10)
    ),
    "gamma": NumericSetting(
        "분할에 필요한 최소 손실 감소량", 0.0, 0, search_range=(0, 5), advanced=True
    ),
    "subsample": NumericSetting(
        "행 샘플링 비율",
        1.0,
        0,
        1,
        open_minimum=True,
        search_range=(0.5, 1),
        advanced=True,
    ),
    "colsample_bytree": NumericSetting(
        "트리마다 사용할 피처 비율",
        1.0,
        0,
        1,
        open_minimum=True,
        search_range=(0.5, 1),
        advanced=True,
    ),
    "reg_alpha": NumericSetting(
        "L1 정규화 강도", 0.0, 0, search_range=(0, 10), advanced=True
    ),
    "reg_lambda": NumericSetting(
        "L2 정규화 강도", 1.0, 0, search_range=(0, 10), advanced=True
    ),
    "max_bin": NumericSetting(
        "히스토그램 최대 구간 수", 256, 2, search_range=(32, 256), advanced=True
    ),
    "max_leaves": NumericSetting(
        "트리당 최대 잎 수 (0은 무제한)", 0, 0, search_range=(15, 127), advanced=True
    ),
    "huber_slope": NumericSetting(
        "Pseudo-Huber 손실 전환점",
        1.0,
        0,
        open_minimum=True,
        search_range=(0.1, 2),
        objective="reg:pseudohubererror",
    ),
    "max_delta_step": NumericSetting(
        "Poisson 잎 가중치 갱신 한도",
        0.7,
        0,
        search_range=(0.1, 2),
        objective="count:poisson",
        advanced=True,
    ),
}
_XGBOOST_SCHEMA = SettingsSchema(
    algorithm="XGBoost",
    objectives=XGBOOST_OBJECTIVES,
    default_objective="reg:squarederror",
    objective_aliases={
        "mae": "reg:absoluteerror",
        "mse": "reg:squarederror",
        "huber": "reg:pseudohubererror",
        "poisson": "count:poisson",
    },
    aliases={
        "loss": "objective",
        "n_estimators": "rounds",
        "num_boost_round": "rounds",
        "eta": "learning_rate",
        "min_split_loss": "gamma",
        "alpha": "reg_alpha",
        "lambda": "reg_lambda",
        "random_state": "seed",
        "n_jobs": "nthread",
        "num_threads": "nthread",
    },
    numeric=XGBOOST_NUMERIC_SETTINGS,
    fixed={
        "eval_metric": "mae",
        "tree_method": "hist",
        "device": "cpu",
        "booster": "gbtree",
    },
    choices={"grow_policy": ("depthwise", "lossguide")},
    thread_key="nthread",
)


def resolve_xgboost_settings(
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    return _XGBOOST_SCHEMA.resolve(settings, rounds=rounds, threads=threads)
