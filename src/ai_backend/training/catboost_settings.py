"""CPU CatBoost regression settings for a four-target Model C run."""

import os
from collections.abc import Mapping

from ai_backend.training.settings_schema import (
    DEFAULT_ROUNDS,
    NumericSetting,
    SettingsSchema,
)

CATBOOST_OBJECTIVES = {
    "RMSE": "제곱오차 (RMSE)",
    "MAE": "절대오차 (MAE)",
    "Huber": "Huber",
    "Poisson": "Poisson",
}
CATBOOST_NUMERIC_SETTINGS = {
    "rounds": NumericSetting(
        "모델별 학습 반복 횟수", DEFAULT_ROUNDS, 1, search_range=(100, 1500)
    ),
    "thread_count": NumericSetting(
        "학습에 사용할 스레드 수", min(4, os.cpu_count() or 1), 1, advanced=True
    ),
    "random_seed": NumericSetting("난수 시드", 42, 0, advanced=True),
    "learning_rate": NumericSetting(
        "학습률", 0.05, 0, open_minimum=True, search_range=(0.01, 0.2)
    ),
    "depth": NumericSetting("트리 최대 깊이", 6, 1, 16, search_range=(4, 10)),
    "l2_leaf_reg": NumericSetting("L2 정규화 강도", 3.0, 0, search_range=(1, 10)),
    "random_strength": NumericSetting(
        "분할 점수의 무작위성", 1.0, 0, search_range=(0, 5), advanced=True
    ),
    "delta": NumericSetting(
        "Huber 손실 전환점",
        1.0,
        0,
        open_minimum=True,
        search_range=(0.1, 2),
        objective="Huber",
    ),
    "bagging_temperature": NumericSetting(
        "Bayesian Bootstrap 가중치의 무작위성",
        1.0,
        0,
        search_range=(0, 5),
        advanced=True,
        applies_when=("bootstrap_type", ("Bayesian",)),
    ),
    "subsample": NumericSetting(
        "행 샘플링 비율",
        0.8,
        0,
        1,
        open_minimum=True,
        search_range=(0.5, 1),
        advanced=True,
        applies_when=("bootstrap_type", ("Bernoulli", "MVS")),
    ),
}
_CATBOOST_SCHEMA = SettingsSchema(
    algorithm="CatBoost",
    objectives=CATBOOST_OBJECTIVES,
    default_objective="RMSE",
    objective_aliases={
        "rmse": "RMSE",
        "mse": "RMSE",
        "mae": "MAE",
        "poisson": "Poisson",
        "huber": "Huber",
    },
    aliases={
        "loss": "objective",
        "loss_function": "objective",
        "iterations": "rounds",
        "n_estimators": "rounds",
        "num_boost_round": "rounds",
        "max_depth": "depth",
        "reg_lambda": "l2_leaf_reg",
        "seed": "random_seed",
        "random_state": "random_seed",
        "num_threads": "thread_count",
        "n_jobs": "thread_count",
        "huber_delta": "delta",
    },
    numeric=CATBOOST_NUMERIC_SETTINGS,
    fixed={
        "task_type": "CPU",
        "allow_writing_files": False,
        "allow_const_label": True,
        "verbose": False,
        "use_best_model": False,
        "eval_metric": "MAE",
    },
    thread_key="thread_count",
    choices={
        "bootstrap_type": ("Bayesian", "Bernoulli", "MVS", "No"),
        "grow_policy": ("SymmetricTree", "Depthwise", "Lossguide"),
        "boosting_type": ("Plain", "Ordered"),
    },
)


def resolve_catboost_settings(
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    """Render Huber's delta in CatBoost's native loss string so the manifest is replayable."""
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("CatBoost 설정은 설정 이름과 값으로 구성된 객체여야 합니다.")
    options = dict(settings) if settings is not None else {}
    delta_rule = CATBOOST_NUMERIC_SETTINGS["delta"]
    for key in ("objective", "loss", "loss_function"):
        loss = options.get(key)
        if isinstance(loss, str) and loss.strip().lower().startswith("huber:"):
            argument = loss.strip().split(":", 1)[1].split("=", 1)
            if len(argument) != 2 or argument[0].lower() != "delta":
                raise ValueError("Huber 손실함수 형식은 Huber:delta=양수 입니다.")
            try:
                delta = float(argument[1])
            except ValueError as exc:
                raise ValueError("Huber 손실함수의 delta는 양수여야 합니다.") from exc
            delta = delta_rule.validate("delta", delta)
            if (
                "delta" in options
                and delta_rule.validate("delta", options["delta"]) != delta
            ):
                raise ValueError("Huber delta 설정이 서로 다르게 지정됐습니다.")
            options["delta"] = delta
            options[key] = "Huber"
    effective = _CATBOOST_SCHEMA.resolve(options, rounds=rounds, threads=threads)
    if (
        effective["boosting_type"] == "Ordered"
        and effective["grow_policy"] != "SymmetricTree"
    ):
        raise ValueError(
            "Ordered boosting_type에는 grow_policy=SymmetricTree가 필요합니다."
        )
    loss = effective.pop("objective")
    if loss == "Huber":
        loss = f"Huber:delta={effective.pop('delta')}"
    effective["loss_function"] = loss
    return effective
