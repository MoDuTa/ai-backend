"""Validated settings shared by Model C training, stored runs and workflow retries."""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROUNDS = 120
LIGHTGBM_OBJECTIVES = {
    "regression_l1": "절대오차 (MAE)",
    "regression": "제곱오차 (MSE)",
    "huber": "Huber",
    "poisson": "Poisson",
}
_FIXED_SETTINGS = {"metric": "mae", "force_col_wise": True, "verbosity": -1}
_INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class NumericSetting:
    """The default determines the JSON type; search ranges are suggestions for tuning."""

    label: str
    default: int | float
    minimum: int | float
    maximum: int | float | None = None
    open_minimum: bool = False
    search_range: tuple[int | float, int | float] | None = None
    objective: str | None = None
    advanced: bool = False

    def validate(self, name: str, value: object) -> int | float:
        if isinstance(self.default, int):
            if type(value) is not int or not (-(2**31) <= value <= _INT32_MAX):
                raise ValueError(f"{name}은 32비트 정수여야 합니다.")
        else:
            if type(value) not in (float, int):
                raise ValueError(f"{name}은 유한한 숫자여야 합니다.")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name}은 유한한 숫자여야 합니다.") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name}은 유한한 숫자여야 합니다.")
        if value < self.minimum or (self.open_minimum and value == self.minimum):
            limit = "초과" if self.open_minimum else "이상"
            raise ValueError(f"{name}은 {self.minimum} {limit}여야 합니다.")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{name}은 {self.maximum} 이하여야 합니다.")
        return value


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


def load_lightgbm_settings(path: Path) -> dict:
    """Load an overrides object from a UTF-8 JSON file, including PowerShell BOMs."""
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"LightGBM 설정 JSON을 읽을 수 없습니다 ({path}): {exc}"
        ) from exc
    if not isinstance(settings, dict):
        raise ValueError(  # noqa: TRY004 -- invalid JSON document content
            f"LightGBM 설정 JSON에는 설정 이름과 값으로 구성된 객체가 필요합니다 ({path})."
        )
    return settings


def resolve_lightgbm_settings(
    settings: Mapping[str, object] | None = None,
    *,
    rounds: int | None = None,
    threads: int | None = None,
) -> dict:
    """Resolve overrides, aliases and run options to one JSON-serializable effective config."""
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("LightGBM 설정은 설정 이름과 값으로 구성된 객체여야 합니다.")
    items = list(settings.items()) if settings is not None else []
    if rounds is not None:
        items.append(("rounds", rounds))
    if threads is not None:
        items.append(("num_threads", threads))

    overrides = {}
    for key, value in items:
        name = _ALIASES.get(key, key)
        if name in LIGHTGBM_NUMERIC_SETTINGS:
            value = LIGHTGBM_NUMERIC_SETTINGS[name].validate(name, value)
            if name == "max_depth" and value <= 0:
                value = -1
        elif name == "objective":
            if isinstance(value, str):
                value = value.strip().lower()
                value = {"mae": "regression_l1", "mse": "regression"}.get(value, value)
            if not isinstance(value, str) or value not in LIGHTGBM_OBJECTIVES:
                raise ValueError(
                    f"지원하는 objective는 {', '.join(LIGHTGBM_OBJECTIVES)}입니다."
                )
        elif name in _FIXED_SETTINGS:
            fixed = _FIXED_SETTINGS[name]
            if type(value) is not type(fixed) or value != fixed:
                raise ValueError(f"{name}은 {fixed!r} 고정 설정입니다.")
        else:
            raise ValueError(f"지원하지 않는 LightGBM 설정입니다. {key}")
        if name in overrides and overrides[name] != value:
            raise ValueError(f"{name} 설정이 서로 다르게 지정됐습니다.")
        overrides[name] = value

    objective = overrides.get("objective", "regression_l1")
    effective = {"objective": objective, **_FIXED_SETTINGS}
    for name, rule in LIGHTGBM_NUMERIC_SETTINGS.items():
        if rule.objective is None or rule.objective == objective:
            effective[name] = overrides.get(name, rule.default)
        elif name in overrides:
            raise ValueError(
                f"{name}은 {rule.objective} 손실함수에서만 사용할 수 있습니다."
            )
    if (effective["bagging_fraction"] < 1) != (effective["bagging_freq"] > 0):
        raise ValueError(
            "행 샘플링은 bagging_fraction < 1과 bagging_freq > 0을 함께 지정해야 합니다."
        )
    return effective
