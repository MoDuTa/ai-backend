"""Validated Optuna search spaces shared by all four regression targets of a study."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType

from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import FixedTrial, Trial

from ai_backend.training.settings_schema import NumericSetting
from ai_backend.training.training_settings import (
    resolve_training_settings,
    training_schema,
)


@dataclass(frozen=True)
class NumericRange:
    low: int | float
    high: int | float
    log: bool = False

    def suggest(self, trial: Trial | FixedTrial, name: str, *, low=None, high=None):
        lower = self.low if low is None else low
        upper = self.high if high is None else high
        if isinstance(self.low, int):
            return trial.suggest_int(name, lower, upper, log=self.log)
        return trial.suggest_float(name, lower, upper, log=self.log)


def _range(name: str, spec: object, rule: NumericSetting) -> NumericRange:
    if isinstance(spec, Mapping):
        if not {"low", "high"} <= spec.keys() <= {"low", "high", "log"}:
            raise ValueError(f"{name} 범위에는 low, high와 선택적 log만 지정하세요.")
        raw_low, raw_high = spec["low"], spec["high"]
        log = spec.get("log", False)
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        raw_low, raw_high = spec
        log = False
    else:
        raise ValueError(f"{name} 범위의 최솟값과 최댓값이 필요합니다.")
    low, high = rule.validate(name, raw_low), rule.validate(name, raw_high)
    if low > high:
        raise ValueError(f"{name} 최솟값은 최댓값보다 클 수 없습니다.")
    if type(log) is not bool or (log and low <= 0):
        raise ValueError(
            f"{name}의 log는 불리언이며 로그 탐색 최솟값은 양수여야 합니다."
        )
    return NumericRange(low, high, log)


def _options(name: str, raw: object, allowed: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError(f"{name} 후보를 하나 이상 선택하세요.")
    if any(not isinstance(item, str) or item not in allowed for item in raw):
        raise ValueError(f"{name} 후보는 {', '.join(allowed)} 중에서 선택하세요.")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{name} 후보가 중복됩니다.")
    return tuple(raw)


@dataclass(frozen=True)
class TuningSpace:
    algorithm: str
    objectives: tuple[str, ...]
    ranges: Mapping[str, NumericRange]
    fixed_settings: Mapping[str, object]
    choices: Mapping[str, tuple[str, ...]]

    def to_dict(self) -> dict:
        """A self-contained JSON description accepted again by build_tuning_space."""
        return {
            "algorithm": self.algorithm,
            "objectives": list(self.objectives),
            "fixed_settings": dict(self.fixed_settings),
            "ranges": {key: asdict(value) for key, value in self.ranges.items()},
            "choices": {key: list(value) for key, value in self.choices.items()},
        }

    def validate_trial(self, params: dict | None, settings: dict) -> None:
        """Replay only the recorded draws, including conditional and fixed settings."""
        if not isinstance(params, dict) or not params:
            raise ValueError("Trial의 탐색 파라미터가 필요합니다.")
        schema = training_schema(self.algorithm)
        for name in self.ranges:
            if name in params:
                schema.numeric[name].validate(name, params[name])
        replay = FixedTrial(params)
        sampled = self.sample(replay)
        # FixedTrial only warns when a value falls outside the conditional bounds.
        for name, distribution in replay.distributions.items():
            if not isinstance(distribution, (IntDistribution, FloatDistribution)):
                continue
            if not distribution.low <= params[name] <= distribution.high:
                raise ValueError(f"Trial의 {name} 값이 탐색 범위를 벗어났습니다.")
        if sampled != settings or replay.params != params:
            raise ValueError("Trial의 실제 학습 설정이 탐색 범위·고정값과 일치하지 않습니다.")

    def sample(self, trial: Trial | FixedTrial) -> dict:
        schema = training_schema(self.algorithm)
        selected = {
            "objective": trial.suggest_categorical("objective", self.objectives)
        }
        # grow_policy precedes boosting_type in CatBoost's schema. Non-symmetric trees
        # always use Plain, without changing a categorical distribution across trials.
        for name, allowed in schema.choices.items():
            if name == "boosting_type" and selected["grow_policy"] != "SymmetricTree":
                selected[name] = "Plain"
            elif name in self.choices:
                selected[name] = trial.suggest_categorical(name, self.choices[name])
            else:
                selected[name] = self.fixed_settings.get(name, allowed[0])
        for name, value in self.fixed_settings.items():
            rule = schema.numeric.get(name)
            if name not in selected and (
                not rule or not rule.inactive_reason(selected)
            ):
                selected[name] = value
        for name, interval in self.ranges.items():
            if schema.numeric[name].inactive_reason(selected):
                continue
            if self.algorithm == "lightgbm" and name in (
                "bagging_freq",
                "bagging_fraction",
            ):
                continue
            selected[name] = interval.suggest(trial, name)
        if self.algorithm == "lightgbm":
            self._sample_bagging(trial, selected)
        return resolve_training_settings(self.algorithm, selected)

    def _sample_bagging(self, trial: Trial | FixedTrial, selected: dict) -> None:
        # LightGBM enables bagging only when BOTH frequency > 0 and fraction < 1.
        freq = self.ranges.get("bagging_freq")
        fraction = self.ranges.get("bagging_fraction")
        if freq is None and fraction is None:
            return
        fixed_fraction = selected.get("bagging_fraction", 1.0)
        fraction_low = fraction.low if fraction else fixed_fraction
        fraction_high = fraction.high if fraction else fixed_fraction
        if freq:
            low = freq.low if fraction_high == 1 else max(1, freq.low)
            high = freq.high if fraction_low < 1 else 0
            selected["bagging_freq"] = freq.suggest(
                trial, "bagging_freq", low=low, high=high
            )
        if selected.get("bagging_freq", 0) == 0:
            selected["bagging_fraction"] = 1.0
        elif fraction:
            selected["bagging_fraction"] = fraction.suggest(
                trial,
                "bagging_fraction",
                high=min(fraction.high, math.nextafter(1.0, 0.0)),
            )


def tuning_space_from_config(algorithm: str, config: Mapping | None) -> TuningSpace:
    """Read a saved or user-supplied search space without modifying its source."""
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("탐색 공간은 JSON 객체여야 합니다.")
    options = dict(config or {})
    if options.pop("algorithm", algorithm) != algorithm:
        raise ValueError("탐색 공간의 알고리즘이 선택한 알고리즘과 다릅니다.")
    if unknown := options.keys() - {
        "objectives",
        "ranges",
        "fixed_settings",
        "choices",
    }:
        raise ValueError(f"알 수 없는 탐색 설정입니다. {', '.join(sorted(unknown))}")
    return build_tuning_space(algorithm, **options)


def build_tuning_space(
    algorithm: str,
    *,
    objectives: Sequence[str] | None = None,
    ranges: Mapping | None = None,
    fixed_settings: Mapping | None = None,
    choices: Mapping | None = None,
) -> TuningSpace:
    """Use the backend's numeric types, constraints, conditional fields and loss names.

    Explicit ranges replace the suggested numeric space. Setting equal endpoints
    keeps small test studies inexpensive, and fixed_settings also supports runtime options.
    """
    schema = training_schema(algorithm)
    for value in (ranges, fixed_settings, choices):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(
                "ranges, fixed_settings, choices는 설정 이름과 값의 객체여야 합니다."
            )
    fixed = {}
    for key, value in (fixed_settings or {}).items():
        name = schema.aliases.get(key, key)
        if name in fixed:
            raise ValueError(f"{name} 고정값이 중복됩니다.")
        if name in schema.numeric:
            value = schema.numeric[name].validate(name, value)
        elif name in schema.choices:
            _options(name, [value], schema.choices[name])
        elif name in schema.fixed:
            if (
                type(value) is not type(schema.fixed[name])
                or value != schema.fixed[name]
            ):
                raise ValueError(f"{name}은 {schema.fixed[name]!r} 고정 설정입니다.")
        elif name != "objective":
            raise ValueError(f"지원하지 않는 {algorithm} 고정 설정입니다. {name}")
        fixed[name] = value

    if "objective" in fixed:
        if objectives is not None:
            raise ValueError(
                "손실함수는 objectives 또는 fixed_settings 한 곳에 지정하세요."
            )
        loss = fixed.pop("objective")
        # A saved CatBoost Huber config carries its delta inside the native loss string.
        if (
            algorithm == "catboost"
            and isinstance(loss, str)
            and loss.strip().lower().startswith("huber:")
        ):
            native = resolve_training_settings(algorithm, {"loss_function": loss})[
                "loss_function"
            ]
            loss, delta = native.split(":delta=")
            if "delta" in fixed and fixed["delta"] != float(delta):
                raise ValueError("Huber delta 고정값이 손실함수 값과 다릅니다.")
            fixed["delta"] = float(delta)
        objectives = [loss]
    raw_losses = tuple(schema.objectives) if objectives is None else objectives
    if not isinstance(raw_losses, (list, tuple)) or not all(
        isinstance(v, str) for v in raw_losses
    ):
        raise ValueError("objectives는 손실함수 이름 목록이어야 합니다.")
    normalized = [
        schema.objective_aliases.get(v.strip().lower(), v.strip().lower())
        for v in raw_losses
    ]
    losses = _options("objective", normalized, tuple(schema.objectives))

    # Pin machine-dependent execution defaults so another PC can reproduce the same space.
    fixed.setdefault(schema.thread_key, schema.numeric[schema.thread_key].default)
    category_spaces = {}
    requested_choices = choices if choices is not None else {}
    if (
        choices is None
        and ranges is None
        and "bootstrap_type" in schema.choices
        and "bootstrap_type" not in fixed
    ):
        requested_choices = {"bootstrap_type": schema.choices["bootstrap_type"]}
    for name, candidates in requested_choices.items():
        if name not in schema.choices or name in fixed:
            raise ValueError(
                f"{name}은 지원하지 않거나 이미 고정된 범주형 탐색 설정입니다."
            )
        category_spaces[name] = _options(name, candidates, schema.choices[name])

    def candidates(name):
        return category_spaces.get(name, (fixed.get(name, schema.choices[name][0]),))

    if algorithm == "catboost":
        growers, boosters = candidates("grow_policy"), candidates("boosting_type")
        if "Ordered" in boosters and "SymmetricTree" not in growers:
            raise ValueError(
                "Ordered를 탐색하려면 grow_policy에 SymmetricTree가 필요합니다."
            )
        if "Plain" not in boosters and any(g != "SymmetricTree" for g in growers):
            raise ValueError("비대칭 grow_policy를 탐색하려면 Plain이 필요합니다.")

    def reachable(rule):
        if rule.objective and rule.objective not in losses:
            return False
        if rule.applies_when:
            selector, allowed = rule.applies_when
            return any(v in allowed for v in candidates(selector))
        return True

    for name in fixed:
        if name in schema.numeric and not reachable(schema.numeric[name]):
            raise ValueError(
                f"{name} 고정값은 선택한 손실함수·설정에서 사용되지 않습니다."
            )
    if ranges is None:
        ranges = {
            name: {
                "low": rule.search_range[0],
                "high": rule.search_range[1],
                "log": name == "learning_rate",
            }
            for name, rule in schema.numeric.items()
            if rule.search_range
            and name not in fixed
            and reachable(rule)
            and (not rule.advanced or rule.objective or rule.applies_when)
        }
    numeric = {}
    for key, spec in ranges.items():
        name = schema.aliases.get(key, key)
        rule = schema.numeric.get(name)
        if not rule or rule.search_range is None:
            raise ValueError(f"{name}은 탐색 가능한 수치 파라미터가 아닙니다.")
        if name in fixed or name in numeric:
            raise ValueError(f"{name} 탐색 범위가 고정값 또는 다른 범위와 중복됩니다.")
        if not reachable(rule):
            raise ValueError(
                f"{name} 탐색 범위는 선택한 손실함수·설정에서 사용되지 않습니다."
            )
        numeric[name] = _range(name, spec, rule)

    if algorithm == "lightgbm":

        def bounds(name):
            if name in numeric:
                return numeric[name].low, numeric[name].high
            value = fixed.get(name, schema.numeric[name].default)
            return value, value

        fraction_low, _ = bounds("bagging_fraction")
        _, freq_high = bounds("bagging_freq")
        can_enable = fraction_low < 1 and freq_high > 0
        if not can_enable and (fraction_low < 1 or freq_high > 0):
            raise ValueError(
                "bagging_fraction < 1을 탐색할 때는 양수 bagging_freq가 필요합니다."
            )
    return TuningSpace(
        algorithm,
        losses,
        MappingProxyType(
            {name: numeric[name] for name in schema.numeric if name in numeric}
        ),
        MappingProxyType(fixed),
        MappingProxyType(category_spaces),
    )
