"""Types and validation used by the per-algorithm Model C settings schemas."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ROUNDS = 120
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
    applies_when: tuple[str, tuple[str, ...]] | None = None

    def inactive_reason(self, selections: Mapping[str, object]) -> str | None:
        """Use the same conditions when showing a field and validating a submitted run."""
        if self.applies_when is not None:
            selector, allowed = self.applies_when
            if selections.get(selector) not in allowed:
                return f"{selector}이(가) {', '.join(allowed)}일 때 사용할 수 있습니다."
        if self.objective is not None and self.objective != selections.get("objective"):
            return f"{self.objective} 손실함수에서만 사용할 수 있습니다."
        return None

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


def load_training_settings(path: Path) -> dict:
    """Load an overrides object from a UTF-8 JSON file, including PowerShell BOMs."""
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"학습 설정 JSON을 읽을 수 없습니다 ({path}): {exc}") from exc
    if not isinstance(settings, dict):
        raise ValueError(  # noqa: TRY004 -- invalid JSON document content
            f"학습 설정 JSON에는 설정 이름과 값으로 구성된 객체가 필요합니다 ({path})."
        )
    return settings


@dataclass(frozen=True)
class SettingsSchema:
    algorithm: str
    objectives: Mapping[str, str]
    default_objective: str
    objective_aliases: Mapping[str, str]
    aliases: Mapping[str, str]
    numeric: Mapping[str, NumericSetting]
    fixed: Mapping[str, object]
    thread_key: str
    choices: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def resolve(
        self,
        settings: Mapping[str, object] | None,
        *,
        rounds: int | None,
        threads: int | None,
    ) -> dict:
        """Apply defaults only after checking aliases and explicit run options for conflicts."""
        if settings is not None and not isinstance(settings, Mapping):
            raise ValueError(
                f"{self.algorithm} 설정은 설정 이름과 값으로 구성된 객체여야 합니다."
            )
        items = list(settings.items()) if settings is not None else []
        if rounds is not None:
            items.append(("rounds", rounds))
        if threads is not None:
            items.append((self.thread_key, threads))
        overrides = {}
        for key, value in items:
            name = self.aliases.get(key, key)
            if name in self.numeric:
                value = self.numeric[name].validate(name, value)
            elif name == "objective":
                if isinstance(value, str):
                    value = value.strip().lower()
                    value = self.objective_aliases.get(value, value)
                if not isinstance(value, str) or value not in self.objectives:
                    raise ValueError(
                        f"지원하는 objective는 {', '.join(self.objectives)}입니다."
                    )
            elif name in self.choices:
                if value not in self.choices[name]:
                    raise ValueError(
                        f"{name}은 {', '.join(self.choices[name])} 중 하나여야 합니다."
                    )
            elif name in self.fixed:
                fixed = self.fixed[name]
                if type(value) is not type(fixed) or value != fixed:
                    raise ValueError(f"{name}은 {fixed!r} 고정 설정입니다.")
            else:
                raise ValueError(f"지원하지 않는 {self.algorithm} 설정입니다. {key}")
            if name in overrides and overrides[name] != value:
                raise ValueError(f"{name} 설정이 서로 다르게 지정됐습니다.")
            overrides[name] = value

        objective = overrides.get("objective", self.default_objective)
        effective = {"objective": objective, **self.fixed}
        for name, choices in self.choices.items():
            effective[name] = overrides.get(name, choices[0])
        for name, rule in self.numeric.items():
            reason = rule.inactive_reason(effective)
            if reason is None:
                effective[name] = overrides.get(name, rule.default)
            elif name in overrides:
                raise ValueError(f"{name}은 {reason}")
        return effective
