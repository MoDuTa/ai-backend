"""Per-view draft settings for the Model C training form."""

from decimal import Decimal, InvalidOperation

from ai_backend.training.settings_schema import NumericSetting, SettingsSchema
from ai_backend.training.training_settings import (
    resolve_training_settings,
    training_schema,
)


def _number_input(value: object, rule: NumericSetting) -> object:
    """Parse browser input without rounding fractional edits to integer settings."""
    if type(value) not in (str, float):
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    if isinstance(rule.default, float):
        return number
    if number.is_integer():
        candidate = int(number)
        try:
            if not isinstance(value, str) or Decimal(value) == candidate:
                return candidate
        except InvalidOperation:
            return value
    return value


class TrainingSettingsState:
    def __init__(self) -> None:
        self.algorithm = "lightgbm"
        self.mode = "default"
        self._drafts: dict[str, dict[str, object]] = {}

    @property
    def schema(self) -> SettingsSchema:
        return training_schema(self.algorithm)

    @property
    def values(self) -> dict[str, object]:
        """Raw values for form controls, including inactive fields in a custom draft."""
        schema = self.schema
        values = {"objective": schema.default_objective}
        values.update({key: choices[0] for key, choices in schema.choices.items()})
        values.update({key: rule.default for key, rule in schema.numeric.items()})
        if self.mode == "custom":
            values.update(self._drafts.get(self.algorithm, {}))
        return values

    def set_algorithm(self, algorithm: str) -> None:
        training_schema(algorithm)
        self.algorithm = algorithm

    def set_mode(self, mode: str) -> None:
        if mode not in ("default", "custom"):
            raise ValueError("학습 모드는 기본 설정 또는 사용자 정의를 선택하세요.")
        self.mode = mode

    def set_value(self, key: str, value: object) -> None:
        if self.mode != "custom":
            raise ValueError("사용자 정의 모드에서 학습 설정을 변경할 수 있습니다.")
        if key not in self.values:
            raise ValueError(f"편집할 수 없는 학습 설정입니다. {key}")
        self._drafts.setdefault(self.algorithm, {})[key] = value

    def visible_numeric(self) -> dict[str, NumericSetting]:
        values = self.values
        return {
            name: rule
            for name, rule in self.schema.numeric.items()
            if rule.inactive_reason(values) is None
        }

    def reset(self) -> None:
        """Reset only the selected algorithm's custom draft."""
        self._drafts.pop(self.algorithm, None)

    def resolved(self) -> dict:
        if self.mode == "default":
            return resolve_training_settings(self.algorithm)
        values = self.values
        settings = {key: values[key] for key in ("objective", *self.schema.choices)}
        for key, rule in self.visible_numeric().items():
            settings[key] = _number_input(values[key], rule)
        return resolve_training_settings(self.algorithm, settings)
