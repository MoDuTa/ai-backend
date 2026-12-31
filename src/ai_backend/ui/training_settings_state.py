"""Per-view draft settings for the Model C training form."""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

from ai_backend.features.local_data import local_profile
from ai_backend.features.regions import SEOUL
from ai_backend.features.sharing_policy import run_local_only
from ai_backend.training.feature_selection import GRID_COLUMNS, seoul_weather_selected
from ai_backend.training.lightgbm_early_stopping import EarlyStoppingSpec
from ai_backend.training.period_evidence import saved_optuna_evidence
from ai_backend.training.seoul_weight import saved_weight
from ai_backend.training.settings_schema import NumericSetting, SettingsSchema
from ai_backend.training.training_settings import (
    resolve_training_settings,
    training_schema,
)
from ai_backend.training.tuning_options import TuningOptions, resolve_tuning_options
from ai_backend.training.tuning_pruning import PruningSpec
from ai_backend.training.tuning_space import TuningSpace, build_tuning_space


class CopiedSettings(NamedTuple):
    algorithm: str
    version: str
    validation_months: tuple[str, ...]
    local_only: bool
    training_features: tuple[str, ...] | None = None
    optuna_months: tuple[str, ...] = ()
    optuna_evidence: dict | None = None
    best_rounds_by_target: dict | None = None
    original_settings: dict | None = None
    policy: str | None = None
    max_minutes: int = 60
    region: str | None = None
    seoul_weight: float = 1.0
    has_grid: bool = False

    def compatible_rounds(self, settings, selection, groups, region):
        if (
            self.original_settings == settings and self.training_features == groups
            and self.policy == selection.policy and self.region == region
            and self.seoul_weight == selection.seoul_weight
            and self.max_minutes == selection.max_minutes
            and (region != SEOUL or groups is None or not self.has_grid or seoul_weather_selected(groups))
        ):
            return self.best_rounds_by_target
        return None


class PruningDraft:
    def __init__(self, spec: PruningSpec | None = None):
        self.enabled = spec is not None
        self.minimum = str((spec or PruningSpec()).min_references)

    def options(self) -> dict:
        if not self.enabled:
            return {}
        try:
            return {"pruning": {"min_references": int(self.minimum)}}
        except (TypeError, ValueError) as exc:
            raise ValueError("Pruning 최소 비교 후보 수에 정수를 입력하세요.") from exc


class EarlyStoppingDraft:
    def __init__(self, spec: EarlyStoppingSpec | None = None):
        self.enabled = spec is not None
        self.values = {k: str(v) for k, v in vars(spec or EarlyStoppingSpec()).items()}

    def options(self) -> dict:
        if not self.enabled:
            return {}
        try:
            return {"early_stopping": {
                k: float(v) if k == "min_delta" else int(v)
                for k, v in self.values.items()
            }}
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("조기 종료의 최소 반복 수, 미개선 횟수와 개선 폭을 확인하세요.") from exc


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


def startup_value(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    if not text.isascii() or not text.isdecimal():
        raise ValueError("TPE 초기 후보 수는 0 이상의 정수여야 합니다.")
    return int(text)


class TrainingSettingsState:
    def __init__(self) -> None:
        self.algorithm = "lightgbm"
        self.mode = "default"
        self.model_count = 4
        self._trials: dict[str, str | int] = {}
        self._presets: dict[str, str] = {}
        self.early = EarlyStoppingDraft()
        self.pruning = PruningDraft()
        self.monitor_rows = 4096
        self.monitor_metric = "mae"
        self._startups: dict[str, str] = {}
        self._search: dict[str, dict] = {}
        self._drafts: dict[str, dict[str, object]] = {}
        self._copied: dict[str, CopiedSettings] = {}
        self._recommendations: dict[str, tuple[dict, dict]] = {}

    def tab_snapshot(self) -> dict:
        """Keep editable inputs only. A recommended trial needs its original Study."""
        result = {"algorithm": self.algorithm, "mode": self.mode}
        if self.copied_model:
            result["mode"] = "default"
            result["reload_model"] = True
        elif self.recommendation:
            result["mode"] = "default"
            result["reload_trial"] = True
        elif self.mode == "custom":
            result["custom"] = self.resolved()
        elif self.mode == "optuna":
            result["trials"] = str(self.trial_input)
            result["tuning_options"] = self.tuning_options()
            result["objectives"] = self.tuning_draft["objectives"]
            result["bounds"] = {
                key: [spec["low"], spec["high"]]
                for key, spec in self.active_tuning_ranges().items()
            }
        return result

    @classmethod
    def from_tab(cls, values: dict) -> "TrainingSettingsState":
        state = cls()
        state.set_algorithm(values.get("algorithm", state.algorithm))
        state.set_mode(values.get("mode", state.mode))
        if state.mode == "custom":
            custom = values.get("custom")
            if not isinstance(custom, dict) or any(
                type(v) not in (str, float, int, bool) for v in custom.values()
            ):
                raise ValueError("저장된 학습 설정 형식 오류")
            state.load_trial(state.algorithm, custom)
        elif state.mode == "optuna":
            state.set_preset(values.get("tuning_options"))
            state.trial_input = values.get("trials", state.trial_input)
            _ = state.trial_count
            draft = state.tuning_draft
            losses = values.get("objectives", draft["objectives"])
            bounds = values.get("bounds", {})
            if not isinstance(losses, list) or not isinstance(bounds, dict):
                raise ValueError("저장된 탐색 설정 형식 오류")
            draft["objectives"] = losses
            for key, pair in bounds.items():
                if (
                    key not in draft["ranges"]
                    or not isinstance(pair, list)
                    or len(pair) != 2
                    or any(type(v) not in (str, int, float) for v in pair)
                ):
                    raise ValueError("저장된 탐색 범위 형식 오류")
                draft["ranges"][key].update(low=pair[0], high=pair[1])
            state.tuning_space()
        return state

    @property
    def recommendation(self) -> tuple[dict, dict] | None:
        if self.mode == "custom":
            return self._recommendations.get(self.algorithm)
        return None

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
        if mode not in ("default", "custom", "optuna"):
            raise ValueError("지원하는 학습 모드를 선택하세요.")
        self.mode = mode

    def set_value(self, key: str, value: object) -> None:
        if self.mode != "custom":
            raise ValueError("사용자 정의 모드에서 학습 설정을 변경할 수 있습니다.")
        if key not in self.values:
            raise ValueError(f"편집할 수 없는 학습 설정입니다. {key}")
        self._drafts.setdefault(self.algorithm, {})[key] = value

    @property
    def trial_input(self) -> str | int:
        return self._trials.get(self.algorithm, 20)

    @trial_input.setter
    def trial_input(self, value: str | int) -> None:
        self._trials[self.algorithm] = value

    @property
    def preset(self) -> str:
        return self._presets.get(self.algorithm, "standard")

    @property
    def startup_input(self) -> str:
        return self._startups.get(self.algorithm, "")

    @startup_input.setter
    def startup_input(self, value: str) -> None:
        self._startups[self.algorithm] = value

    def set_preset(self, options: dict | None) -> None:
        monitor = options.get("monitor") if isinstance(options, dict) else None
        metric = monitor.get("selection_metric", "mae") if isinstance(monitor, dict) else "mae"
        controls = resolve_tuning_options(self.algorithm, options, selection_metric=metric)
        if self.algorithm == "lightgbm" and (
            options is None or "early_stopping" in options or "pruning" in options
        ):
            self.pruning = PruningDraft(controls.pruning)
            self.early = EarlyStoppingDraft(controls.early_stopping)
            self.monitor_rows = controls.monitor.max_rows if controls.monitor else 4096
            self.monitor_metric = metric
        self._presets[self.algorithm] = controls.preset
        self.trial_input = controls.default_trials
        startup = controls.tpe_startup_trials
        self.startup_input = "" if startup is None else str(startup)
        # Keep inactive objective-specific intervals editable when reselected.
        draft = build_tuning_space(self.algorithm).to_dict()
        space = controls.space(self.algorithm).to_dict()
        draft["ranges"].update(space["ranges"])
        draft["objectives"] = space["objectives"]
        draft["fixed_settings"] = space["fixed_settings"]
        self._search[self.algorithm] = draft

    def tuning_options(self, metric: str | None = None) -> dict:
        return self.controls(metric).to_dict()

    def controls(self, metric: str | None = None) -> TuningOptions:
        extra = (self.early.options() | self.pruning.options()) if self.algorithm == "lightgbm" else {}
        if extra:
            extra["monitor"] = {"max_rows": self.monitor_rows}
        return resolve_tuning_options(
            self.algorithm,
            {"preset": self.preset, "tpe_startup_trials": startup_value(self.startup_input), **extra},
            selection_metric=metric or self.monitor_metric,
        )

    @property
    def trial_count(self) -> int:
        text = str(self.trial_input).strip()
        if not text.isascii() or not text.isdecimal() or int(text) < 1:
            raise ValueError("Trial 횟수는 1 이상의 정수여야 합니다.")
        return int(text)

    @property
    def tuning_draft(self) -> dict:
        if self.algorithm not in self._search:
            self._search[self.algorithm] = build_tuning_space(self.algorithm).to_dict()
        return self._search[self.algorithm]

    def active_tuning_ranges(self) -> dict:
        # Keep hidden objective-specific edits so a user can reselect that objective.
        draft = self.tuning_draft
        return {
            key: bounds
            for key, bounds in draft["ranges"].items()
            if not self.schema.numeric[key].objective
            or self.schema.numeric[key].objective in draft["objectives"]
        }

    def tuning_space(self) -> TuningSpace:
        draft = self.tuning_draft
        ranges = {
            key: {
                "low": _number_input(spec["low"], self.schema.numeric[key]),
                "high": _number_input(spec["high"], self.schema.numeric[key]),
                "log": spec["log"],
            }
            for key, spec in self.active_tuning_ranges().items()
        }
        return build_tuning_space(
            self.algorithm,
            objectives=draft["objectives"],
            ranges=ranges,
            choices=draft["choices"],
            fixed_settings=draft["fixed_settings"],
        )

    @property
    def copied_draft(self) -> CopiedSettings | None:
        """모드를 잠시 바꿔도 현재 알고리즘의 사용자 정의 초안은 유지한다."""
        return self._copied.get(self.algorithm)

    @property
    def copied_model(self) -> CopiedSettings | None:
        return self.copied_draft if self.mode == "custom" else None

    @property
    def training_features(self) -> tuple[str, ...] | None:
        if recommendation := self.recommendation:
            groups = recommendation[0].get("training_features")
            return tuple(groups) if groups is not None else None
        return self.copied_model.training_features if self.copied_model else None

    def load_model(self, item) -> None:
        """실제 적용값만 편집하고 원본의 평가 기간과 공유 제한은 보존한다."""
        values = item.manifest.get("training_settings")
        if not isinstance(values, dict) or not values:
            raise ValueError("저장된 학습 설정이 없습니다.")
        months = tuple(
            sorted(set(item.validation_months) | set(item.tuning_validation_months))
        )
        # 구판은 출처가 불분명한 선정 월도 계속 튜닝 월로 검사한다.
        optuna_months = set(item.tuning_validation_months).difference(
            item.manifest.get("copied_validation_months", ())
        )
        from ai_backend.features.target_bundle import policy_for

        evidence = saved_optuna_evidence(item.manifest)
        self.load_trial(item.algorithm, values)
        self._copied[item.algorithm] = CopiedSettings(
            item.algorithm,
            item.version,
            months,
            run_local_only(item.manifest) or local_profile(item.profile),
            getattr(item, "training_features", None),
            tuple(sorted(optuna_months)),
            evidence,
            item.manifest.get("best_rounds_by_target"),
            dict(values),
            policy_for(item.manifest),
            item.manifest.get("max_minutes", 60),
            item.manifest.get("region"),
            saved_weight(item.manifest),
            bool(GRID_COLUMNS.intersection(item.manifest.get("feature_columns", ()))),
        )

    def load_trial(
        self,
        algorithm: str,
        settings: Mapping,
        *,
        source: tuple[dict, dict] | None = None,
    ) -> None:
        """Open exactly the saved training settings as an editable custom draft."""
        effective = resolve_training_settings(algorithm, settings)
        if settings != effective:
            raise ValueError("추천 Trial에 실제 적용 설정 전체가 필요합니다.")
        draft = effective.copy()
        if algorithm == "catboost":
            loss, _, delta = draft.pop("loss_function").partition(":delta=")
            draft["objective"] = loss
            if delta:
                draft["delta"] = float(delta)
        self._copied.pop(algorithm, None)
        self._drafts[algorithm] = draft
        if source is None:
            self._recommendations.pop(algorithm, None)
        else:
            self._recommendations[algorithm] = source
        self.set_algorithm(algorithm)
        self.set_mode("custom")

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
        self._recommendations.pop(self.algorithm, None)
        self._copied.pop(self.algorithm, None)

    def resolved(self) -> dict:
        if self.mode == "optuna":
            raise ValueError("Optuna 모드에서는 탐색 범위를 사용합니다.")
        if self.mode == "default":
            return resolve_training_settings(self.algorithm)
        values = self.values
        settings = {key: values[key] for key in ("objective", *self.schema.choices)}
        for key, rule in self.visible_numeric().items():
            settings[key] = _number_input(values[key], rule)
        return resolve_training_settings(self.algorithm, settings)
