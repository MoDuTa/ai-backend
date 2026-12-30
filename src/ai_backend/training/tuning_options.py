"""Versioned search controls, independent of model parameters and snapshot formats."""

import inspect
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import optuna

from ai_backend.training.lightgbm_early_stopping import EarlyStoppingSpec
from ai_backend.training.model_c_metrics import normalize_selection_metric
from ai_backend.training.training_settings import training_schema
from ai_backend.training.tuning_monitor import MonitorSpec, validate_monitor_metadata
from ai_backend.training.tuning_pruning import PruningSpec
from ai_backend.training.tuning_space import (
    TuningSpace,
    build_tuning_space,
    tuning_space_from_config,
)

FAST = "lightgbm-fast"
PRESETS = ("standard", FAST)
_DEFAULT_STARTUP = (
    inspect.signature(optuna.samplers.TPESampler).parameters["n_startup_trials"].default
)


@dataclass(frozen=True)
class TuningOptions:
    version: int = 2
    preset: str = "standard"
    tpe_startup_trials: int | None = None
    early_stopping: EarlyStoppingSpec | None = None
    pruning: PruningSpec | None = None
    monitor: MonitorSpec | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def default_trials(self) -> int:
        return 5 if self.preset == FAST else 20

    def space(self, algorithm: str, config: Mapping | None = None) -> TuningSpace:
        # Once edited or persisted, the complete space takes precedence over defaults.
        if self.preset == FAST and algorithm != "lightgbm":
            raise ValueError("빠른 탐색은 LightGBM에서만 지원합니다.")
        if self.preset == FAST and config is None:
            return build_tuning_space(
                algorithm,
                objectives=["regression"],
                fixed_settings={"num_threads": 4},
                ranges={
                    "rounds": (120, 300),
                    "learning_rate": {"low": 0.04, "high": 0.12, "log": True},
                    "num_leaves": (15, 63),
                    "max_depth": (4, 8),
                    "min_data_in_leaf": (20, 100),
                },
            )
        space = tuning_space_from_config(algorithm, config)
        self.validate_space(space)
        return space

    def validate_space(self, space: TuningSpace) -> None:
        if self.preset == FAST:
            if space.algorithm != "lightgbm":
                raise ValueError("빠른 탐색은 LightGBM에서만 지원합니다.")
            if space.fixed_settings["num_threads"] > 4:
                raise ValueError("빠른 탐색은 최대 4스레드까지 지원합니다.")

    def startup_notice(self, sampler: str, n_trials: int) -> str:
        if sampler != "tpe":
            return ""
        startup = self.tpe_startup_trials
        if startup is None:
            startup = _DEFAULT_STARTUP
        if startup >= n_trials:
            return (
                f"TPE 초기 후보 {startup}개가 전체 목표 {n_trials}개 이상입니다. "
                "적응형 탐색에 들어가지 못할 수 있습니다."
            )
        return ""


def resolve_tuning_options(
    algorithm: str,
    tuning_options: Mapping | None = None,
    *,
    sampler: str = "tpe",
    selection_metric: str = "mae",
) -> TuningOptions:
    """Normalize new inputs. Only a missing field in a saved study denotes v1."""
    training_schema(algorithm)
    if sampler not in ("tpe", "random"):
        raise ValueError("Sampler는 tpe 또는 random을 선택하세요.")
    if tuning_options is not None and not isinstance(tuning_options, Mapping):
        raise ValueError("tuning_options는 JSON 객체여야 합니다.")
    raw = dict(tuning_options or {})
    if unknown := raw.keys() - {f.name for f in fields(TuningOptions)}:
        raise ValueError(f"지원하지 않는 튜닝 옵션입니다. {unknown}")
    version = raw.get("version", 2)
    if type(version) is not int or version != 2:
        raise ValueError(f"지원하지 않는 tuning_options 버전입니다. {version}")
    preset = raw.get("preset", "standard")
    if preset not in PRESETS:
        raise ValueError("지원하지 않는 탐색 프리셋입니다.")
    if preset == FAST:
        if algorithm != "lightgbm":
            raise ValueError("빠른 탐색은 LightGBM에서만 지원합니다.")
        if sampler == "tpe":
            raw.setdefault("tpe_startup_trials", 2)
    startup = raw.get("tpe_startup_trials")
    if startup is not None:
        if sampler != "tpe":
            raise ValueError("초기 후보 수는 TPE에서만 지정할 수 있습니다.")
        if type(startup) is not int or startup < 0:
            raise ValueError("TPE 초기 후보 수는 0 이상의 정수여야 합니다.")
    early = raw.get("early_stopping")
    pruning = raw.get("pruning")
    monitor = raw.get("monitor")
    if early is None and pruning is None:
        if monitor is not None:
            raise ValueError("Early Stopping 또는 Pruning을 사용할 때만 monitor를 지정하세요.")
    else:
        if algorithm != "lightgbm":
            raise ValueError("Early Stopping과 Pruning은 LightGBM에서만 지원합니다.")
        if any(v is not None and not isinstance(v, Mapping) for v in (early, pruning, monitor)):
            raise ValueError("early_stopping, pruning, monitor는 JSON 객체여야 합니다.")
        metric = normalize_selection_metric(selection_metric)
        try:
            if early is not None:
                raw["early_stopping"] = EarlyStoppingSpec(**early)
            if pruning is not None:
                raw["pruning"] = PruningSpec(**pruning)
            raw["monitor"] = MonitorSpec(
                **{"selection_metric": metric, **(monitor or {})}
            )
        except (TypeError, OverflowError) as exc:
            raise ValueError("지원하지 않는 early_stopping, pruning 또는 monitor 설정입니다.") from exc
        if raw["monitor"].selection_metric != metric:
            raise ValueError("monitor와 Study의 선택 지표가 다릅니다.")
    return TuningOptions(**raw)


def saved_tuning_options(record: Mapping) -> TuningOptions:
    """Validate without injecting fields into legacy reports, origins or checksums."""
    if "tuning_options" not in record:
        validate_monitor_metadata(record, None)
        return TuningOptions(version=1)
    if "algorithm" not in record or "sampler" not in record:
        raise ValueError("저장된 tuning_options에 알고리즘과 Sampler가 필요합니다.")
    raw = record["tuning_options"]
    options = resolve_tuning_options(
        record["algorithm"],
        raw,
        sampler=record["sampler"],
        selection_metric=record.get("selection_metric", "mae"),
    )
    if raw != options.to_dict():
        raise ValueError("저장된 tuning_options에 전체 설정이 필요합니다.")
    validate_monitor_metadata(record, options.monitor)
    return options


def add_early_stopping_arguments(parser) -> None:
    parser.add_argument(
        "--early-stopping", action="store_true", help="LightGBM 조기 종료 사용"
    )
    parser.add_argument("--early-stopping-min-rounds", type=int)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--early-stopping-min-delta", type=float)


def add_pruning_arguments(parser) -> None:
    parser.add_argument(
        "--pruning", action="store_true",
        help="LightGBM 후보 조기 탈락 사용 (30분은 보고 전용)",
    )
    parser.add_argument(
        "--pruning-min-references", type=int, help="동일 단계 최소 완료 후보 수 (기본 3, 최소 3)"
    )


def cli_options(preset: str | None, startup: int | None, args=None) -> dict | None:
    """Keep omitted CLI values distinct from an explicit startup count of zero."""
    raw = {}
    if preset is not None:
        raw["preset"] = preset
    if startup is not None:
        raw["tpe_startup_trials"] = startup
    if args is not None:
        details = {
            key: value
            for key in ("min_rounds", "patience", "min_delta")
            if (value := getattr(args, f"early_stopping_{key}")) is not None
        }
        if args.early_stopping:
            raw["early_stopping"] = details
        elif details:
            raise ValueError("세부 설정과 함께 --early-stopping을 지정하세요.")
        minimum = getattr(args, "pruning_min_references", None)
        if getattr(args, "pruning", False):
            raw["pruning"] = {} if minimum is None else {"min_references": minimum}
        elif minimum is not None:
            raise ValueError("--pruning-min-references에는 --pruning이 필요합니다.")
    return raw or None


def make_sampler(sampler: str, seed: int, options: TuningOptions, *, offset: int = 0):
    seed = (seed + offset) % 2**32
    if sampler == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    kwargs = {}
    if options.tpe_startup_trials is not None:
        kwargs["n_startup_trials"] = options.tpe_startup_trials
    return optuna.samplers.TPESampler(seed=seed, **kwargs)


def search_budget(space: TuningSpace, n_trials: int, model_count: int) -> str:
    rounds = space.ranges.get("rounds")
    upper = (
        rounds.high
        if rounds
        else space.fixed_settings.get(
            "rounds", training_schema(space.algorithm).numeric["rounds"].default
        )
    )
    fits = n_trials * model_count
    limit = "트리" if space.algorithm == "random_forest" else "부스팅 반복"
    ceiling = f"모델당 최대 {upper:,}회 · " if space.algorithm == "lightgbm" else ""
    return (
        f"{n_trials} Trial × 모델 {model_count}개 · 최대 {fits}회 학습 · "
        f"{ceiling}{limit} 최대 {fits * upper:,}회 · 최종 번들 재학습 {model_count}회 별도"
    )
