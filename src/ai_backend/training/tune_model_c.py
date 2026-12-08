"""Search one shared set of Model C settings on a fixed chronological split."""

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import duckdb
import optuna
from catboost import CatBoostError
from lightgbm.basic import LightGBMError
from optuna.trial import TrialState
from xgboost.core import XGBoostError

from ai_backend.features.data_versions import code_version
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.regions import SEOUL
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.model_c_data import TARGETS, validation_months
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    normalize_selection_metric,
    rank_reports,
)
from ai_backend.training.model_c_preparation import (
    PreparedModelCData,
    prepare_model_c_data,
)
from ai_backend.training.run_history import dataset_reference
from ai_backend.training.train_model_c import (
    MODEL_LABELS,
    Selection,
    fit_model_c,
    score_model_c,
)
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
    training_schema,
)
from ai_backend.training.tuning_space import TuningSpace, build_tuning_space


class _TrialFailure(Exception):
    """A candidate failed. Other settings can still be evaluated on the same split."""


def _evaluate_trial(
    trial: optuna.Trial,
    data: PreparedModelCData,
    space: TuningSpace,
    metric: str,
) -> float:
    # Prepare and fingerprint the data outside the objective. Only fit and score per trial.
    try:
        settings = space.sample(trial)
        trial.set_user_attr("training_settings", settings)
        models = fit_model_c(
            data, algorithm=space.algorithm, settings=settings, report=lambda _: None
        )
        scores = score_model_c(
            data,
            models,
            algorithm=space.algorithm,
            threads=settings[training_schema(space.algorithm).thread_key],
            selection_metric=metric,
            include_inventory=False,
        )
        # Reject numerical overflow in a single candidate before it can spoil the final JSON.
        json.dumps(scores, allow_nan=False)
        trial.set_user_attr("validation", scores)
        if scores["selection_score"] is None:
            raise ValueError("네 타깃 모두에 유효한 검증 점수가 필요합니다.")
        return scores["selection_score"]
    except (ValueError, CatBoostError, LightGBMError, XGBoostError) as exc:
        trial.set_user_attr("error", str(exc))
        raise _TrialFailure(str(exc)) from exc


def tune_model_c(
    dataset_dir: Path,
    selection: Selection,
    space: TuningSpace,
    *,
    n_trials: int = 20,
    selection_metric: str = "mae",
    sampler: str = "tpe",
    seed: int = 42,
    timeout_seconds: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> optuna.Study:
    """Fit four regressors per trial. A separate final fit can use the recommended settings."""
    metric = normalize_selection_metric(selection_metric)
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("Trial 횟수는 1 이상의 정수여야 합니다.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Sampler 시드는 0 이상 2³² 미만의 정수여야 합니다.")
    if timeout_seconds is not None and (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("탐색 제한 시간은 양의 유한한 초 단위 값이어야 합니다.")
    samplers = {
        "tpe": optuna.samplers.TPESampler,
        "random": optuna.samplers.RandomSampler,
    }
    if sampler not in samplers:
        raise ValueError("Sampler는 tpe 또는 random을 선택하세요.")
    notify = progress if progress is not None else lambda _: None
    sources = output_profiles(dataset_dir).get(selection.profile, {})
    training = tuple(sorted(set(selection.training)))
    validation = validation_months(
        training, selection.validation_start, selection.validation_end, set(sources)
    )
    bundle_size = len(TARGETS)
    notify(
        f"탐색 계획 · {n_trials} Trial × 모델 {bundle_size}개 = 최대 {n_trials * bundle_size}회 학습 · 최종 설정 재학습 시 별도 {bundle_size}회"
    )
    schema = training_schema(space.algorithm)
    with prepare_model_c_data(
        dataset_dir,
        selection.profile,
        sources,
        training,
        validation,
        threads=space.fixed_settings[schema.thread_key],
        progress=lambda month: notify(f"{month} 입력 준비"),
    ) as data:
        for label, counts in (
            ("학습", data.training_rows),
            ("검증", data.validation_rows),
        ):
            if missing := [MODEL_LABELS[key] for key in TARGETS if not counts[key]]:
                raise ValueError(
                    f"{label} 표본이 없어 공통 설정을 비교할 수 없습니다. {', '.join(missing)}"
                )

        study = optuna.create_study(
            study_name=f"study-{uuid4().hex}",
            direction="minimize",
            sampler=samplers[sampler](seed=seed),
            pruner=optuna.pruners.NopPruner(),
        )
        metadata = {
            "region": SEOUL,
            "profile": selection.profile,
            "algorithm": space.algorithm,
            "training_months": list(training),
            "validation_months": list(validation),
            "datasets": [dataset_reference(item) for item in data.inputs],
            "target_basis": data.target_basis,
            "scoring_version": FLOW_SCORING_VERSION,
            "selection_metric": metric,
            "search_space": space.to_dict(),
            "n_trials": n_trials,
            "sampler": sampler,
            "seed": seed,
            "timeout_seconds": timeout_seconds,
            "planned_trial_fits": n_trials * bundle_size,
            "final_refit_fits": bundle_size,
            "training_rows": data.training_rows,
            "validation_rows": data.validation_rows,
            "algorithm_version": version(space.algorithm),
            "optuna_version": optuna.__version__,
            "code_version": code_version(),
        }
        for key, value in metadata.items():
            study.set_user_attr(key, value)

        def objective(trial: optuna.Trial) -> float:
            notify(
                f"Trial {trial.number} 시작 · {space.algorithm} 모델 {bundle_size}개"
            )
            return _evaluate_trial(trial, data, space, metric)

        def finished(current: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            if trial.state == TrialState.COMPLETE:
                notify(
                    f"Trial {trial.number} 완료 · {metric.upper()} {trial.value:.6g} · 현재 최저 {current.best_value:.6g}"
                )
            else:
                notify(
                    f"Trial {trial.number} {trial.state.name} · {trial.user_attrs.get('error', '')}"
                )

        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout_seconds,
            n_jobs=1,
            callbacks=[finished],
            catch=(_TrialFailure,),
        )
        return study


def study_summary(study: optuna.Study) -> dict:
    """Export JSON-compatible settings and validation results without serializing trial models."""
    trials = study.get_trials(deepcopy=False)
    records = {
        trial.number: trial.user_attrs["validation"]
        for trial in trials
        if trial.state == TrialState.COMPLETE
    }
    attrs = study.user_attrs
    ranked = rank_reports(records, attrs["selection_metric"])
    return {
        "study_id": study.study_name,
        **attrs,
        "trial_counts": dict(Counter(trial.state.name for trial in trials)),
        "ranking": [{"trial": number, "score": score} for number, score in ranked],
        "trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "score": t.value,
                "duration_seconds": t.duration.total_seconds()
                if t.duration is not None
                else None,
                "params": t.params,
                **t.user_attrs,
            }
            for t in trials
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--train-months", nargs="+", required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--algorithm", choices=TRAINING_ALGORITHMS, default="lightgbm")
    parser.add_argument(
        "--space", type=Path, help="손실함수 후보, 탐색 범위 및 고정값을 담은 JSON"
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--selection-metric", choices=SELECTION_METRICS, default="mae")
    parser.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=float)
    args = parser.parse_args()
    try:
        options = load_training_settings(args.space) if args.space else {}
        if options.pop("algorithm", args.algorithm) != args.algorithm:
            raise ValueError("탐색 공간의 알고리즘이 --algorithm과 다릅니다.")
        if unknown := options.keys() - {
            "objectives",
            "ranges",
            "fixed_settings",
            "choices",
        }:
            raise ValueError(
                f"알 수 없는 탐색 설정입니다. {', '.join(sorted(unknown))}"
            )
        study = tune_model_c(
            args.dataset_dir,
            Selection(
                args.profile,
                tuple(args.train_months),
                args.validation_start,
                args.validation_end,
            ),
            build_tuning_space(args.algorithm, **options),
            n_trials=args.trials,
            selection_metric=args.selection_metric,
            sampler=args.sampler,
            seed=args.seed,
            timeout_seconds=args.timeout_seconds,
            progress=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
        result = study_summary(study)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if not result["ranking"]:
            parser.exit(
                1, "순위를 산출한 Trial이 없습니다. 결과의 실패 사유를 확인하세요.\n"
            )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"튜닝 오류 · {exc}\n")


if __name__ == "__main__":
    main()
