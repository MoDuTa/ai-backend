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

from ai_backend.core import settings as storage_settings
from ai_backend.features import local_data
from ai_backend.features.data_versions import code_version
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.local_job import local_job
from ai_backend.training.daejeon_policy import metadata as policy_metadata
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.experiment_metadata import experiment_metadata
from ai_backend.training.feature_selection import training_groups
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    normalize_selection_metric,
    rank_reports,
)
from ai_backend.training.model_c_preparation import (
    PreparedModelCData,
    prepare_model_c_data,
)
from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)
from ai_backend.training.run_history import dataset_reference, local_tracking_dir
from ai_backend.training.train_model_c import (
    Selection,
    fit_model_c,
    score_model_c,
)
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
    training_schema,
)
from ai_backend.training.tuning_context import TuningContext
from ai_backend.training.tuning_options import (
    PRESETS,
    cli_options,
    resolve_tuning_options,
    saved_tuning_options,
    search_budget,
)
from ai_backend.training.tuning_space import TuningSpace
from ai_backend.training.tuning_storage import (
    count_budgeted_trials,
    open_tuning_study,
    study_code_version,
)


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
            raise ValueError("모든 타깃에 유효한 검증 점수가 필요합니다.")
        return scores["selection_score"]
    except (ValueError, CatBoostError, LightGBMError, XGBoostError) as exc:
        trial.set_user_attr("error", str(exc))
        raise _TrialFailure(str(exc)) from exc


@local_job()
def tune_model_c(
    dataset_dir: Path,
    selection: Selection,
    space: TuningSpace,
    *,
    region: str = SEOUL,
    n_trials: int | None = None,
    selection_metric: str | None = None,
    sampler: str | None = None,
    seed: int | None = None,
    tuning_options: dict | None = None,
    timeout_seconds: float | None = None,
    progress: Callable[[str], None] | None = None,
    storage_dir: Path | None = None,
    study_name: str | None = None,
    resume: bool = False,
    expected_datasets: dict[str, str] | None = None,
    training_features: tuple[str, ...] | None = None,
    workflow_experiment: dict | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_study_ready: Callable[[optuna.Study], None] | None = None,
    on_trial_end: Callable[[optuna.Study, optuna.trial.FrozenTrial], None]
    | None = None,
    on_study_exit: Callable[[optuna.Study, str], None] | None = None,
) -> optuna.Study:
    """Fit the selected regressors per trial. A separate final fit can use the recommended settings."""
    if local_data.local_profile(selection.profile):
        local_data.check_training_paths(dataset_dir / selection.profile, storage_dir)
    saved = {}
    if resume and storage_dir is not None and study_name is not None:
        saved = TuningContext(region).local(storage_dir, study_name).user_attrs
    if sampler is None:
        sampler = saved.get("sampler", "tpe")
    if seed is None:
        seed = saved.get("seed", 42)
    if selection_metric is None:
        selection_metric = saved.get("selection_metric", "mae")
    if timeout_seconds is None:
        timeout_seconds = saved.get("timeout_seconds")
    if resume and tuning_options is None:
        controls = saved_tuning_options(saved)
    else:
        controls = resolve_tuning_options(space.algorithm, tuning_options, sampler=sampler)
    controls.validate_space(space)
    if n_trials is None:
        n_trials = saved.get("n_trials", controls.default_trials)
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
    notify = progress if progress is not None else lambda _: None
    dataset_dir, sources, training, validation = TuningContext(region).inputs(
        dataset_dir, selection
    )
    horizon = PredictionHorizon(selection.max_minutes)
    bundle_size = horizon.model_count
    notify("탐색 계획 · " + search_budget(space, n_trials, bundle_size))
    if notice := controls.startup_notice(sampler, n_trials):
        notify(notice)
    schema = training_schema(space.algorithm)
    groups = training_groups(training_features, region)
    with prepare_model_c_data(
        dataset_dir,
        selection.profile,
        sources,
        training,
        validation,
        region=region,
        threads=space.fixed_settings[schema.thread_key],
        progress=lambda month: notify(f"{month} 입력 준비"),
        expected_datasets=expected_datasets, policy=selection.policy,
        training_features=groups,
        horizon=horizon,
    ) as data:
        for label, counts in (
            ("학습", data.training_rows),
            ("검증", data.validation_rows),
        ):
            if missing := [
                horizon.model_labels[key] for key in horizon.targets if not counts[key]
            ]:
                raise ValueError(
                    f"{label} 표본이 없어 공통 설정을 비교할 수 없습니다. {', '.join(missing)}"
                )

        metadata = {
            **experiment_metadata(workflow_experiment),
            **(
                {
                    "training_features": list(groups),
                    "feature_columns": list(data.columns),
                }
                if groups is not None
                else {}
            ),
            **({"local_only": True} if data.local_only else {}),
            "region": region,
            "profile": selection.profile,
            "algorithm": space.algorithm,
            "training_months": list(training),
            "validation_months": list(validation),
            "datasets": [dataset_reference(item) for item in data.inputs],
            "target_basis": data.target_basis,
            **(policy_metadata(data.target_basis) if region == DAEJEON else {}),
            "scoring_version": FLOW_SCORING_VERSION,
            "selection_metric": metric,
            "search_space": space.to_dict(),
            "n_trials": n_trials,
            "sampler": sampler,
            "seed": seed,
            "timeout_seconds": timeout_seconds,
            "max_minutes": horizon.max_minutes,
            "planned_trial_fits": n_trials * bundle_size,
            "final_refit_fits": bundle_size,
            "training_rows": data.training_rows,
            "validation_rows": data.validation_rows,
            **(
                {"target_boundaries": data.target_boundaries}
                if horizon.max_minutes == 120
                else {}
            ),
            "algorithm_version": version(
                "scikit-learn"
                if space.algorithm == "random_forest"
                else space.algorithm
            ),
            "optuna_version": optuna.__version__,
            "code_version": study_code_version(code_version()),
        }

        if region == SEOUL and "selected_policy" in metadata["datasets"][0]:
            ref = metadata["datasets"][0]
            metadata.update(selected_policy=ref["selected_policy"], target_policy_version=ref["target_policy_version"])

        def objective(trial: optuna.Trial) -> float:
            try:
                notify(
                    f"Trial {trial.number} 시작 · {space.algorithm} 모델 {bundle_size}개"
                )
                return _evaluate_trial(trial, data, space, metric)
            except _TrialFailure:
                raise  # An evaluated but invalid candidate consumes one Trial.
            except BaseException as exc:
                trial.set_user_attr("interrupted", True)
                trial.set_user_attr("error", str(exc) or type(exc).__name__)
                raise

        def finished(current: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            if trial.state == TrialState.COMPLETE:
                notify(
                    f"Trial {trial.number} 완료 · {metric.upper()} {trial.value:.6g} · 현재 최저 {current.best_value:.6g}"
                )
            else:
                notify(
                    f"Trial {trial.number} {trial.state.name} · {trial.user_attrs.get('error', '')}"
                )

            if on_trial_end is not None:
                on_trial_end(current, trial)

        with open_tuning_study(
            storage_dir, study_name, resume, metadata,
            tuning_options=controls.to_dict() if controls.version == 2 else None,
        ) as study:
            study.set_user_attr("status", "RUNNING")
            try:
                if on_study_ready is not None:
                    on_study_ready(study)
                notify(f"Study {study.study_name} · 전체 목표 {n_trials} Trial")
                remaining = n_trials - count_budgeted_trials(study)
                if remaining > 0 and not (stop_requested and stop_requested()):
                    study.optimize(
                        objective,
                        n_trials=remaining,
                        timeout=timeout_seconds,
                        n_jobs=1,
                        callbacks=[finished],
                        catch=(_TrialFailure,),
                    )
                if count_budgeted_trials(study) < n_trials:
                    status = "PARTIAL"
                elif study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
                    status = "COMPLETE"
                else:
                    status = "FAILED"
            except KeyboardInterrupt:
                status = "INTERRUPTED"
                raise
            except BaseException:
                status = "FAILED"
                raise
            finally:
                study.set_user_attr("status", status)
                if on_study_exit is not None:
                    on_study_exit(study, status)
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
    if "selection_metric" not in attrs:
        raise ValueError("Study의 실행 설정이 아직 저장되지 않았습니다.")
    saved_tuning_options(attrs)
    interrupted = set(attrs.get("interrupted_trial_numbers", []))
    interrupted.update(t.number for t in trials if t.user_attrs.get("interrupted"))
    states = {
        t.number: "INTERRUPTED" if t.number in interrupted else t.state.name
        for t in trials
    }
    used = sum(t.state.is_finished() and t.number not in interrupted for t in trials)
    ranked = rank_reports(records, attrs["selection_metric"])
    return {
        "study_id": study.study_name,
        **attrs,
        "trial_counts": dict(Counter(states.values())),
        "remaining_trials": max(0, attrs["n_trials"] - used),
        "ranking": [{"trial": number, "score": score} for number, score in ranked],
        "trials": [
            {
                "number": t.number,
                "state": states[t.number],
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
    from ai_backend.flows.tuning_pipeline import NoRankedTrials, run_tuning_flow
    from ai_backend.training.study_sharing import publish_study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), default=SEOUL)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--study-name", help="새로 만들 Study 이름")
    action.add_argument("--resume", metavar="STUDY", help="저장된 Study를 이어 실행")
    action.add_argument(
        "--show-study", metavar="STUDY", help="저장된 상태와 Trial 순위 조회"
    )
    parser.add_argument("--storage-dir", type=Path, default=storage_settings.OPTUNA)
    parser.add_argument(
        "--share-drive", type=Path, help="완료한 Study를 공유할 Drive 루트"
    )
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--tracking-dir", type=Path, default=local_tracking_dir())
    tracking.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--training-features",
        nargs="*",
        help="학습 피처 묶음 ID. 값 없이 지정하면 기본 열만 사용",
    )
    parser.add_argument("--dataset-dir", type=Path, default=storage_settings.TRAINING_SETS)
    from ai_backend.features.target_bundle import policy_for
    parser.add_argument("--target-policy", choices=("T01", "T02", "A", "B", "C"))
    parser.add_argument("--profile")
    parser.add_argument("--train-months", nargs="+")
    parser.add_argument("--validation-start")
    parser.add_argument("--validation-end")
    parser.add_argument("--algorithm", choices=TRAINING_ALGORITHMS)
    space_source = parser.add_mutually_exclusive_group()
    space_source.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--tpe-startup-trials", type=int)
    space_source.add_argument(
        "--space", type=Path, help="손실함수 후보, 탐색 범위 및 고정값을 담은 JSON"
    )
    parser.add_argument("--trials", type=int, help="이 Study의 총 Trial 목표")
    parser.add_argument("--max-minutes", choices=SUPPORTED_HORIZONS, type=int)
    parser.add_argument("--selection-metric", choices=SELECTION_METRICS)
    parser.add_argument("--sampler", choices=("tpe", "random"))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        help="이번 탐색의 시간 제한(초). 재개 시 생략하면 저장된 제한을 사용합니다.",
    )
    args = parser.parse_args()
    if (args.resume or args.show_study) and (
        args.preset is not None or args.tpe_startup_trials is not None
    ):
        parser.error("프리셋과 초기 후보 수는 새 Study에서만 지정하세요.")
    context = TuningContext(args.region)

    def output(report: dict) -> None:
        if args.share_drive is not None:
            report["share_digest"] = publish_study(args.share_drive, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    try:
        if args.show_study:
            report = study_summary(context.local(args.storage_dir, args.show_study))
            output(report)
            return
        if args.resume:
            saved = context.local(args.storage_dir, args.resume).user_attrs
            if not saved.get("validation_months"):
                raise ValueError("Study의 실행 설정이 아직 저장되지 않았습니다.")
        else:
            saved = {}
        algorithm = args.algorithm or saved.get("algorithm", "lightgbm")
        sampler = args.sampler or saved.get("sampler", "tpe")
        if args.resume:
            controls = saved_tuning_options(saved)
        else:
            controls = resolve_tuning_options(
                algorithm, cli_options(args.preset, args.tpe_startup_trials), sampler=sampler
            )
        options = (
            load_training_settings(args.space)
            if args.space
            else saved.get("search_space")
        )
        validation = saved.get("validation_months", [None])
        selection = Selection(
            args.profile or saved.get("profile"),
            tuple(args.train_months or saved.get("training_months", [])),
            args.validation_start or validation[0],
            args.validation_end or validation[-1],
            args.max_minutes or saved.get("max_minutes", 60),
            args.target_policy or policy_for(saved),
        )
        if not all(
            (
                selection.profile,
                selection.training,
                selection.validation_start,
                selection.validation_end,
            )
        ):
            parser.error("새 Study에는 피처 조합, 학습 월과 검증 기간이 필요합니다.")
        name = args.resume or args.study_name or f"study-{uuid4().hex}"
        space = controls.space(algorithm, options)
        trials = args.trials
        if trials is None:
            trials = saved.get("n_trials", controls.default_trials)
        count = PredictionHorizon(selection.max_minutes).model_count
        print(search_budget(space, trials, count), file=sys.stderr)
        if notice := controls.startup_notice(sampler, trials):
            print(notice, file=sys.stderr)
        print(f"Optuna Study · {name}", file=sys.stderr, flush=True)
        try:
            report = run_tuning_flow(
                args.dataset_dir,
                selection,
                space,
                tuning_options=controls.to_dict() if controls.version == 2 else None,
                region=context.region,
                training_features=args.training_features
                if args.training_features is not None
                else saved.get("training_features"),
                workflow_experiment=saved.get("workflow_experiment"),
                storage_dir=args.storage_dir,
                study_name=name,
                resume=bool(args.resume),
                n_trials=trials,
                selection_metric=args.selection_metric
                or saved.get("selection_metric", "mae"),
                sampler=sampler,
                seed=saved.get("seed", 42) if args.seed is None else args.seed,
                timeout_seconds=saved.get("timeout_seconds")
                if args.timeout_seconds is None
                else args.timeout_seconds,
                tracking_dir=None if args.no_mlflow else args.tracking_dir,
            )
        except NoRankedTrials as exc:
            print(
                json.dumps(exc.summary, ensure_ascii=False, indent=2, allow_nan=False)
            )
            parser.exit(1, f"튜닝 오류 · {exc}\n")
        output(report)
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        parser.exit(1, f"튜닝 오류 · {exc}\n")


if __name__ == "__main__":
    main()
