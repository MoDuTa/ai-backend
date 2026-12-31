"""Search one shared set of Model C settings on a fixed chronological split."""

import argparse
import json
import math
import sqlite3
import sys
import traceback
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import replace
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
from ai_backend.training.feature_selection import GRID_COLUMNS, training_groups
from ai_backend.training.lightgbm_early_stopping import EarlyStoppingSpec, RoundSummary
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    normalize_selection_metric,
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
from ai_backend.training.seoul_weight import saved_weight, weight_metadata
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
from ai_backend.training.tuning_control import TuningControl, TuningStopRequested
from ai_backend.training.tuning_monitor import TuningMonitor, build_monitor
from ai_backend.training.tuning_observer import TuningObserver
from ai_backend.training.tuning_options import (
    PRESETS,
    add_early_stopping_arguments,
    add_pruning_arguments,
    cli_options,
    resolve_tuning_options,
    saved_tuning_options,
    search_budget,
)
from ai_backend.training.tuning_progress import Execution, TuningProgress, TuningRuntime
from ai_backend.training.tuning_pruning import (
    PruningSpec,
    TrialPruning,
    pruning_comparison_text,
)
from ai_backend.training.tuning_space import TuningSpace
from ai_backend.training.tuning_storage import (
    consumed_trials,
    open_tuning_study,
    ranked_trials,
    study_code_version,
    trial_states,
)


class _TrialFailure(Exception):
    """A candidate failed. Other settings can still be evaluated on the same split."""


def _evaluate_trial(
    trial: optuna.Trial,
    data: PreparedModelCData,
    space: TuningSpace,
    metric: str,
    observer: TuningObserver,
    *,
    monitor: TuningMonitor | None = None,
    early_stopping: EarlyStoppingSpec | None = None,
    pruning: PruningSpec | None = None,
) -> float:
    # Prepare and fingerprint the data outside the objective. Only fit and score per trial.
    try:
        if data.check_stop:
            data.check_stop(force=True)
        settings = space.sample(trial)
        observer.candidate(settings["rounds"])
        trial.set_user_attr("training_settings", settings)
        records: list[RoundSummary] = []
        callbacks = {}
        if early_stopping is not None:
            callbacks.update(
                monitor=monitor, early_stopping=early_stopping, on_rounds=records.append
            )
        pruning_run = None
        if pruning is not None:
            if monitor is None:
                raise ValueError("Pruning에는 검증 표본이 필요합니다.")
            pruning_run = TrialPruning(
                trial, monitor, check_stop=data.check_stop,
                on_monitor_seconds=data.on_monitor_seconds,
                on_decision_seconds=observer.pruning_decision,
            )
            callbacks["on_model"] = pruning_run.on_model
        models = fit_model_c(
            data, algorithm=space.algorithm, settings=settings, report=observer.iteration,
            **callbacks,
        )
        if (early_stopping is not None or pruning_run is not None) and data.check_stop:
            data.check_stop(force=True)
        if pruning_run is not None:
            pruning_run.finish()
        if early_stopping is not None:
            if len(records) != 1 or not isinstance(records[0], RoundSummary):
                raise ValueError("전체 타깃의 반복 기록이 한 번 필요합니다.")
            summary = records[0]
            summary.validate(data.horizon.targets, settings["rounds"])
            trial.set_user_attr("executed_rounds_by_target", summary.executed_rounds_by_target)
            if data.check_stop:
                data.check_stop(force=True)
            trial.set_user_attr("best_rounds_by_target", summary.best_rounds_by_target)
        if data.check_stop:
            data.check_stop(force=True)
        observer.stage("validate")
        scores = score_model_c(
            data,
            models,
            algorithm=space.algorithm,
            threads=settings[training_schema(space.algorithm).thread_key],
            selection_metric=metric,
            include_inventory=False,
            progress=observer.validation,
        )
        # Reject numerical overflow in a single candidate before it can spoil the final JSON.
        json.dumps(scores, allow_nan=False)
        observer.stage("record")
        if scores["selection_score"] is None:
            trial.set_user_attr("validation", scores)
            raise ValueError("모든 타깃에 유효한 검증 점수가 필요합니다.")
        # The last serialized check grants publication. Later requests keep this result.
        if data.check_stop:
            data.check_stop(final=True)
        trial.set_user_attr("validation", scores)
        return scores["selection_score"]
    except (ValueError, CatBoostError, LightGBMError, XGBoostError) as exc:
        if observer.phase != "record":
            observer.stage("record")
        trial.set_user_attr("error", str(exc))
        raise _TrialFailure(str(exc)) from exc


@contextmanager
def _finalize_control(action: Callable[[], None]):
    """Run the control transition without hiding an earlier input or tracking error."""
    try:
        yield
    except BaseException as primary:
        try:
            action()
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as cleanup:
            primary.add_note(f"튜닝 제어 상태 갱신 실패 · {cleanup}")
        raise
    else:
        action()


@contextmanager
def _preparation_stop(control, on_stop_acknowledged, observer):
    """A cancelled preparation has no new Study. Cleanup must have succeeded."""
    try:
        yield
    except TuningStopRequested:
        if not (control and not control.key.study_uuid and control.state.closed
                and control.state.stop_acknowledged):
            raise
        observer.status = "STOPPED"
        if on_stop_acknowledged:
            on_stop_acknowledged()


def _tracking_inputs(saved, study_uuid, selection, groups, expected_datasets):
    """Reopen the same stopped execution without re-staging large input files."""
    from ai_backend.features.target_bundle import policy_for

    months = saved["validation_months"]
    if (
        not study_uuid or study_uuid != saved["study_uuid"]
        or sorted(set(selection.training)) != saved["training_months"]
        or not months or selection.validation_start != months[0]
        or selection.validation_end != months[-1]
        or policy_for(saved) != selection.policy
        or saved_weight(saved) != selection.seoul_weight
        or saved.get("training_features") != (list(groups) if groups is not None else None)
        or (expected_datasets is not None and any(
            expected_datasets.get(row["name"].rsplit("/", 1)[-1]) != row["sha256"]
            for row in saved["datasets"]
        ))
    ):
        raise ValueError("중지한 Study와 추적 복구 요청의 입력이 다릅니다.")
    return {
        key: saved[key] for key in (
            "study_uuid", "training_months", "validation_months", "datasets",
            "target_basis", "training_rows", "validation_rows", "local_only",
            "training_features", "feature_columns", "target_boundaries", "monitor_metadata",
        ) if key in saved
    }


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
    on_progress: Callable[[TuningProgress], None] | None = None,
    execution_id: str | None = None,
    attempt: int = 1,
    storage_dir: Path | None = None,
    study_name: str | None = None,
    resume: bool = False,
    expected_datasets: dict[str, str] | None = None,
    training_features: tuple[str, ...] | None = None,
    workflow_experiment: dict | None = None,
    stop_requested: Callable[[], bool] | None = None,
    control: TuningControl | None = None,
    on_stop_acknowledged: Callable[[], None] | None = None,
    on_study_ready: Callable[[optuna.Study], None] | None = None,
    on_trial_end: Callable[[optuna.Study, optuna.trial.FrozenTrial], None]
    | None = None,
    on_study_exit: Callable[[optuna.Study, str], None] | None = None,
) -> optuna.Study | None:
    """Fit the selected regressors per trial. A separate final fit can use the recommended settings."""
    if control is not None:
        if study_name is None:
            study_name = control.key.study_id
        if (region, study_name) != (control.key.region, control.key.study_id):
            raise ValueError("중지 제어 실행 키와 튜닝 요청이 다릅니다.")
    with ExitStack() as stack:
        # An injected controller owns its preflight lifecycle, even on invalid inputs.
        if control is not None:
            stack.enter_context(_finalize_control(control.close))
        if local_data.local_profile(selection.profile):
            local_data.check_training_paths(dataset_dir / selection.profile, storage_dir)
        if resume and (study_name is None or storage_dir is None):
            raise ValueError("재개 시 로컬 저장 경로와 Study ID가 필요합니다.")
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
            options = saved_tuning_options(saved)
        else:
            options = resolve_tuning_options(
                space.algorithm, tuning_options, sampler=sampler, selection_metric=selection_metric
            )
        options.validate_space(space)
        if n_trials is None:
            n_trials = saved.get("n_trials", options.default_trials)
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
        if sampler not in {"random", "tpe"}:
            raise ValueError("Sampler는 tpe 또는 random을 선택하세요.")
        notify = progress if progress is not None else lambda _: None
        if study_name is None:
            study_name = f"study-{uuid4().hex}"
        runtime = TuningRuntime(storage_dir, study_name, region=region)
        key = Execution(region, study_name, execution_id or uuid4().hex, attempt)
        horizon = PredictionHorizon(selection.max_minutes)
        bundle_size = horizon.model_count
        notify("탐색 계획 · " + search_budget(space, n_trials, bundle_size))
        if options.pruning:
            notify(f"Pruning · 최소 비교 {options.pruning.min_references}개 · 30분은 보고 전용")
        if notice := options.startup_notice(sampler, n_trials):
            notify(notice)
        schema = training_schema(space.algorithm)
        groups = training_groups(training_features, region)
        interval = space.ranges.get("rounds")
        fixed_rounds = space.fixed_settings.get("rounds", schema.numeric["rounds"].default)
        bounds = (interval.low, interval.high) if interval else (fixed_rounds, fixed_rounds)
        observer = TuningObserver(
            runtime, key, n_trials, horizon.targets, bounds, on_progress
        )
        stack.enter_context(observer.observe(resume_dir=storage_dir if resume else None))
        if control is None and storage_dir is not None and stop_requested is None:
            control = TuningControl(runtime, key)
        if control is not None:
            stack.enter_context(_preparation_stop(control, on_stop_acknowledged, observer))
            stack.enter_context(_finalize_control(control.close))
            # 입력 준비 오류로 닫힌 실행은 Study 연결 전에 중지가 확정될 수 있다.
            if control.state.stop_acknowledged and control.state.study_uuid is None:
                raise TuningStopRequested
        # A retry after a tracking error must reopen the Study to repair its runs.
        retry_sync = resume and control and control.state.stop_acknowledged
        check_stop = control.check_stop if control and not retry_sync else None
        if check_stop:
            check_stop(force=True)
        trial_options = {}
        if retry_sync:
            # The acknowledged execution may only mirror its already committed Trials.
            # No data access or model fit is needed to repair MLflow.
            inputs = _tracking_inputs(
                saved, control.state.study_uuid, selection, groups, expected_datasets
            )
        else:
            dataset_dir, sources, training, validation = TuningContext(region).inputs(
                dataset_dir, selection
            )
            data = stack.enter_context(
                prepare_model_c_data(
                    dataset_dir,
                    selection.profile,
                    sources,
                    training,
                    validation,
                    region=region,
                    threads=space.fixed_settings[schema.thread_key],
                    progress=lambda month: notify(f"{month} 입력 준비"),
                    check_stop=check_stop,
                    expected_datasets=expected_datasets,
                    policy=selection.policy,
                    seoul_weight=selection.seoul_weight,
                    training_features=groups,
                    keep_legacy_grid=bool(GRID_COLUMNS.intersection(saved.get("feature_columns", ()))),
                    horizon=horizon,
                )
            )
            if check_stop:
                check_stop(force=True)
            data = replace(data, on_stage=observer.stage)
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
            inputs = {
                "training_months": list(training),
                "validation_months": list(validation),
                "datasets": [dataset_reference(item) for item in data.inputs],
                "target_basis": data.target_basis,
                "training_rows": data.training_rows,
                "validation_rows": data.validation_rows,
            }
            if data.local_only:
                inputs["local_only"] = True
            if groups is not None:
                inputs.update(training_features=list(groups), feature_columns=list(data.columns))
            if horizon.max_minutes == 120:
                inputs["target_boundaries"] = data.target_boundaries
            if options.monitor is not None:
                observer.stage("monitor")
                monitor = build_monitor(data, options.monitor)
                inputs["monitor_metadata"] = monitor.metadata()
                observer.stage("prepare")
                data = replace(data, on_monitor_seconds=observer.monitor_score)
                trial_options.update(monitor=monitor, early_stopping=options.early_stopping)
                if options.pruning is not None:
                    trial_options["pruning"] = options.pruning

        metadata = {
            **inputs,
            **experiment_metadata(workflow_experiment),
            "region": region,
            "profile": selection.profile,
            "algorithm": space.algorithm,
            **(policy_metadata(inputs["target_basis"]) if region == DAEJEON else {}),
            **weight_metadata(selection.seoul_weight),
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
            observer.begin(trial.number)
            try:
                if check_stop:
                    check_stop(force=True)
                notify(
                    f"Trial {trial.number} 시작 · {space.algorithm} 모델 {bundle_size}개"
                )
                return _evaluate_trial(trial, data, space, metric, observer, **trial_options)
            except TuningStopRequested as stop:
                # Optuna may retain the traceback for logging. Release the unwound
                # learner frames (and their Windows memory maps) before handing it off.
                traceback.clear_frames(stop.__traceback__)
                trial.set_user_attr("interrupted", True)
                raise
            except (_TrialFailure, optuna.TrialPruned):
                raise  # An evaluated but invalid candidate consumes one Trial.
            except BaseException as exc:
                trial.set_user_attr("interrupted", True)
                trial.set_user_attr("error", str(exc) or type(exc).__name__)
                raise

        def may_start(last_trial: int | None) -> bool:
            if control is not None and not control.boundary(last_trial):
                return False
            return not (stop_requested and stop_requested())

        def finished(current: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            def confirmed():
                if not may_start(trial.number):
                    current.stop()

            # Optuna has already committed this FrozenTrial, even if reporting fails.
            observer.recorded()
            snapshot = None

            def record_timing():
                state = "INTERRUPTED" if trial.user_attrs.get("interrupted") else trial.state.name
                observer.confirmed(snapshot, state)

            with _finalize_control(confirmed), _finalize_control(record_timing):
                snapshot = study_summary(current)
                if trial.user_attrs.get("interrupted"):
                    notify(f"Trial {trial.number} 중단 · 탐색 예산 미소비")
                elif trial.state == TrialState.PRUNED and trial.user_attrs.get("pruning_steps"):
                    row = trial.user_attrs["pruning_steps"][-1]
                    notify(
                        f"Trial {trial.number} PRUNED · {row['step']}단계 "
                        f"{pruning_comparison_text(row)} · "
                        f"모델 {row['skipped_targets']}개 생략"
                    )
                elif trial.state == TrialState.COMPLETE:
                    notify(
                        f"Trial {trial.number} 완료 · {metric.upper()} {trial.value:.6g} · 현재 최저 {current.best_value:.6g}"
                    )
                else:
                    notify(
                        f"Trial {trial.number} {trial.state.name} · {trial.user_attrs.get('error', '')}"
                    )
                if on_trial_end is not None:
                    on_trial_end(current, trial)

        if check_stop:
            check_stop(force=True)
        with open_tuning_study(
            storage_dir, study_name, resume, metadata,
            tuning_options=options.to_dict() if options.version == 2 else None,
        ) as study:
            study.set_user_attr("status", "RUNNING")
            try:
                initial = study_summary(study)
                observer.ready(initial["study_uuid"], initial)
                def bind():
                    # The runtime may have crossed ready before tracking failed.
                    if control is not None:
                        control.bind(study.study_name, study.user_attrs["study_uuid"])

                with _finalize_control(bind):
                    if on_study_ready is not None:
                        on_study_ready(study)
                notify(f"Study {study.study_name} · 전체 목표 {n_trials} Trial")
                states = trial_states(study.get_trials(deepcopy=False), study.user_attrs)
                remaining = max(0, n_trials - consumed_trials(states))
                last = max(
                    (n for n, s in states.items() if s not in {"WAITING", "RUNNING"}),
                    default=None,
                )
                if may_start(last) and remaining and not retry_sync:
                    study.optimize(
                        objective,
                        n_trials=remaining,
                        timeout=timeout_seconds,
                        n_jobs=1,
                        callbacks=[finished],
                        # Optuna persists FAIL and still invokes finished for caught
                        # exceptions. The interrupted flag excludes it from the budget.
                        catch=(_TrialFailure, TuningStopRequested),
                    )
                report = study_summary(study)
                if report["remaining_trials"]:
                    status = "PARTIAL"
                elif report["ranking"]:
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
                observer.recorded()
                observer.status = status
                study.set_user_attr("status", status)
                if observer.trial is not None:
                    observer.confirmed(study_summary(study), "INTERRUPTED")
                if on_study_exit is not None:
                    on_study_exit(study, status)
            # Include requests made during the final tracking sync. Seal intake
            # before the runtime's terminal progress snapshot releases ownership.
            if control is not None:
                control.close()
                if control.state.stop_acknowledged and on_stop_acknowledged:
                    on_stop_acknowledged()
            return study


def study_summary(study: optuna.Study) -> dict:
    """Export JSON-compatible settings and validation results without serializing trial models."""
    trials = study.get_trials(deepcopy=False)
    attrs = study.user_attrs
    if "selection_metric" not in attrs:
        raise ValueError("Study의 실행 설정이 아직 저장되지 않았습니다.")
    saved_tuning_options(attrs)
    states = trial_states(trials, attrs)
    used = consumed_trials(states)
    ranked = ranked_trials(trials, states, attrs)
    return {
        "study_id": study.study_name,
        **attrs,
        "trial_counts": dict(Counter(states.values())),
        "remaining_trials": max(0, attrs["n_trials"] - used),
        "ranking": [{"trial": number, "score": score} for number, score in ranked],
        "trials": [
            {
                **t.user_attrs,
                "number": t.number,
                "state": states[t.number],
                "score": None if states[t.number] == "PRUNED" and "pruning_steps" in t.user_attrs else t.value,
                "duration_seconds": t.duration.total_seconds()
                if t.duration is not None
                else None,
                "params": t.params,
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
    parser.add_argument("--seoul-weight", type=float, help="서울 T02 추정 구간 학습 가중치 (0.1~1.0)")
    parser.add_argument("--profile")
    parser.add_argument("--train-months", nargs="+")
    parser.add_argument("--validation-start")
    parser.add_argument("--validation-end")
    parser.add_argument("--algorithm", choices=TRAINING_ALGORITHMS)
    space_source = parser.add_mutually_exclusive_group()
    space_source.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--tpe-startup-trials", type=int)
    add_early_stopping_arguments(parser)
    add_pruning_arguments(parser)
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
    try:
        requested = cli_options(args.preset, args.tpe_startup_trials, args)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.resume or args.show_study) and requested:
        parser.error("프리셋과 초기 후보 수, 조기 종료, Pruning은 새 Study에서만 지정하세요.")
    context = TuningContext(args.region)

    def output(report: dict) -> None:
        if args.share_drive is not None and not report.get("stop_acknowledged"):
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
                algorithm, requested, sampler=sampler, selection_metric=args.selection_metric or "mae"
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
            saved_weight(saved) if args.seoul_weight is None else args.seoul_weight,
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
    except (OSError, ValueError, RuntimeError, sqlite3.Error, duckdb.Error) as exc:
        parser.exit(1, f"튜닝 오류 · {exc}\n")


if __name__ == "__main__":
    main()
