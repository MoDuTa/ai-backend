"""Run an Optuna study as a local Prefect flow using persistent Model C trials."""

from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from prefect import flow, get_run_logger, task
from prefect.runtime import flow_run, task_run
from prefect.settings import (
    PREFECT_API_URL,
    PREFECT_SERVER_EPHEMERAL_ENABLED,
    temporary_settings,
)

from ai_backend.features import local_data
from ai_backend.features.regions import SEOUL
from ai_backend.flows.training_pipeline import IO_TASK, use_configured_api
from ai_backend.local_job import local_job
from ai_backend.training.run_history import Operator
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tune_model_c import study_summary, tune_model_c
from ai_backend.training.tuning_context import TuningContext
from ai_backend.training.tuning_observer import measure_tracking
from ai_backend.training.tuning_options import resolve_tuning_options
from ai_backend.training.tuning_progress import TuningProgress
from ai_backend.training.tuning_space import TuningSpace, build_tuning_space
from ai_backend.training.tuning_tracking import TuningTracking

# Keep dashboard objects out of Prefect parameters and persisted Study metadata.
_progress_sink = ContextVar("tuning_progress_sink", default=None)


class NoRankedTrials(ValueError):
    """The flow failed to select a model, but its trial history is still available."""

    def __init__(self, summary: dict):
        self.summary = summary
        super().__init__(
            "순위를 산출한 Trial이 없습니다. Trial별 상태와 오류를 확인하세요."
        )


@task(name="모델 C 공통 설정 탐색", task_run_name="탐색 {study_name}", **IO_TASK)
def search_trials(
    study_name: str,
    storage_dir: Path,
    resume: bool,
    tracking_dir: Path | None,
    operator: Operator,
    request: dict,
    execution_id: str,
    workflow_job=None,
) -> dict:
    log = get_run_logger()
    run_id = str(flow_run.id)
    if not resume and task_run.run_count > 1:
        # Only a failed attempt of this very flow may reopen a newly created study.
        try:
            existing = TuningContext(request.get("region", SEOUL)).local(
                storage_dir, study_name
            )
        except FileNotFoundError:
            pass
        else:
            resume = existing.user_attrs.get("prefect_flow_run_id") == run_id
    tracker = TuningTracking(tracking_dir, operator, progress=log.warning)
    summary = {}

    def ready(study):
        study.set_user_attr("prefect_flow_run_id", run_id)
        with measure_tracking():
            tracker.start(study)

    def finished(study, status):
        lifecycle = {
            "COMPLETE": "FINISHED",
            "PARTIAL": "KILLED",
            "INTERRUPTED": "KILLED",
            "FAILED": "FAILED",
        }
        with measure_tracking():
            parent_id = tracker.sync(study, status=lifecycle[status])
        # Snapshot the report while this execution still holds the study's writer lock.
        summary.update(study_summary(study), mlflow_run_id=parent_id)

    if workflow_job:
        workflow_job.boundary()

    def trial_end(study, trial):
        with measure_tracking():
            tracker.record_trial(study, trial)

    def progress(message):
        log.info(message)
        if workflow_job:
            workflow_job.update_step("tune", message=message)

    options = dict(request)
    space = build_tuning_space(**options.pop("space"))
    tune_model_c(
        **options,
        space=space,
        storage_dir=storage_dir,
        study_name=study_name,
        resume=resume,
        progress=progress,
        on_progress=_progress_sink.get(),
        execution_id=execution_id,
        attempt=task_run.run_count,
        stop_requested=workflow_job.stopping if workflow_job else None,
        on_study_ready=ready,
        on_trial_end=trial_end,
        on_study_exit=finished,
        on_stop_acknowledged=lambda: summary.update(stop_acknowledged=True),
    )
    if summary.get("stop_acknowledged") and "status" not in summary:
        # Preparation stopped before a new Study could be registered.
        if resume:
            existing = TuningContext(request.get("region", SEOUL)).local(
                storage_dir, study_name
            )
            summary.update(study_summary(existing))
        else:
            summary.update(status="STOPPED", study_id=study_name)
        return summary
    if workflow_job and workflow_job.stopping():
        summary["stop_acknowledged"] = True
    if summary.get("stop_acknowledged") and summary["status"] != "FAILED":
        return summary
    if not summary["ranking"]:
        raise NoRankedTrials(summary)
    return summary


@flow(
    name="모두타 모델 C 튜닝",
    flow_run_name="Optuna {study_name}",
    persist_result=False,
    validate_parameters=False,
)
@local_job()
def tuning_workflow(study_name: str, **options) -> dict:
    return search_trials(study_name=study_name, **options)


@local_job()
def run_tuning_flow(
    dataset_dir: Path,
    selection: Selection,
    space: TuningSpace,
    *,
    storage_dir: Path,
    region: str = SEOUL,
    study_name: str | None = None,
    resume: bool = False,
    n_trials: int | None = None,
    selection_metric: str | None = None,
    sampler: str | None = None,
    seed: int | None = None,
    tuning_options: dict | None = None,
    timeout_seconds: float | None = None,
    tracking_dir: Path | None = None,
    operator: Operator | None = None,
    workflow_job=None,
    expected_datasets: dict[str, str] | None = None,
    training_features: tuple[str, ...] | None = None,
    workflow_experiment: dict | None = None,
    on_progress: Callable[[TuningProgress], None] | None = None,
) -> dict:
    """Run from the CLI or a parent flow, retaining the same study name on task retries."""
    if local_data.local_profile(selection.profile):
        local_data.check_training_paths(
            dataset_dir / selection.profile, storage_dir, tracking_dir
        )
    if resume and study_name is None:
        raise ValueError("재개할 Study 이름이 필요합니다.")
    if study_name is None:
        study_name = f"study-{uuid4().hex}"
    if not resume:
        sampler = sampler if sampler is not None else "tpe"
        controls = resolve_tuning_options(
            space.algorithm, tuning_options, sampler=sampler,
            selection_metric=selection_metric if selection_metric is not None else "mae",
        )
        tuning_options = controls.to_dict()
        if n_trials is None:
            n_trials = controls.default_trials
        if seed is None:
            seed = 42
        if selection_metric is None:
            selection_metric = "mae"
    request = {
        "tuning_options": tuning_options,
        "region": TuningContext(region).region,
        "dataset_dir": dataset_dir,
        "selection": selection,
        "space": space.to_dict(),
        "n_trials": n_trials,
        "selection_metric": selection_metric,
        "sampler": sampler,
        "seed": seed,
        "timeout_seconds": timeout_seconds,
        "expected_datasets": expected_datasets,
        "training_features": training_features,
        "workflow_experiment": workflow_experiment,
    }
    # A nested flow shares its parent's API, including ephemeral test/dashboard servers.
    context = (
        nullcontext()
        if flow_run.id
        or (not local_data.local_profile(selection.profile) and use_configured_api())
        else temporary_settings(
            {PREFECT_API_URL: None, PREFECT_SERVER_EPHEMERAL_ENABLED: True}
        )
    )
    token = _progress_sink.set(on_progress)
    try:
        with context:
            return tuning_workflow(
                study_name,
                execution_id=uuid4().hex,
                storage_dir=storage_dir,
                resume=resume,
                tracking_dir=tracking_dir,
                operator=operator if operator is not None else Operator.configured(),
                request=request,
                workflow_job=workflow_job,
            )
    finally:
        _progress_sink.reset(token)
