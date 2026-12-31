"""Train and evaluate Model C from a single profile of generated monthly datasets."""

import argparse
import json
import re
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import catboost as cb
import duckdb
import lightgbm as lgb
import sklearn
import skops
import xgboost as xgb
from mlflow.entities import Param, RunTag
from sklearn.ensemble import RandomForestRegressor

from ai_backend.core import settings as storage_settings
from ai_backend.features import local_data
from ai_backend.features.daejeon_periods import check_training_periods
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_region,
    regional_output,
    training_region,
)
from ai_backend.features.sharing_policy import NOTICE
from ai_backend.local_job import local_job
from ai_backend.scratch import scratch_root
from ai_backend.training import daejeon_policy
from ai_backend.training.catboost_adapter import (
    CATBOOST_CATEGORY_ENCODING,
    CATBOOST_MISSING_TOKEN,
    catboost_scoring,
    fit_catboost_regressor,
)
from ai_backend.training.catboost_checkpoints import (
    CatBoostCheckpoints,
    catboost_checkpoints,
)
from ai_backend.training.evaluation_context import (
    FLOW_SCORING_VERSION,
    comparison_context,
)
from ai_backend.training.experiment_metadata import experiment_metadata
from ai_backend.training.feature_selection import GRID_COLUMNS, training_groups
from ai_backend.training.lightgbm_adapter import (
    LIGHTGBM_TRAINING_ORDER_VERSION,
    fit_lightgbm_regressor,
)
from ai_backend.training.lightgbm_early_stopping import (
    EarlyStoppingSpec,
    RoundSummary,
    refit_rounds,
)
from ai_backend.training.lightgbm_settings import DEFAULT_ROUNDS
from ai_backend.training.model_artifacts import ModelArtifacts, fit_identity, read_model
from ai_backend.training.model_c_data import (
    parse_months,
    read_target_basis,
    validation_months,
)
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    evaluate_months,
    lightgbm_scoring,
    normalize_selection_metric,
)
from ai_backend.training.model_c_preparation import (
    PreparedModelCData,
    model_dataset_dir,
    prepare_model_c_data,
)
from ai_backend.training.model_diagnostics import TrainingDiagnostics
from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint
from ai_backend.training.period_evidence import (
    KST,
    add_optuna_boundaries,
    check_optuna_months,
    optuna_period_evidence,
)
from ai_backend.training.period_evidence import (
    SCHEMA_VERSION as PERIOD_SCHEMA_VERSION,
)
from ai_backend.training.prediction_horizons import (
    DEFAULT_HORIZON,
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)
from ai_backend.training.random_forest_adapter import (
    fit_random_forest_regressor,
    random_forest_scoring,
)
from ai_backend.training.run_history import (
    FAILURE_STAGE_TAG,
    FAILURE_SUMMARY_TAG,
    HISTORY_ERRORS,
    RUN_DESCRIPTION_LIMIT,
    RUN_KIND_TAG,
    RUN_TAG,
    Operator,
    TrackedRun,
    dataset_reference,
    local_tracking_dir,
    publish_run,
    read_run_export,
    tracked_run,
    tracking_client,
    validate_run_description,
)
from ai_backend.training.seoul_weight import (
    checked_weight,
    saved_weight,
    weight_metadata,
)
from ai_backend.training.study_sharing import save_model_study
from ai_backend.training.training_settings import (
    MODEL_ALGORITHMS,
    load_training_settings,
    resolve_training_settings,
    training_schema,
    validate_run_title,
)
from ai_backend.training.training_telemetry import TrainingTelemetry
from ai_backend.training.tuning_monitor import TuningMonitor
from ai_backend.training.tuning_origin import (
    origin_tags,
    refit_digest,
    tuning_validation_periods,
)
from ai_backend.training.worker_process import run_worker
from ai_backend.training.xgboost_adapter import (
    fit_xgboost_regressor,
    xgboost_scoring,
)

MODEL_LABELS = DEFAULT_HORIZON.model_labels
DEFAULT_MODELS_DIR = storage_settings.MODEL_C
type ModelCRegressor = (
    lgb.Booster | xgb.Booster | cb.CatBoostRegressor | RandomForestRegressor
)


@dataclass(frozen=True)
class Selection:
    profile: str
    training: tuple[str, ...]
    validation_start: str
    validation_end: str
    max_minutes: int = 60
    policy: str | None = None
    seoul_weight: float = 1.0


@dataclass(frozen=True)
class Progress:
    stage: str
    message: str
    fitted: int = 0
    fraction: float = 0
    max_minutes: int = 60
    target: str | None = None
    target_index: int | None = None
    iteration: int | None = None
    max_iterations: int | None = None


def fit_model_c(
    data: PreparedModelCData,
    *,
    algorithm: str = "lightgbm",
    settings: Mapping | None = None,
    rounds: int | None = None,
    threads: int | None = None,
    report: Callable[[Progress], None],
    checkpoints: CatBoostCheckpoints | None = None,
    on_model: Callable[[str, ModelCRegressor], None] | None = None,
    monitor: TuningMonitor | None = None,
    early_stopping: EarlyStoppingSpec | None = None,
    on_rounds: Callable[[RoundSummary], None] | None = None,
) -> dict[str, ModelCRegressor]:
    """각 모델을 학습 또는 복원한 직후 전달한다. 탐색용 학습은 저장을 생략한다."""
    models = {}

    def collect(target, model):
        models[target] = model
        if on_model is not None:
            on_model(target, model)

    _fit_targets(
        data,
        algorithm=algorithm,
        settings=settings,
        rounds=rounds,
        threads=threads,
        report=report,
        checkpoints=checkpoints,
        sink=collect,
        monitor=monitor,
        early_stopping=early_stopping,
        on_rounds=on_rounds,
    )
    return models


def _fit_in_worker(
    data: PreparedModelCData,
    target: str,
    algorithm: str,
    rounds: int,
    engine_params: dict,
    fit_progress: Callable[[int], None],
    artifacts: ModelArtifacts,
) -> None:
    # 경로와 작은 범주 사전만 전달한다. 배열이나 모델 객체는 프로세스 간 복사하지 않는다.
    # 부모에서 DuckDB 임시 폴더를 관리해 워커가 강제 종료돼도 정리한다.
    with (
        artifacts.stage(target) as pending,
        TemporaryDirectory(dir=scratch_root()) as scratch,
    ):
        request = {
            "scratch": scratch,
            "algorithm": algorithm,
            "run_id": artifacts.manifest["run_id"],
            "target": target,
            "filename": pending.name,
            "max_minutes": data.horizon.max_minutes,
            "train_files": data.train_files,
            "rows": data.training_rows[target],
            "target_basis": data.target_basis,
            "seoul_weight": data.seoul_weight,
            "feature_columns": data.columns,
            "categorical": data.categorical,
            "category_values": data.encoding,
            "threads": engine_params[training_schema(algorithm).thread_key],
            "rounds": rounds,
            "params": engine_params,
        }
        if algorithm == "xgboost":
            request["categories"] = data.xgboost_categories
        (pending.parent / "request.json").write_text(
            json.dumps(request, allow_nan=False), encoding="utf-8"
        )
        run_worker(pending.parent, target, fit_progress, None, algorithm=algorithm)


def _fit_targets(
    data: PreparedModelCData,
    *,
    algorithm: str,
    settings: Mapping | None,
    report: Callable[[Progress], None],
    boundary: Callable[[], None] | None = None,
    sink: ModelArtifacts | Callable[[str, ModelCRegressor], None],
    telemetry: TrainingTelemetry | None = None,
    checkpoints: CatBoostCheckpoints | None = None,
    rounds: int | None = None,
    threads: int | None = None,
    monitor: TuningMonitor | None = None,
    early_stopping: EarlyStoppingSpec | None = None,
    on_rounds: Callable[[RoundSummary], None] | None = None,
) -> list[str]:
    """완료 모델과 CatBoost 체크포인트에서 실제 복원한 타깃을 학습 순서대로 반환한다."""
    restored_targets = []
    artifacts = sink if isinstance(sink, ModelArtifacts) else None
    on_model = sink.save if isinstance(sink, ModelArtifacts) else sink
    record_rounds = early_stopping is not None or on_rounds is not None
    if record_rounds and (algorithm != "lightgbm" or artifacts is not None):
        raise ValueError("조기 종료와 반복 기록은 LightGBM 탐색 학습에서만 지원합니다.")
    if early_stopping is not None:
        if monitor is None:
            raise ValueError("조기 종료에는 검증 표본이 필요합니다.")
        if monitor.columns != data.columns or monitor.categorical != tuple(data.categorical):
            raise ValueError("검증 표본과 학습 피처가 다릅니다.")
        for target in data.horizon.targets:
            monitor.for_target(target)
    summary = RoundSummary({}, {}) if record_rounds else None
    if artifacts is not None and (
        artifacts.targets != data.horizon.targets
        or artifacts.manifest["algorithm"] != algorithm
    ):
        raise ValueError("학습과 모델 저장의 알고리즘 또는 예측 구간이 다릅니다.")
    if checkpoints is not None and algorithm != "catboost":
        raise ValueError(
            "CatBoost 체크포인트는 CatBoost 학습에서만 사용할 수 있습니다."
        )
    if checkpoints is not None and checkpoints.horizon != data.horizon:
        raise ValueError("체크포인트와 학습 데이터의 예측 구간이 다릅니다.")
    engine_params = resolve_training_settings(
        algorithm, settings, rounds=rounds, threads=threads
    )
    best = None
    if artifacts is not None:
        best = refit_rounds(
            algorithm, data.horizon.targets, engine_params,
            artifacts.manifest.get("best_rounds_by_target"),
            artifacts.manifest.get("tuning_origin"),
        )
    ceiling = engine_params.pop("rounds")
    fit_target = {
        "lightgbm": fit_lightgbm_regressor,
        "xgboost": fit_xgboost_regressor,
        "catboost": fit_catboost_regressor,
        "random_forest": fit_random_forest_regressor,
    }[algorithm]

    def emit(event: Progress):
        report(replace(event, max_minutes=data.horizon.max_minutes))

    labels = data.horizon.model_labels
    model_count = len(labels)
    for index, (target, title) in enumerate(labels.items()):
        rounds = best[target] if best is not None else ceiling
        if data.check_stop:
            data.check_stop(force=True)
        if boundary:
            boundary()
        if artifacts is not None and target in artifacts.completed:
            restored_targets.append(target)
            emit(
                Progress(
                    "fit",
                    f"{title} 완료 모델 복원",
                    index + 1,
                    (index + 1) / model_count,
                )
            )
            continue
        if telemetry is not None:
            telemetry.stage(target)
        if (
            checkpoints is not None
            and (restored := checkpoints.restore(target)) is not None
        ):
            on_model(target, restored)
            restored_targets.append(target)
            del restored
            emit(
                Progress(
                    "fit",
                    f"{title} 완료 모델 복원",
                    index + 1,
                    (index + 1) / model_count,
                )
            )
            continue
        emit(
            Progress("fit", f"{title} 학습 데이터 준비 중", index, index / model_count)
        )

        executed = 0

        def fit_progress(iteration, title=title, index=index, target=target, rounds=rounds):
            nonlocal executed
            executed = iteration
            # The CatBoost adapter drains its worker before propagating a stop.
            if data.check_stop and algorithm != "catboost":
                data.check_stop(force=algorithm == "random_forest")
            if (
                data.on_stage
                or early_stopping is not None
                or iteration == 1
                or iteration % 10 == 0
                or iteration == rounds
            ):
                emit(
                    Progress(
                        "fit",
                        f"{title} · {iteration}/{rounds} 반복",
                        index,
                        (index + iteration / rounds) / model_count,
                        target=target,
                        target_index=index + 1,
                        iteration=iteration,
                        max_iterations=rounds,
                    )
                )

        if data.check_stop:
            data.check_stop(force=True)
        if artifacts is not None and algorithm != "catboost":
            _fit_in_worker(
                data, target, algorithm, rounds, engine_params, fit_progress, artifacts
            )
            continue

        if checkpoints is None:
            kwargs = (
                {"categories": data.xgboost_categories}
                if algorithm == "xgboost"
                else {}
            )
            if early_stopping is not None:
                def remember_best(iteration, target=target):
                    summary.best_rounds_by_target[target] = iteration

                kwargs.update(
                    monitor=monitor,
                    early_stopping=early_stopping,
                    on_best_round=remember_best,
                )
            model = fit_target(
                data, target, rounds, engine_params, fit_progress, **kwargs
            )
        else:
            with checkpoints.observe(
                target, data.training_rows[target], len(data.columns)
            ) as record:
                model = fit_catboost_regressor(
                    data,
                    target,
                    rounds,
                    engine_params,
                    fit_progress,
                    on_memory=record,
                )
                checkpoints.save(target, model)
        if data.check_stop:
            data.check_stop(force=True)
        if summary is not None:
            summary.executed_rounds_by_target[target] = executed
            if early_stopping is None:
                summary.best_rounds_by_target[target] = executed
            if executed < rounds:
                # 반복 이벤트를 중복 발행하지 않고 타깃 완료만 표시한다.
                emit(
                    Progress(
                        "fit",
                        f"{title} · {executed}/{rounds} 반복 완료",
                        index + 1,
                        (index + 1) / model_count,
                        target=target,
                        target_index=index + 1,
                        max_iterations=rounds,
                    )
                )
        on_model(target, model)
        del model
    if summary is not None:
        summary.validate(data.horizon.targets, rounds)
        if on_rounds is not None:
            on_rounds(summary)
    return restored_targets


def score_model_c(
    data: PreparedModelCData,
    models: dict[str, ModelCRegressor] | ModelArtifacts,
    *,
    threads: int,
    algorithm: str = "lightgbm",
    selection_metric: str = "mae",
    include_inventory: bool = True,
    checkpoint: MonthlyCheckpoint | None = None,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
    drive_root: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:

    available = models.targets if isinstance(models, ModelArtifacts) else models.keys()
    if set(available) != set(data.horizon.targets):
        raise ValueError("학습 데이터와 평가할 모델의 예측 구간이 다릅니다.")

    diagnostics = None

    def scorer(models, *, tree_limit=0):
        if algorithm == "catboost":
            scoring = catboost_scoring(
                data.columns,
                data.categorical,
                models,
                threads,
                tree_limit=tree_limit,
                missing_token=CATBOOST_MISSING_TOKEN,
                encoding=CATBOOST_CATEGORY_ENCODING,
            )
        elif algorithm == "xgboost":
            scoring = xgboost_scoring(
                data.columns,
                data.xgboost_categories,
                models,
                threads,
                tree_limit=tree_limit,
            )
        elif algorithm == "random_forest":
            fields, joins = data.encoded_projection
            scoring = random_forest_scoring(
                fields, joins, len(data.columns), models, threads, tree_limit=tree_limit
            )
        elif algorithm == "lightgbm":
            fields, joins = data.encoded_projection
            scoring = lightgbm_scoring(
                fields, joins, len(data.columns), models, threads, tree_limit=tree_limit
            )
        else:
            raise ValueError(f"지원하지 않는 학습 알고리즘입니다. {algorithm}")
        return scoring

    if isinstance(models, ModelArtifacts):
        manifest = models.verified_manifest()
        diagnostics = TrainingDiagnostics(data, algorithm, threads)

        def scoring(target):
            model = read_model(
                models.bundle / manifest["models"][target], target, manifest, threads
            )
            diagnostics.measure(target, model, scorer)
            return scorer({target: model})
    else:
        scoring = scorer(models)
    report = evaluate_months(
        data.db,
        data.validation_features,
        data.staged,
        tuple(data.validation_features),
        scoring,
        inventory_dir,
        progress,
        rental_dir=rental_dir,
        drive_root=drive_root,
        selection_metric=selection_metric,
        include_inventory=include_inventory and data.region == SEOUL,
        demand_region=data.region if include_inventory else None,
        check_stop=data.check_stop,
        checkpoint=checkpoint,
        horizon=data.horizon,
    )
    if diagnostics is not None:
        for target in data.horizon.targets:
            if target not in diagnostics.targets:
                if checkpoint is not None:
                    checkpoint.boundary()
                scoring(target)
        report["training_diagnostics"] = diagnostics.targets
    return report


def _record_publication(destination: Path, manifest: dict, published_at: datetime) -> None:
    """게시 직후에도 완전한 명세만 읽히게 하고, 기록 실패 시 가용 시각은 비워 둔다."""
    path = destination / "manifest.json"
    evidence = manifest["period_evidence"]
    final = {
        **manifest,
        "period_evidence": {
            **evidence,
            "artifact_available_at": published_at.isoformat(),
        },
    }
    content = json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    with TemporaryDirectory(dir=destination.parent, prefix=".publication-") as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(content)
        if staged.read_bytes() != content:
            raise ValueError("게시 시각을 기록한 모델 명세가 손상됐습니다.")
        if json.loads(path.read_bytes()) != json.loads(json.dumps(manifest)):
            raise ValueError("게시한 모델 명세가 변경됐습니다.")
        staged.replace(path)


def ensure_model_publication(
    folder: Path, manifest: dict, tracking_dir: Path, *, recover: bool
) -> None:
    """워크플로우에서 검증한 모델의 게시 기록만 복구한다. 구판에 기간 근거를 만들지 않는다."""
    if "period_evidence" not in manifest:
        return
    evidence = manifest["period_evidence"]
    run_id = manifest.get("mlflow_run_id")
    if (
        not isinstance(evidence, dict)
        or evidence.get("schema_version") != PERIOD_SCHEMA_VERSION
        or not run_id
    ):
        raise ValueError("게시 기록의 기간 근거 또는 MLflow 실행 ID를 확인하세요.")
    client = tracking_client(tracking_dir)
    run = client.get_run(run_id)
    tags = run.data.tags
    if (
        run.info.lifecycle_stage != "active"
        or tags.get(RUN_TAG) != folder.name
        or tags.get(RUN_KIND_TAG) != "training"
    ):
        raise ValueError("게시할 모델과 MLflow 학습 실행이 일치하지 않습니다.")

    export = folder / "run.json"
    stamp = evidence.get("artifact_available_at")
    if stamp is not None:
        try:
            published = datetime.fromisoformat(stamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("모델 게시 시각의 형식이 잘못됐습니다.") from exc
        if published.tzinfo is None:
            raise ValueError("모델 게시 시각에 시간대가 없습니다.")
    # 이전 버전은 실제 업로드가 끝나기 전에도 FINISHED 사본을 만들었다.
    archived_path = Path(client.download_artifacts(run_id, "manifest.json"))
    archived = json.loads(archived_path.read_bytes())
    if export.is_file():
        info = read_run_export(folder)["info"]
        if info["run_id"] != run_id or info["status"] != "FINISHED":
            raise ValueError("게시할 모델과 내보낸 MLflow 실행 기록이 다릅니다.")
        if stamp and run.info.status == "FINISHED" and archived == manifest:
            return
    if not recover:
        raise ValueError("모델 게시 기록이 미완료입니다. 학습 워크플로우를 재개하세요.")

    # 구판은 명세 교체와 재업로드 실패를 각각 save와 tracking으로 기록했다.
    if run.info.status not in {"RUNNING", "FINISHED"} and not (
        run.info.status == "FAILED"
        and tags.get(FAILURE_STAGE_TAG) in {"publication", "save", "tracking"}
    ):
        raise ValueError("게시 단계에서 중단된 MLflow 실행만 복구할 수 있습니다.")
    # 게시 전에 저장한 원본과 가용 시각 외의 값이 다르면 덮어쓰지 않는다.
    before = {**manifest, "period_evidence": evidence.copy()}
    before["period_evidence"].pop("artifact_available_at", None)
    if archived != before and archived != manifest:
        raise ValueError("MLflow와 로컬 모델의 게시 명세가 일치하지 않습니다.")

    tracking = TrackedRun(client, run_id, stage="publication")
    try:
        # 구판의 선행 완료 사본은 복구 중이나 재실패 시 공유되지 않도록 제거한다.
        export.unlink(missing_ok=True)
        if not stamp:
            # 실제 게시 시각을 모르면 복구 시각보다 일찍 사용할 수 있었다고 가정하지 않는다.
            _record_publication(folder, manifest, datetime.now(KST))
        for key in (FAILURE_STAGE_TAG, FAILURE_SUMMARY_TAG):
            if key in tags:
                client.delete_tag(run_id, key)
        tracking.finish_publication(folder)
    except Exception as exc:
        tracking.fail(exc)
        raise


@local_job()
def train_model_c(
    dataset_dir: Path,
    models_dir: Path,
    selection: Selection,
    *,
    region: str = SEOUL,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
    algorithm: str = "lightgbm",
    selection_metric: str = "mae",
    rounds: int | None = None,
    settings: Mapping | None = None,
    progress: Callable[[Progress], None] | None = None,
    operator: Operator | None = None,
    tracking_dir: Path | None = None,
    share_drive: Path | None = None,
    demand_drive: Path | None = None,
    run_id: str | None = None,
    run_title: str | None = None,
    resume: bool = False,
    validation_dir: Path | None = None,
    boundary: Callable[[], None] | None = None,
    horizon: PredictionHorizon | None = None,
    run_description: str | None = None,
    expected_datasets: dict[str, str] | None = None,
    training_features: tuple[str, ...] | None = None,
    workflow_experiment: dict | None = None,
    require_tracking: bool = False,
    tuning_origin: dict | None = None,
    best_rounds_by_target: dict[str, int] | None = None,
    tuning_validation_months: tuple[str, ...] = (),
    copied_validation_months: tuple[str, ...] = (),
    copied_optuna_evidence: dict | None = None,
    tuning_local_only: bool = False,
    source_study: dict | None = None,
) -> Path:
    """Save one complete run with model files, its feature encoding and held-out metrics."""
    training_region(region)
    groups = training_groups(training_features, region)
    selection_record = {"training_features": list(groups)} if groups is not None else {}
    link = experiment_metadata(workflow_experiment)
    if tuning_origin is not None and (
        saved_weight(tuning_origin) != selection.seoul_weight
        or tuning_origin.get("training_features")
        != selection_record.get("training_features")
        or (
            link
            and tuning_origin.get("workflow_experiment", workflow_experiment)
            != workflow_experiment
        )
    ):
        raise ValueError("원본 Optuna Study와 학습 피처, 가중치 또는 실험 그룹이 다릅니다.")
    models_dir = regional_output(models_dir, region)
    dataset_dir = model_dataset_dir(dataset_dir, region, inventory_dir, rental_dir)
    horizon = horizon or PredictionHorizon(selection.max_minutes)

    def report(event: Progress):
        if progress is not None:
            progress(replace(event, max_minutes=horizon.max_minutes))

    private = local_data.local_profile(selection.profile)
    if private:
        local_data.check_training_paths(
            dataset_dir / selection.profile,
            models_dir,
            tracking_dir or local_tracking_dir(),
            drive=share_drive,
        )
    selection_metric = normalize_selection_metric(selection_metric)
    training = tuple(sorted(set(selection.training)))
    study_months = tuning_validation_periods(
        list(tuning_validation_months), tuning_origin
    )
    # 독립 평가에서는 모든 선정 월을 제외하되 Study의 정답 경계는 원래 월로 검사한다.
    copied_only = sorted(
        set(parse_months(list(copied_validation_months))) - set(study_months)
    )
    selection_months = tuple(sorted(set(study_months).union(copied_only)))
    if region == DAEJEON:
        check_training_periods(
            training,
            (selection.validation_start, selection.validation_end, *selection_months),
        )
    created_at = datetime.now(timezone(timedelta(hours=9)))
    # 제목은 표시용이며 중복될 수 있다. 경로와 이력 연결은 실행 ID만 사용한다.
    title = validate_run_title(run_title or "") or created_at.date().isoformat()
    description = validate_run_description(run_description)
    if run_id is None:
        run_id = f"run-{created_at:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    elif not re.fullmatch(r"run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", run_id):
        raise ValueError("학습 실행 ID 형식을 확인하세요.")
    destination = models_dir / run_id
    if destination.exists():
        raise FileExistsError(f"이미 저장된 학습 실행입니다. {destination}")
    operator = operator if operator is not None else Operator.configured()
    if algorithm not in MODEL_ALGORITHMS:
        raise ValueError(f"지원하지 않는 학습 알고리즘입니다. {algorithm}")
    library_version = {
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "catboost": cb.__version__,
        "random_forest": sklearn.__version__,
    }[algorithm]
    versions = {f"{algorithm}_version": library_version}
    if algorithm == "lightgbm":
        versions["training_order_version"] = LIGHTGBM_TRAINING_ORDER_VERSION
    elif algorithm == "random_forest":
        versions["skops_version"] = skops.__version__
    params = {
        "max_minutes": str(horizon.max_minutes),
        "model_count": str(horizon.model_count),
        "algorithm": algorithm,
        "region": region,
        "profile": selection.profile,
        "training_months": ",".join(training),
        "selection_metric": selection_metric,
        "evaluation_kind": "training_validation",
        **versions,
    }
    if selection_months:
        params["tuning_validation_months"] = ",".join(selection_months)
    warning = None
    tracking = None

    @contextmanager
    def record_history():
        nonlocal tracking, warning
        try:
            yield
        except HISTORY_ERRORS as exc:
            if require_tracking:
                raise
            if tracking is not None:
                tracking.fail(exc)
            tracking = None
            warning = f"MLflow 기록·내보내기 실패 · {exc}"

    with ExitStack() as temporary:
        with record_history():
            tracking = temporary.enter_context(
                tracked_run(
                    tracking_dir or local_tracking_dir(),
                    run_id,
                    created_at,
                    operator,
                    params,
                    run_title=title,
                    run_description=description,
                    experiment={**link, **selection_record, "region": region},
                )
            )
        if tracking is not None:
            tracking.stage = "data"
        training_settings = resolve_training_settings(
            algorithm, settings, rounds=rounds
        )
        if best_rounds_by_target is not None and rounds is not None and (
            settings is None or settings.get("rounds") != rounds
        ):
            raise ValueError("재학습 시 원래 반복 상한을 변경할 수 없습니다.")
        best = refit_rounds(
            algorithm, horizon.targets, training_settings, best_rounds_by_target, tuning_origin
        )
        thread_key = training_schema(algorithm).thread_key
        threads = training_settings[thread_key]
        if tracking is not None:
            with record_history():
                tracking.client.log_batch(
                    tracking.id,
                    synchronous=True,
                    params=[
                        Param(key, str(value))
                        for key, value in training_settings.items()
                    ] + [
                        Param(f"best_rounds_by_target/{key}", str(value))
                        for key, value in (best or {}).items()
                    ],
                )
        sources = output_profiles(dataset_dir, region=region).get(selection.profile, {})
        validation = validation_months(
            training, selection.validation_start, selection.validation_end, set(sources)
        )
        if tracking is not None:
            with record_history():
                tracking.client.log_param(
                    tracking.id,
                    "validation_months",
                    ",".join(validation),
                    synchronous=True,
                )
        telemetry = temporary.enter_context(TrainingTelemetry(scratch_root()))
        with prepare_model_c_data(
            dataset_dir,
            selection.profile,
            sources,
            training,
            validation,
            threads=threads,
            region=region,
            expected_datasets=expected_datasets, policy=selection.policy,
            seoul_weight=selection.seoul_weight,
            training_features=groups,
            keep_legacy_grid=bool(GRID_COLUMNS.intersection(
                (tuning_origin or {}).get("feature_columns", ())
            )),
            horizon=horizon,
            progress=lambda month: report(
                Progress("data", f"{month} 학습셋 버전 기록·피처와 정답 결합 중")
            ),
        ) as data:
            references = [dataset_reference(item) for item in data.inputs]
            period_evidence = None
            if horizon.max_minutes == 120:
                optuna_evidence = (
                    optuna_period_evidence(tuning_origin)
                    if tuning_origin is not None
                    else copied_optuna_evidence
                )
                period_evidence = add_optuna_boundaries(
                    data.target_boundaries, optuna_evidence, study_months
                )
            policy = (
                daejeon_policy.metadata(data.target_basis) if region == DAEJEON else {}
            )
            if region == SEOUL and references and "selected_policy" in references[0]:
                policy = {k: references[0][k] for k in ("selected_policy", "target_policy_version")}
            policy.update(weight_metadata(data.seoul_weight))
            if tuning_origin is not None:
                # Compare actual staged inputs, including the roles and hashes of every month.
                context = {
                    "region": region,
                    "profile": selection.profile,
                    "algorithm": algorithm,
                    "training_settings": training_settings,
                    "selection_metric": selection_metric,
                    "scoring_version": FLOW_SCORING_VERSION,
                    "target_basis": data.target_basis,
                    "training_months": list(training),
                    "validation_months": list(validation),
                }
                source_data = tuning_origin.get("datasets", [])
                if (
                    tuning_origin.get("max_minutes", 60) != horizon.max_minutes
                    or (
                        groups is not None
                        and tuning_origin.get("feature_columns") != list(data.columns)
                    )
                    or any(
                        tuning_origin.get(key) != value
                        for key, value in context.items()
                    )
                    or sorted(source_data, key=lambda row: row["name"])
                    != sorted(references, key=lambda row: row["name"])
                ):
                    raise ValueError(
                        "원본 Study·Trial과 실제 학습 조건 또는 데이터 버전이 다릅니다."
                    )
            if tracking is not None:
                with record_history():
                    tracking.client.log_inputs(tracking.id, datasets=data.inputs)
                    if policy:
                        tracking.client.log_batch(
                            tracking.id,
                            synchronous=True,
                            params=[
                                Param(key, str(value))
                                for key, value in dict(
                                    policy, target_basis=data.target_basis
                                ).items()
                            ],
                        )
                    if tuning_origin is not None:
                        tracking.client.log_batch(
                            tracking.id,
                            synchronous=True,
                            tags=[
                                RunTag(key, value)
                                for key, value in origin_tags(tuning_origin).items()
                            ],
                        )
            labels = data.horizon.model_labels
            missing = [
                labels[key] for key, rows in data.training_rows.items() if not rows
            ]
            if missing:
                raise ValueError(
                    f"학습에 사용할 유효 정답이 없습니다. {', '.join(missing)}"
                )
            if not any(data.validation_rows.values()):
                raise ValueError("검증에 사용할 유효 정답이 없습니다.")

            if tracking is not None:
                tracking.stage = "fit"
            checkpoints = None
            if algorithm == "catboost":
                checkpoints = temporary.enter_context(
                    catboost_checkpoints(
                        models_dir,
                        run_id,
                        {
                            **({"region": region} if region == DAEJEON else {}),
                            "profile": selection.profile,
                            "local_only": data.local_only
                            or tuning_local_only
                            or bool(tuning_origin and tuning_origin.get("local_only"))
                            or bool(source_study and source_study.get("local_only")),
                            "datasets": references,
                            "target_basis": data.target_basis,
                            **weight_metadata(data.seoul_weight),
                            "columns": data.columns,
                            **selection_record,
                            "categorical": data.categorical,
                            "settings": training_settings,
                            "encoding": CATBOOST_CATEGORY_ENCODING,
                            "version": library_version,
                        },
                        horizon=data.horizon,
                    )
                )
            if algorithm == "catboost":
                category_metadata = {
                    "category_missing_token": CATBOOST_MISSING_TOKEN,
                    "category_encoding": CATBOOST_CATEGORY_ENCODING,
                }
            else:
                category_metadata = {
                    "category_values": data.xgboost_categories
                    if algorithm == "xgboost"
                    else data.encoding
                }

            local_only = (
                data.local_only
                or tuning_local_only
                or bool(tuning_origin and tuning_origin.get("local_only"))
                or bool(source_study and source_study.get("local_only"))
            )
            manifest = {
                **link,
                "local_only": local_only,
                "schema_version": 1,
                "run_id": run_id,
                "run_title": title,
                "run_description": description,
                "mlflow_run_id": tracking.id if tracking is not None else None,
                "operator_id": operator.id or None,
                "operator_name": operator.name or None,
                "algorithm": algorithm,
                "created_at_kst": created_at.isoformat(timespec="seconds"),
                "profile": selection.profile,
                "training_months": training,
                "validation_months": validation,
                "selection_metric": selection_metric,
                "region": region,
                **policy,
                "evaluation_kind": "training_validation",
                "scoring_version": FLOW_SCORING_VERSION,
                "target_basis": data.target_basis,
                "rounds": training_settings["rounds"],
                "training_settings": training_settings,
                **({"best_rounds_by_target": best} if best is not None else {}),
                **versions,
                "feature_columns": data.columns,
                **selection_record,
                "categorical": data.categorical,
                **category_metadata,
                "training_rows": data.training_rows,
                "datasets": references,
                "default_training_settings": resolve_training_settings(algorithm),
                **(
                    {"tuning_validation_months": selection_months}
                    if selection_months else {}
                ),
                **({"copied_validation_months": copied_only} if copied_only else {}),
                **(
                    {"tuning_origin": tuning_origin}
                    if tuning_origin is not None
                    else {}
                ),
            }
            artifacts = ModelArtifacts(models_dir, manifest, data.horizon)
            if resume:
                artifacts.resume(threads, boundary=boundary, telemetry=telemetry)
            restored_targets = _fit_targets(
                data,
                telemetry=telemetry,
                algorithm=algorithm,
                settings=training_settings,
                report=report,
                checkpoints=checkpoints,
                sink=artifacts,
                boundary=boundary,
            )
            if boundary:
                boundary()
            telemetry.stage("score")
            if tracking is not None:
                tracking.stage = "score"
            count = data.horizon.model_count
            checkpoint = None
            if validation_dir is not None and boundary is not None:
                checkpoint = MonthlyCheckpoint(
                    validation_dir,
                    {
                        "run_id": run_id,
                        "fit": fit_identity(artifacts.manifest),
                        "datasets": references,
                        "scoring_version": FLOW_SCORING_VERSION,
                        "sha256": artifacts.verified_manifest()["model_sha256"],
                    },
                    boundary,
                )
            metrics = score_model_c(
                data,
                artifacts,
                checkpoint=checkpoint,
                algorithm=algorithm,
                threads=threads,
                inventory_dir=inventory_dir,
                rental_dir=rental_dir,
                drive_root=demand_drive if demand_drive is not None else share_drive,
                selection_metric=selection_metric,
                progress=lambda month: report(
                    Progress(
                        "score",
                        f"{month} 검증 지표와 기준 모델 계산 중",
                        count,
                        1,
                    )
                ),
            )

        if boundary:
            boundary()
        if tracking is not None:
            tracking.stage = "save"
        telemetry.stage("verify")
        report(Progress("save", "저장 모델 확인 및 검증 결과 저장 중", count, 1))
        manifest = artifacts.verified_manifest()
        manifest["resumed_targets"] = restored_targets
        if period_evidence is not None:
            # 게시 전에는 정답 경계만 기록한다. 가용 시각이 없으면 본 실험 근거가 부족하다.
            manifest["period_evidence"] = period_evidence
        saved = artifacts.bundle
        if (
            source_study is not None
            and tuning_origin
            and tuning_origin.get("share_digest")
        ):
            # Commit the exact, portable Study revision atomically with its local model.
            save_model_study(saved, tuning_origin, source_study)
        metrics = {
            **link,
            "run_id": run_id,
            "region": region,
            "profile": selection.profile,
            **policy,
            **metrics,
            **selection_record,
            **({"feature_columns": data.columns} if selection_record else {}),
            "evaluation_kind": "training_validation",
            "comparison_context": comparison_context(
                region=region,
                profile=selection.profile,
                target_basis=data.target_basis,
                evaluation_kind="training_validation",
                inputs=data.inputs,
            ),
        }
        # 완료 결과에만 붙인다. 재개 판정과 검증 체크포인트 키에는 측정값을 넣지 않는다.
        manifest["training_telemetry"] = telemetry.finish(horizon.targets)
        for name, content in (("manifest", manifest), ("metrics", metrics)):
            (saved / f"{name}.json").write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        for name, content in (("manifest", manifest), ("metrics", metrics)):
            if json.loads((saved / f"{name}.json").read_bytes()) != json.loads(
                json.dumps(content)
            ):
                raise ValueError(f"모델 저장 결과가 다릅니다. {name}")
        if tracking is not None:
            tracking.stage = "tracking"
            with record_history():
                tracking.finish(
                    saved, metrics, data.training_rows,
                    defer_completion=period_evidence is not None,
                )
            if tracking is not None:
                tracking.stage = "save"
            else:
                (saved / "run.json").unlink(missing_ok=True)
        artifacts.publish(destination)
        if period_evidence is not None:
            if tracking is not None:
                tracking.stage = "publication"
            _record_publication(destination, manifest, datetime.now(created_at.tzinfo))
            if tracking is not None:
                with record_history():
                    tracking.finish_publication(destination)
                if tracking is not None:
                    tracking.stage = "save"
        if resume:
            artifacts.cleanup_previous()
            if checkpoint:
                checkpoint.cleanup(validation)
    if local_only and share_drive is not None:
        warning = warning or NOTICE
    elif share_drive is not None and warning is None:
        report(Progress("save", "공유 Drive에 모델과 검증 결과 게시 중", count, 1))
        try:
            publish_run(destination, share_drive)
        except (OSError, ValueError) as exc:
            warning = f"공유 Drive 게시 실패 · {exc}"
    message = f"학습과 검증 완료 · {title}"
    if warning:
        message += f" · 로컬 모델 저장됨 · {warning}"
    elif private:
        message += " · 로컬 전용"
    elif share_drive is not None:
        message += " · 공유 Drive 게시 완료"
    report(Progress("done", message, count, 1))
    return destination


def load_reports(models_dir: Path, *, region: str = SEOUL) -> dict[str, dict]:
    reports = {}
    models_dir = regional_output(models_dir, region)
    for folder in sorted(models_dir.glob("run-*"), reverse=True):
        try:
            manifest = folder / "manifest.json"
            if artifact_region(read_report(manifest)) != region:
                continue
            content = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            if (
                content["run_id"] == folder.name
                and content["monthly"]
                and content["overall"]
            ):
                content["target_basis"] = read_target_basis(folder / "manifest.json")
                reports[folder.name] = content
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return reports


def load_refit_settings(
    path: Path, *, region: str = SEOUL
) -> tuple[dict, tuple[str, ...], bool]:
    """기존 설정 파일의 세 항목 반환 형식을 유지한다."""
    settings, months, local_only, groups = load_refit_config(path, region=region)
    if groups is not None:
        raise ValueError("선택 피처가 포함된 추천 설정은 load_refit_config로 읽으세요.")
    return settings, months, local_only


def load_refit_config(
    path: Path, *, region: str = SEOUL
) -> tuple[dict, tuple[str, ...], bool, tuple[str, ...] | None]:
    """복사한 추천 설정의 피처와 튜닝 검증 기간을 함께 읽는다."""
    return _parse_refit_config(load_training_settings(path), region)


def _parse_refit_config(payload: dict, region: str):
    if not payload.keys() & {
        "training_settings", "tuning_validation_months", "best_rounds_by_target", "refit_sha256"
    }:
        return payload, (), False, None
    payload = payload.copy()
    if "refit_sha256" in payload or "best_rounds_by_target" in payload:
        digest = payload.pop("refit_sha256", None)
        if "best_rounds_by_target" not in payload or digest != refit_digest(payload):
            raise ValueError("추천 설정이 변경되었습니다. 사용자 정의 학습에서는 최적 반복 수와 체크섬을 제외하세요.")
    if "best_rounds_by_target" in payload:
        best = payload.pop("best_rounds_by_target")
        settings = payload.get("training_settings")
        if not isinstance(best, dict) or not isinstance(settings, dict):
            raise ValueError("추천 설정과 최적 반복 수 객체를 확인하세요.")
        targets = next((
            h.targets for h in map(PredictionHorizon, SUPPORTED_HORIZONS)
            if set(h.targets) == best.keys()
        ), None)
        if targets is None:
            raise ValueError("최적 반복 수의 타깃 구성이 올바르지 않습니다.")
        refit_rounds("lightgbm", targets, settings, best)
    if payload.pop("region", SEOUL) != region:
        raise ValueError("추천 설정과 학습 지역이 다릅니다.")
    from ai_backend.features.target_bundle import policies
    checked_weight(
        payload.pop("seoul_weight", 1.0),
        estimated=region == SEOUL and payload.get("target_choice") in (None, "T02"),
    )
    if "target_choice" in payload and payload.pop("target_choice") not in policies(region):
        raise ValueError("추천 설정의 정답 정책과 지역이 다릅니다.")
    groups = training_groups(payload.pop("training_features", None), region)
    evidence = payload.pop("optuna_period_evidence", None)
    local_only = payload.pop("local_only", False)
    if type(local_only) is not bool:
        raise ValueError("추천 설정의 local_only는 불리언이어야 합니다.")
    if set(payload) != {
        "training_settings",
        "tuning_validation_months",
    } or not isinstance(payload.get("training_settings"), dict):
        raise ValueError(
            "추천 설정 JSON에는 training_settings 객체와 tuning_validation_months 배열이 필요합니다."
        )
    months = parse_months(payload["tuning_validation_months"])
    check_optuna_months(evidence, months)
    if not months:
        raise ValueError("추천 설정의 튜닝 검증 월이 비어 있습니다.")
    return payload["training_settings"], months, local_only, groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), default=SEOUL)
    parser.add_argument("--dataset-dir", type=Path, default=storage_settings.TRAINING_SETS)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--target-policy", choices=("T01", "T02", "A", "B", "C"))
    parser.add_argument("--seoul-weight", type=float, help="서울 T02 추정 구간 학습 가중치 (0.1~1.0)")
    parser.add_argument("--training-features", nargs="*", help="피처 묶음 ID, 값 없이 지정하면 필수 열만 사용")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--train-months", nargs="+", required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--inventory-dir", type=Path)
    parser.add_argument(
        "--rental-dir", type=Path, help="기준 모델용 월별 10분 대여·반납 집계 폴더"
    )
    parser.add_argument(
        "--drive-root", type=Path, help="완료 실행을 게시할 공유 Drive bike-ai 폴더"
    )
    parser.add_argument(
        "--selection-metric",
        choices=SELECTION_METRICS,
        default="mae",
        help="전체 타깃의 평균 검증 지표",
    )
    parser.add_argument("--algorithm", choices=MODEL_ALGORITHMS, default="lightgbm")
    parser.add_argument(
        "--run-title", help="실행 제목 (기본값은 한국 시간 기준 학습 시작일)"
    )
    parser.add_argument(
        "--run-description", help=f"실행 설명 (선택, 최대 {RUN_DESCRIPTION_LIMIT}자)"
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="알고리즘 설정 JSON 또는 대시보드에서 복사한 추천 설정 JSON",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        help=f"부스팅 반복 횟수 (기본 {DEFAULT_ROUNDS}) 또는 Random Forest 트리 수 (기본 100)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="조건과 체크섬이 맞는 완료 모델을 재사용"
    )
    parser.add_argument(
        "--max-minutes", type=int, choices=SUPPORTED_HORIZONS, default=60
    )
    args = parser.parse_args()
    selection = Selection(
        args.profile,
        tuple(args.train_months),
        args.validation_start,
        args.validation_end, args.max_minutes, args.target_policy,
    )
    drive_root = storage_settings.drive_root(args.drive_root)
    try:
        # 추천 피처와 정책은 같은 설정 파일 사본에서 복원한다.
        payload = load_training_settings(args.settings) if args.settings else None
        choice = payload.get("target_choice") if payload is not None else None
        factor = args.seoul_weight
        if payload and "training_settings" in payload:
            saved_factor = payload.get("seoul_weight", 1.0)
            if factor is not None and factor != saved_factor:
                raise ValueError("추천 설정과 선택한 추정 0건 가중치가 다릅니다.")
            factor = saved_factor
        if factor is not None:
            selection = replace(selection, seoul_weight=factor)
        optuna_evidence = payload.get("optuna_period_evidence") if payload else None
        best = payload.get("best_rounds_by_target") if payload else None
        settings, study_months, tuning_local_only, groups = (
            _parse_refit_config(payload, args.region)
            if payload is not None
            else (None, (), False, None)
        )
        if args.training_features is not None:
            requested = training_groups(args.training_features, args.region)
            if (groups is not None or best is not None) and requested != groups:
                raise ValueError("추천 설정과 선택한 학습 피처가 다릅니다.")
            groups = requested
        if best is not None:
            refit_rounds(args.algorithm, PredictionHorizon(args.max_minutes).targets, settings, best)
            if args.target_policy is not None and args.target_policy != choice:
                raise ValueError("최적 반복 수와 선택한 정답 정책이 다릅니다.")
        if choice is not None:
            if args.target_policy is not None and args.target_policy != choice:
                raise ValueError("추천 설정과 선택한 정답 정책이 다릅니다.")
            selection = replace(selection, policy=choice)
        output = train_model_c(
            args.dataset_dir,
            args.models_dir,
            selection,
            region=args.region,
            inventory_dir=args.inventory_dir,
            rental_dir=args.rental_dir,
            rounds=args.rounds,
            algorithm=args.algorithm,
            run_title=args.run_title,
            resume=args.resume,
            horizon=PredictionHorizon(args.max_minutes),
            run_description=args.run_description,
            selection_metric=args.selection_metric,
            settings=settings,
            tuning_validation_months=study_months,
            copied_optuna_evidence=optuna_evidence,
            best_rounds_by_target=best,
            training_features=groups,
            tuning_local_only=tuning_local_only,
            progress=lambda event: print(event.message, flush=True),
            share_drive=drive_root,
        )
    except (
        *HISTORY_ERRORS,
        RuntimeError,
        ValueError,
        duckdb.Error,
        lgb.basic.LightGBMError,
        cb.CatBoostError,
        xgb.core.XGBoostError,
    ) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
