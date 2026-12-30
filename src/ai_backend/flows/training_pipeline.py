"""Run and resume the local Prefect workflow for the shared Model C pipeline."""

import argparse
import errno
import sqlite3
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from socket import create_connection
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

import duckdb
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run, task_run
from prefect.settings import (
    PREFECT_API_URL,
    PREFECT_SERVER_EPHEMERAL_ENABLED,
    temporary_settings,
)

from ai_backend.checkpoint_files import direct_path
from ai_backend.core import settings as storage_settings
from ai_backend.features import target_bundle
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import unversioned_feature_profile
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.profile_versions import (
    LEGACY_ESTIMATED_SUFFIX,
    LEGACY_ESTIMATED_TARGET_BASIS,
    LEGACY_NOTICE,
)
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    nationwide_destination,
    regional_output,
)
from ai_backend.features.registry import INVENTORY_COUNTS, RENTAL_COUNTS
from ai_backend.features.sharing_policy import dataset_local_only, run_local_only
from ai_backend.flows.feature_experiments import (
    FEATURE_MODES,
    enqueue_feature_experiments,
    plan_feature_experiments,
    plan_summary,
)
from ai_backend.flows.monthly_pipeline import verified_dataset_id
from ai_backend.flows.workflow_queue import (
    StartRegistrationTimeout,
    WorkflowQueue,
    check_execution_order,
    queue_error_message,
)
from ai_backend.flows.workflow_state import (
    DEFAULT_WORKFLOWS_DIR,
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
    now,
    registration_lock,
)
from ai_backend.local_job import WorkflowStopped, local_job
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.storage.inputs import comparable_sources, input_path
from ai_backend.training import daejeon_policy
from ai_backend.training.evaluate_model_c import (
    restore_catboost,
    restore_random_forest,
    restore_xgboost,
)
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.inventory_benchmarks import METHODS
from ai_backend.training.lightgbm_early_stopping import refit_rounds
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.model_c_data import manifest_target_basis
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.prediction_horizons import SUPPORTED_HORIZONS
from ai_backend.training.resource_estimate import resource_summary
from ai_backend.training.run_history import (
    Operator,
    local_tracking_dir,
    publish_run,
    read_run_export,
    redact_user_home,
)
from ai_backend.training.seoul_weight import saved_weight
from ai_backend.training.study_sharing import publish_study
from ai_backend.training.train_model_c import (
    DEFAULT_MODELS_DIR,
    Selection,
    ensure_model_publication,
    train_model_c,
)
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
)
from ai_backend.training.tuning_context import TuningContext
from ai_backend.training.tuning_options import (
    PRESETS,
    add_early_stopping_arguments,
    add_pruning_arguments,
    cli_options,
    resolve_tuning_options,
    search_budget,
)
from ai_backend.training.tuning_origin import origin_tags, trial_origin
from ai_backend.training.tuning_space import tuning_space_from_config

TRANSIENT_ERRORS = {errno.EAGAIN, errno.EIO, errno.ETIMEDOUT, errno.ECONNRESET}


def is_transient_io_error(error: BaseException | None) -> bool:
    while isinstance(error, BaseException):
        if isinstance(error, OSError) and (
            error.errno in TRANSIENT_ERRORS
            or getattr(error, "winerror", None) in (32, 33)
        ):
            return True
        error = error.__cause__
    return False


def retry_io(_task, _task_run, state) -> bool:
    return is_transient_io_error(state.result(raise_on_failure=False))


IO_TASK = {
    "cache_policy": NO_CACHE,
    "persist_result": False,
    "retries": 1,
    "retry_delay_seconds": 4,
    "retry_condition_fn": retry_io,
}


def run_stage(
    job: WorkflowRecord, key: str, action: Callable[[], tuple[bool, str]]
) -> str:
    job.boundary()
    started = monotonic()
    job.update_step(
        key,
        status="running",
        started_at=now().isoformat(timespec="seconds"),
        seconds=None,
        task_attempt=task_run.run_count or 1,
        message="",
    )
    try:
        reused, message = action()
    except WorkflowStopped:
        raise
    except Exception as exc:
        if job.stopping() and is_transient_io_error(exc):
            raise WorkflowStopped("정지 요청으로 파일 작업 재시도 생략") from None
        job.update_step(
            key,
            status="failed",
            seconds=round(monotonic() - started, 2),
            message=redact_user_home(str(exc)),
        )
        raise
    job.update_step(
        key,
        status="reused" if reused else "completed",
        seconds=round(monotonic() - started, 2),
        message=message,
    )
    return message


@task(name="월별 원본 정제", task_run_name="정제 {month}", **IO_TASK)
def prepare_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> None:
    def work() -> tuple[bool, str]:
        created = request.monthly.prepare(month)
        if created:
            return False, "정제 완료 · " + ", ".join(created)
        return True, "현재 정제 자료 확인"

    run_stage(job, f"prepare:{month}", work)


def month_folder(request: WorkflowRequest, month: str) -> Path:
    folder = request.monthly.folder(month)
    root = Path(request.datasets)
    training, validation = request.months()
    if month not in (*training, *validation) or not all(
        direct_path(root, folder / name)
        for name in (
            "manifest.json",
            "features.parquet",
            *((target_bundle.RECORDED, target_bundle.ESTIMATED) if request.unified_revision else (target_bundle.LEGACY,)),
            "quality.json",
        )
    ):
        raise ValueError("학습셋 경로에 링크 또는 잘못된 월이 있습니다.")
    return folder


def _recorded_source_versions(
    manifest: dict, region: str = SEOUL, *, current: dict[str, str] | None = None
) -> dict[str, str] | None:
    stored = manifest.get("source_versions", [])
    if not isinstance(stored, list):
        return None
    recorded = {}
    for item in stored:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return None
        name = item["path"]
        if (current is None or name not in current) and (
            moved := nationwide_destination(PurePosixPath(name), region)
        ):
            name = moved.as_posix()
        if name in recorded:
            return None
        recorded[name] = item.get("sha256")
    try:
        return comparable_sources(recorded)
    except ValueError:
        return None


def matching_sources(request: WorkflowRequest, month: str, manifest: dict) -> None:
    """기존 호출부도 월별 처리와 같은 기준으로 입력 판본을 확인한다."""
    request.monthly.matching_sources(month, manifest)


def _repairable_month_manifest(
    job: WorkflowRecord, request: WorkflowRequest, month: str, folder: Path
) -> tuple[str, Path] | None:
    pin = job.read()["steps"][f"dataset:{month}"].get("created_manifest")
    manifest = folder / "manifest.json"
    if (
        not pin
        or (request.model_root / job.model_id).exists()
        or month_folder(request, month) != folder
        or not manifest.is_file()
        or checksum(manifest) != pin
    ):
        return None
    return pin, manifest


@task(name="월별 학습셋 생성", task_run_name="학습셋 {month}", **IO_TASK)
def generate_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> None:
    def work() -> tuple[bool, str]:
        folder = month_folder(request, month)
        try:
            result = request.monthly.generate(month, complete_optional_estimates=False)
        except ValueError:
            if not folder.exists() or not (
                repairable := _repairable_month_manifest(job, request, month, folder)
            ):
                raise
            _, manifest = repairable
            if all(
                (folder / name).is_file()
                for name in ("features.parquet", *target_bundle.names(read_report(manifest)), "quality.json")
            ):
                raise
            matching_sources(request, month, read_report(manifest, preserve_io=True))
            return True, "누락된 학습셋 파일 복구 예정"
        if result is None:
            return True, "기존 학습셋의 입력 체크섬 일치"
        features, targets = result
        job.update_step(
            f"dataset:{month}", created_manifest=checksum(folder / "manifest.json")
        )
        return False, f"피처 {features:,}행 · 정답 {targets:,}행"

    run_stage(job, f"dataset:{month}", work)


def _checked_dataset_id(request: WorkflowRequest, month: str) -> str:
    folder = request.monthly.output / request.profile / month
    manifest = read_report(folder / "manifest.json", preserve_io=True)
    if (
        manifest.get("region", SEOUL) != SEOUL
        or manifest.get("max_minutes", 60) != request.max_minutes
        or (
            request.max_minutes == 120
            and manifest.get("target_columns") != list(request.horizon.target_columns)
        )
        or manifest.get("month") != month
        or set(manifest.get("feature_groups", ())) != set(request.features)
    ):
        raise ValueError(f"{month} 학습셋 파일 또는 품질 기록이 불완전합니다. {folder}")
    return verified_dataset_id(folder, manifest)


@task(name="월별 학습셋 품질 확인", task_run_name="품질 확인 {month}", **IO_TASK)
def verify_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> str:
    key = f"quality:{month}"
    prior = job.read()["steps"][key].get("message")

    def work() -> tuple[bool, str]:
        folder = month_folder(request, month)
        try:
            dataset_id = request.monthly.verify(month)
        except (ValueError, FileNotFoundError):
            # Only repair a month created here, with its original manifest intact.
            # A finalized model must keep its original publication checks.
            repairable = _repairable_month_manifest(job, request, month, folder)
            if repairable is None:
                raise
            pin, manifest = repairable
            job.boundary()
            original = read_report(manifest, preserve_io=True)
            pinned_sources = request.monthly.matching_sources(month, original)
            # 재생성 시 예측 구간·지역·피처 경로가 다시 붙으므로 중복을 피한다.
            with TemporaryDirectory(dir=request.datasets, prefix=".repair-") as tmp:
                staged = replace(request, datasets=tmp)
                staged.monthly.generate(month, reuse=False, repair_manifest=original)
                ready = month_folder(staged, month)
                rebuilt = read_report(ready / "manifest.json", preserve_io=True)
                rebuilt_sources = _recorded_source_versions(
                    rebuilt, request.region, current=pinned_sources
                )
                if (
                    staged.monthly.verify(month) != target_bundle.choose(original, request.monthly.selected_policy)["dataset_id"]
                    # 선택하지 않은 정답까지 같은 판본일 때만 원래 명세로 복구할 수 있다.
                    or (target_bundle.is_bundle(original) and any(
                        rebuilt.get(field) != original.get(field)
                        for field in ("feature_id", "target_files", "quality_sha256")
                    ))
                    or rebuilt.get("local_only") != original.get("local_only")
                    or not rebuilt_sources
                    or rebuilt_sources != pinned_sources
                    or request.monthly.matching_sources(month, original)
                    != pinned_sources
                    or month_folder(request, month) != folder
                    or checksum(manifest) != pin
                ):
                    raise ValueError(f"{month} 복구 결과가 원래 학습셋과 다릅니다.")
                for name in ("features.parquet", *target_bundle.names(original), "quality.json"):
                    target = folder / name
                    if not target.exists() or checksum(target) != checksum(
                        ready / name
                    ):
                        (ready / name).replace(target)
            dataset_id = request.monthly.verify(month)
            job.update_step(key, repaired=True)
            return False, dataset_id
        return prior == dataset_id, dataset_id

    return run_stage(job, key, work)


@task(name="월별 학습셋 공유", task_run_name="학습셋 공유 {month}", **IO_TASK)
def share_month(
    job: WorkflowRecord, request: WorkflowRequest, month: str, dataset_id: str
) -> None:
    def work() -> tuple[bool, str]:
        if "elevation" in request.features:
            return False, "대여소 고도 포함 · 로컬 전용"
        if request.unified_revision is not None:
            folder = month_folder(request, month)
            manifest = read_report(folder / "manifest.json", preserve_io=True)
            if dataset_local_only(folder, manifest):
                return False, "공통 학습셋 로컬 전용 · Drive 공유 제외"
        return False, str(request.monthly.publish(month, dataset_id))

    run_stage(job, f"share:{month}", work)


def _legacy_request(record: dict, request: WorkflowRequest) -> bool:
    return (
        request.max_minutes == 60
        and "scoring_version" not in record
        and "max_minutes" not in record["request"]
    )


def _can_resume_publication(
    job: WorkflowRecord, record: dict, *, current_scoring: bool = False
) -> bool:
    # 모델 저장 직후 중단되면 running의 메시지에는 마지막 진행률이 남는다.
    # 실행 ID와 데이터는 checked_model에서, 산출물과 MLflow는 게시 전에 검증한다.
    trained = record["steps"]["train"]
    return record["id"] == job.id and (
        trained["status"] == "running"
        or (current_scoring and trained["status"] == "failed")
        or (
            trained["status"] in {"completed", "reused"}
            and trained.get("message") == job.model_id
        )
    )


def _legacy_publication(job: WorkflowRecord, request: WorkflowRequest) -> bool:
    record = job.read()
    return _legacy_request(record, request) and _can_resume_publication(job, record)


def _verify_model_checksums(run) -> None:
    recorded = run.manifest.get("model_sha256")
    files = getattr(run, "files", None)
    if files is None:
        return
    if recorded is None:
        if run.manifest.get("scoring_version") == FLOW_SCORING_VERSION:
            raise ValueError("저장 모델의 파일 체크섬 기록이 누락되었습니다.")
        return
    if not isinstance(recorded, dict) or set(recorded) != set(files):
        raise ValueError("저장 모델의 파일 체크섬 기록이 올바르지 않습니다.")
    for target, path in files.items():
        if not isinstance(recorded[target], str) or checksum(path) != recorded[target]:
            raise ValueError(f"저장 모델 파일이 변경되었습니다. {path.name}")


def checked_model(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str],
    *, recover_publication: bool = False,
) -> Path:
    folder = request.model_root / job.model_id
    run = read_model_run(folder, "워크플로우")
    training, validation = request.months()
    expected = {
        (
            f"{request.profile}/{month}",
            "training" if month in training else "validation",
        ): digest
        for month, digest in datasets.items()
    }
    actual = {
        (item["name"], item["context"]): item["sha256"]
        for item in run.manifest.get("datasets", [])
    }
    # Legacy requests and bundles only recorded rounds. A new request must have
    # a bundle that records its complete settings before it can reuse or publish it.
    if run.region != request.region:
        raise ValueError("저장 모델과 워크플로우의 지역이 다릅니다.")
    if request.seoul_weight != saved_weight(run.manifest):
        raise ValueError("저장 모델과 워크플로우의 추정 0건 가중치가 다릅니다.")
    if request.unified_revision and target_bundle.policy_for(run.manifest) != request.monthly.selected_policy:
        raise ValueError("저장 모델과 워크플로우의 공통 정답 정책이 다릅니다.")
    if request.region == DAEJEON and (
        manifest_target_basis(run.manifest)
        != daejeon_policy.BASES[request.target_policy]
    ):
        raise ValueError("저장 모델과 워크플로우의 대전 정답 정책이 다릅니다.")
    if run.algorithm != request.algorithm:
        raise ValueError("저장 모델의 알고리즘이 워크플로우 요청과 일치하지 않습니다.")
    version = run.manifest.get("scoring_version")
    legacy_publish = (
        version == "model-c-flow-v1"
        and "max_minutes" not in run.manifest
        and "prediction_intervals" not in run.manifest
        and "training_settings" in run.manifest
        and "selection_metric" in run.manifest
        and _legacy_publication(job, request)
    )
    if (
        ("training_settings" in run.manifest or "scoring_version" in run.manifest)
        and version != FLOW_SCORING_VERSION
        and not legacy_publish
    ):
        raise ValueError(
            "저장 모델의 평가 기준이 다릅니다. 새 워크플로우로 실행하세요."
        )
    if "training_settings" in run.manifest:
        settings_match = (
            run.manifest["training_settings"]
            == request.with_resolved_settings().settings
        )
    else:
        settings_match = request.algorithm == "lightgbm" and request.settings is None
    origin = _workflow_origin(job, request)
    if (
        not settings_match
        or run.manifest.get("best_rounds_by_target") != (origin or {}).get("best_rounds_by_target")
        or request.selection_metric != run.manifest.get("selection_metric", "mae")
        or run.manifest.get("max_minutes", 60) != request.max_minutes
        or run.profile != request.profile
        or run.manifest.get("training_features")
        != request.to_record().get("training_features")
        or (
            "workflow_experiment" in run.manifest
            and run.manifest["workflow_experiment"] != job.experiment_link
        )
        or run.training_months != training
        or run.validation_months != validation
        or run.manifest.get("run_id") != job.model_id
        or run.manifest.get("rounds") != request.rounds
        or actual != expected
        or run.manifest.get("tuning_origin") != origin
    ):
        raise ValueError("저장 모델의 요청 설정 또는 데이터 버전이 일치하지 않습니다.")
    _verify_model_checksums(run)
    ensure_model_publication(
        folder, run.manifest, Path(request.tracking), recover=recover_publication
    )
    return folder


def _workflow_origin(job: WorkflowRecord, request: WorkflowRequest) -> dict | None:
    if request.tuning_trials is None:
        return None
    saved = job.read()["steps"]["tune"]
    origin = saved.get("tuning_origin")
    controls = request.tuning_options or {}
    active = controls.get("early_stopping") is not None
    if (
        (origin or {}).get("best_rounds_by_target") != saved.get("best_rounds_by_target")
        or active != ("best_rounds_by_target" in saved)
        or ((active or controls.get("pruning") is not None) and (
            not origin or origin.get("tuning_options") != request.tuning_options
            or origin.get("training_settings") != saved.get("training_settings")
            or origin.get("trial_number") != saved.get("best_trial")
        ))
    ):
        raise ValueError("워크플로우의 추천 Trial과 최적 반복 수를 확인하세요.")
    if active:
        refit_rounds(
            request.algorithm, request.horizon.targets, saved["training_settings"],
            saved["best_rounds_by_target"], origin,
        )
    return origin


def _can_share_study(origin: dict | None) -> bool:
    # 완료된 로컬 Study도 재개 시 동일성을 확인할 share_digest를 보관한다.
    return bool(origin and origin.get("share_digest") and not origin.get("local_only"))


@task(name="모델 C 학습", cache_policy=NO_CACHE, persist_result=False)
def train_workflow_model(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> None:
    job.boundary()
    folder = request.model_root / job.model_id
    # 구형 요청도 현재 버전으로 학습할 수 있다. 구형 모델만 run_stage가
    # pending·failed를 running으로 바꾸기 전에 원래 기록으로 게시 여부를 검사한다.
    if (
        folder.is_dir()
        and _legacy_request(job.read(), request)
        and read_model_run(folder, "워크플로우").manifest.get("scoring_version")
        != FLOW_SCORING_VERSION
    ):
        checked_model(job, request, datasets)
        return

    def work() -> tuple[bool, str]:
        if folder.exists():
            job.boundary()
            return True, checked_model(job, request, datasets, recover_publication=True).name
        training, _ = request.months()
        drive = Path(request.drive)
        origin = _workflow_origin(job, request)
        source_study = (
            TuningContext(request.region).shared(
                drive, origin["study_uuid"], origin["share_digest"]
            )
            if _can_share_study(origin)
            else None
        )
        spec = job.experiment()
        saved = train_model_c(
            request.dataset_root,
            Path(request.models),
            Selection(
                request.profile,
                training,
                request.start,
                request.end,
                request.max_minutes, request.monthly.selected_policy,
                request.seoul_weight,
            ),
            region=request.region,
            inventory_dir=input_path(drive, INVENTORY_COUNTS)
            if request.region == SEOUL
            else None,
            rental_dir=input_path(drive, RENTAL_COUNTS)
            if request.region == SEOUL
            else None,
            demand_drive=drive,
            rounds=request.rounds,
            settings=request.settings,
            algorithm=request.algorithm,
            selection_metric=request.selection_metric,
            progress=lambda event: job.update_step("train", message=event.message),
            operator=request.operator,
            tracking_dir=Path(request.tracking),
            run_id=job.model_id,
            run_title=spec.title,
            run_description=spec.description,
            resume=True,
            boundary=job.boundary,
            validation_dir=job.path.parent / "validation",
            expected_datasets=datasets,
            training_features=request.training_features,
            workflow_experiment=job.experiment_link,
            require_tracking=True,
            tuning_origin=origin,
            source_study=source_study,
        )
        return False, saved.name

    run_stage(job, "train", work)


@task(name="저장 모델 검증·공유", **IO_TASK)
def validate_and_publish(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> str:
    def work() -> tuple[bool, str]:
        folder = checked_model(job, request, datasets)
        run = read_model_run(folder, "워크플로우")
        report = saved_report(run)
        export = read_run_export(folder)
        if (
            report is None
            or set(report["monthly"]) != set(run.validation_months)
            or not any(report["overall"][name]["samples"] for name in run.files)
            or export["info"]["status"] != "FINISHED"
            or export["info"]["run_id"] != run.manifest.get("mlflow_run_id")
        ):
            raise ValueError(
                "검증 기간의 지표 또는 완료된 MLflow 기록을 확인할 수 없습니다."
            )
        if (
            export["params"].get("region", SEOUL) != request.region
            or report.get("region", SEOUL) != request.region
        ):
            raise ValueError("워크플로우와 검증 기록의 지역이 다릅니다.")
        if export["params"].get("algorithm") != run.algorithm:
            raise ValueError("MLflow와 저장 모델의 알고리즘이 일치하지 않습니다.")
        origin = run.manifest.get("tuning_origin")
        if origin is not None and any(
            export["tags"].get(key) != value
            for key, value in origin_tags(origin).items()
        ):
            raise ValueError(
                "MLflow와 저장 모델의 원본 Study·Trial이 일치하지 않습니다."
            )
        settings = run.manifest.get("training_settings")
        if settings is not None and any(
            export["params"].get(key) != str(value) for key, value in settings.items()
        ):
            raise ValueError("MLflow와 저장 모델의 학습 설정이 일치하지 않습니다.")
        if any(
            export["params"].get(f"best_rounds_by_target/{target}") != str(n)
            for target, n in run.manifest.get("best_rounds_by_target", {}).items()
        ):
            raise ValueError("MLflow와 저장 모델의 최적 반복 수가 다릅니다.")
        if "max_minutes" in run.manifest and (
            export["params"].get("max_minutes") != str(request.max_minutes)
            or export["params"].get("model_count") != str(request.horizon.model_count)
            or report.get("max_minutes") != request.max_minutes
        ):
            raise ValueError("MLflow와 저장 모델의 예측 범위가 일치하지 않습니다.")
        for target, path in run.files.items():
            single = replace(run, files={target: path})
            if run.algorithm == "xgboost":
                restore_xgboost(single, settings["nthread"])
            elif run.algorithm == "catboost":
                restore_catboost(single, settings["thread_count"])
            elif run.algorithm == "random_forest":
                with duckdb.connect() as db:
                    restore_random_forest(db, single, settings["n_jobs"])
            else:
                if load_lightgbm_model(path).feature_name() != list(run.columns):
                    raise ValueError(f"모델 피처가 저장된 정의와 다릅니다. {path.name}")
        # Legacy bundles only recorded MAE; newly generated bundles also pin the selection metric.
        has_selection = "selection_metric" in run.manifest
        if has_selection and (
            export["params"].get("selection_metric") != request.selection_metric
            or report.get("selection_metric") != request.selection_metric
        ):
            raise ValueError("MLflow와 저장된 모델 선택 지표가 다릅니다.")

        verified_points: set[tuple[str, int]] = set()

        def verify_point(key: str, expected: float | None, *, step: int = 0) -> None:
            metric_name = f"validation/{key}"
            verified_points.add((metric_name, step))
            values = [
                p["value"]
                for p in export["metrics"].get(metric_name, ())
                if p["step"] == step
            ]
            if (expected is None and values) or (
                expected is not None
                and (not values or any(value != expected for value in values))
            ):
                raise ValueError(f"MLflow와 저장된 검증 지표가 다릅니다. {key}")

        for target in run.files:
            row = report["overall"][target]
            for metric in (
                (*SELECTION_METRICS, "samples") if has_selection else ("mae",)
            ):
                verify_point(f"{target}/{metric}", row[metric])
        if has_selection:
            stored = read_report(run.artifact_dir / "metrics.json")
            if run.manifest.get("scoring_version") == "model-c-flow-v1" and (
                "max_minutes" in export["params"]
                or "model_count" in export["params"]
                or "max_minutes" in stored
                or not isinstance(stored.get("comparison_context"), dict)
                or stored["comparison_context"].get("scoring_version")
                != "model-c-flow-v1"
            ):
                raise ValueError("구버전 모델과 게시 기록의 평가 기준이 다릅니다.")
            if (
                stored.get("overall") != report["overall"]
                or stored.get("monthly") != report["monthly"]
                or stored.get("pooled_flows") != report.get("pooled_flows")
                or stored.get("target_averages") != report["target_averages"]
                or "selection_score" not in stored
                or stored["selection_score"] != report["selection_score"]
            ):
                raise ValueError("저장된 종합 점수가 타깃별 지표와 일치하지 않습니다.")
            for prefix, step, scores in (
                ("", 0, report["overall"]),
                *(
                    ("monthly/", int(month.replace("-", "")), values)
                    for month, values in report["monthly"].items()
                ),
            ):
                for target, row in scores.items():
                    for metric, value in row.items():
                        verify_point(f"{prefix}{target}/{metric}", value, step=step)
            for metric, value in report.get("pooled_flows", {}).items():
                verify_point(f"pooled_flows/{metric}", value)
            verify_point("score", report["selection_score"])
            for prefix, step, row in (
                ("", 0, report["target_averages"]["overall"]),
                *(
                    ("monthly/", int(month.replace("-", "")), values)
                    for month, values in report["target_averages"]["monthly"].items()
                ),
            ):
                for metric, value in row.items():
                    verify_point(
                        f"{prefix}{request.horizon.mean_metric}/{metric}",
                        value,
                        step=step,
                    )
            for minutes, key in (
                (60, "inventory_comparison"),
                (120, "inventory_comparison_120"),
            ):
                prefix = f"inventory_{minutes}_comparison"
                recorded_in_export = any(
                    name.startswith(f"validation/{prefix}/")
                    for name in export["metrics"]
                )
                comparison = report.get(key)
                if comparison is None:
                    if key in stored or recorded_in_export:
                        raise ValueError(
                            f"저장된 재고 비교 지표를 확인할 수 없습니다. {key}"
                        )
                    continue
                if stored.get(key) != comparison or set(comparison["monthly"]) != set(
                    run.validation_months
                ):
                    raise ValueError(
                        f"저장된 재고 비교 지표가 일치하지 않습니다. {key}"
                    )
                for scope, step, row in (
                    (prefix, 0, comparison["overall"]),
                    *(
                        (f"{prefix}/monthly", int(month.replace("-", "")), values)
                        for month, values in comparison["monthly"].items()
                    ),
                    *(
                        (f"{prefix}/periods/{period}", 0, values)
                        for period, values in comparison["periods"].items()
                    ),
                ):
                    for field in (
                        "samples",
                        "candidate_samples",
                        "observed_samples",
                        "observation_coverage_pct",
                    ):
                        verify_point(f"{scope}/{field}", row.get(field), step=step)
                    for method in (*METHODS, "improvement_pct"):
                        for metric, value in row[method].items():
                            verify_point(f"{scope}/{method}/{metric}", value, step=step)
            for metric_name, points in export["metrics"].items():
                if not metric_name.startswith("validation/"):
                    continue
                for point in points:
                    if (metric_name, point["step"]) not in verified_points:
                        raise ValueError(
                            f"MLflow에 기록된 검증 지표가 저장된 결과에 없습니다. {metric_name}"
                        )
        if "elevation" in request.features or run_local_only(run.manifest):
            return False, str(folder)
        job.begin_publish()
        return False, str(publish_run(folder, Path(request.drive)))

    output = run_stage(job, "validate", work)
    if job.read()["steps"]["train"]["status"] in {"running", "failed"}:
        job.update_step("train", status="reused", message=job.model_id)
    return output


def tune_workflow_settings(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> WorkflowRequest:
    from ai_backend.flows.tuning_pipeline import NoRankedTrials, run_tuning_flow
    from ai_backend.training.tune_model_c import study_summary

    context = TuningContext(request.region)

    study_name = job.id.replace("workflow-", "study-", 1)
    storage = job.path.parent / "studies"
    training, _ = request.months()
    record = job.read()
    saved = record["steps"]["tune"]

    def explore() -> tuple[bool, str]:
        drive = Path(request.drive)
        job.boundary()
        reused = "best_trial" in saved
        if reused:
            if saved["datasets"] != datasets:
                raise ValueError(
                    "이미 선택한 Trial과 월별 데이터 버전이 다릅니다. 새 워크플로우로 실행하세요."
                )
            number = saved["best_trial"]
            pinned = _workflow_origin(job, request)
            if pinned is None and (request.model_root / job.model_id).is_dir():
                # A pre-provenance bundle can finish its original interrupted publish.
                return True, f"{study_name} · Trial {number} 기존 모델 게시 재개"
            report = None
            if _can_share_study(pinned):
                try:
                    report = context.shared(
                        drive, pinned["study_uuid"], pinned["share_digest"]
                    )
                except FileNotFoundError:
                    pass  # The first publish may have failed after checkpointing the selection.
            if report is None:
                report = study_summary(context.local(storage, study_name))
            origin = trial_origin(report, number)
            if (
                (pinned is not None and origin != pinned)
                or origin["study_uuid"] != saved["study_uuid"]
                or origin["study_id"] != saved["study_id"]
                or origin["score"] != saved["score"]
                or origin["training_settings"] != saved["training_settings"]
                or origin.get("best_rounds_by_target") != saved.get("best_rounds_by_target")
            ):
                raise ValueError("선택해 둔 원본 Study·Trial이 변경되었습니다.")
        else:
            experiment_link = job.experiment_link
            try:
                previous = context.local(storage, study_name)
            except FileNotFoundError:
                resume = False
            else:
                resume = True
                # V3 이전 실험의 조회용 ID를 기존 Study의 새 실행 조건으로 주입하지 않는다.
                if (
                    "experiment" not in record
                    and request.training_features is None
                    and "workflow_experiment" not in previous.user_attrs
                ):
                    experiment_link = None
            report = run_tuning_flow(
                request.dataset_root,
                Selection(
                    request.profile,
                    training,
                    request.start,
                    request.end,
                    request.max_minutes, request.monthly.selected_policy,
                    request.seoul_weight,
                ),
                tuning_space_from_config(request.algorithm, request.tuning_space),
                region=request.region,
                storage_dir=storage,
                study_name=study_name,
                resume=resume,
                workflow_job=job,
                training_features=request.training_features,
                workflow_experiment=experiment_link,
                n_trials=request.tuning_trials,
                tuning_options=request.tuning_options,
                selection_metric=request.selection_metric,
                tracking_dir=Path(request.tracking),
                operator=request.operator,
                expected_datasets=datasets,
            )
            job.boundary()
            if report.get("stop_acknowledged"):
                raise WorkflowStopped("Trial 완료 후 중지 승인")
            if not report.get("ranking"):
                raise NoRankedTrials(report)
            number = report["ranking"][0]["trial"]
            origin = trial_origin(report, number)

        context.check(report)
        if request.tuning_options is not None and (
            request.tuning_options != report.get("tuning_options")
            or request.tuning_space != report.get("search_space")
        ):
            raise ValueError("추천 Study와 워크플로우의 튜닝 설정이 다릅니다.")
        if request.seoul_weight != saved_weight(report):
            raise ValueError("추천 Study와 워크플로우의 추정 0건 가중치가 다릅니다.")
        if request.unified_revision and target_bundle.policy_for(report) != request.monthly.selected_policy:
            raise ValueError("추천 Study와 워크플로우의 정답 정책이 다릅니다.")
        if (
            report.get("training_features")
            != request.to_record().get("training_features")
            or report.get("workflow_experiment", job.experiment_link)
            != job.experiment_link
        ):
            raise ValueError(
                "추천 Study와 워크플로우의 학습 피처 또는 실험 그룹이 다릅니다."
            )
        job.boundary()
        # Persist selection *before* Drive I/O; retrying a publish never reruns Optuna.
        job.update_step(
            "tune",
            study_id=origin["study_id"],
            study_uuid=origin["study_uuid"],
            datasets=datasets,
            best_trial=number,
            score=origin["score"],
            training_settings=origin["training_settings"],
            tuning_origin=origin,
            **({"best_rounds_by_target": origin["best_rounds_by_target"]}
               if "best_rounds_by_target" in origin else {}),
        )
        job.boundary()
        if _can_share_study(origin) and not report.get("share_digest"):
            publish_study(drive, report)
        return (
            reused,
            f"{study_name} · Trial {number} · {request.selection_metric.upper()} {origin['score']:.6g}",
        )

    run_stage(job, "tune", explore)
    job.boundary()
    selected = job.read()["steps"]["tune"]["training_settings"]
    return replace(
        request, settings=selected, rounds=selected["rounds"]
    ).with_resolved_settings()


class _UnversionedPublication(WorkflowRequest):
    """새 학습에는 사용할 수 없는 구버전 경로를 게시 검사에만 적용한다."""

    @property
    def profile(self) -> str:
        return unversioned_feature_profile(
            self.features, include_estimated_zeros=self.include_estimated_zeros
        )


def _pending_publication(
    job: WorkflowRecord, request: WorkflowRequest, record: dict
) -> tuple[WorkflowRequest, dict[str, str]] | None:
    if request.region != SEOUL:
        return None
    previous = _UnversionedPublication(**record["request"])
    folder = request.model_root / job.model_id
    if not folder.is_dir():
        return None
    run = read_model_run(folder, "워크플로우")
    if (
        run.profile.endswith(LEGACY_ESTIMATED_SUFFIX)
        or run.manifest.get("target_basis") == LEGACY_ESTIMATED_TARGET_BASIS
    ):
        raise ValueError(LEGACY_NOTICE)
    if previous.profile == request.profile or run.profile == request.profile:
        return None
    steps = record["steps"]
    finished = {"completed", "reused"}
    # 평가 기준 v2는 모델 저장 후 진행 기록만 실패한 경우도 게시 검증을 거친다.
    if run.profile != previous.profile or not _can_resume_publication(
        job,
        record,
        current_scoring=run.manifest.get("scoring_version") == FLOW_SCORING_VERSION,
    ):
        raise ValueError("이전 피처 조합으로 학습을 완료한 기록이 일치하지 않습니다.")

    # 검증 실패 시 원래 품질·학습 완료 기록을 덮어쓰지 않는다.
    datasets = {}
    training, validation = previous.months()
    for month in (*training, *validation):
        step = steps[f"quality:{month}"]
        digest = _checked_dataset_id(previous, month)
        if step["status"] not in finished or step.get("message") != digest:
            raise ValueError(f"{month} 학습셋이 기존 품질 확인 기록과 다릅니다.")
        datasets[month] = digest

    if previous.tuning_trials is not None:
        tune = steps["tune"]
        # 출처 도입 전에는 선택한 Trial과 설정만 저장했다. 양쪽이 모두
        # 구형일 때만 출처 없이 기존 모델의 게시 검증을 이어간다.
        origin = tune.get("tuning_origin")
        if (
            tune["status"] not in finished
            or tune.get("datasets") != datasets
            or origin != run.manifest.get("tuning_origin")
            or (origin is None and "best_trial" not in tune)
            or (origin is not None and not origin)
        ):
            raise ValueError("이전 튜닝 결과를 확인할 수 없습니다.")
        selected = tune["training_settings"]
        previous = replace(
            previous, settings=selected, rounds=selected["rounds"]
        ).with_resolved_settings()
    return previous, datasets


@flow(
    name="모두타 월별 학습",
    persist_result=False,
    validate_parameters=False,
    log_prints=True,
)
@local_job()
def training_workflow(root: str, job_id: str) -> str | None:
    try:
        return run_workflow_steps(WorkflowRecord(Path(root), job_id))
    except WorkflowStopped:
        return None


def run_workflow_steps(job: WorkflowRecord) -> str:
    data = job.read()
    job.update(prefect_runs=[*data["prefect_runs"], str(flow_run.id)])
    request = job.experiment(data).request
    pending = _pending_publication(job, request, data)
    if pending is not None:
        return validate_and_publish(job, *pending)
    if request.settings is None and not (request.model_root / job.model_id).exists():
        # A legacy workflow reaching training for the first time needs a pinned
        # configuration for future retries, just like a newly created workflow.
        request = request.with_resolved_settings()
        job.update(request=request.to_record())
    training, validation = request.months()
    months = (*training, *validation)
    for month in months:
        job.boundary()
        prepare_month(job, request, month)
    datasets = {}
    for month in months:
        job.boundary()
        generate_month(job, request, month)
        job.boundary()
        datasets[month] = verify_month(job, request, month)
        if request.pinned_datasets is not None and request.pinned_datasets.get(month) != datasets[month]:
            raise ValueError(f"{month} 공통 학습셋 판본이 변경됐습니다.")
        job.boundary()
        share_month(job, request, month, datasets[month])
    # 처음 생성한 월도 실제 학습 직전에는 품질표가 있다. 대기 중 달라진 여유량도 갱신한다.
    job.boundary()
    if request.unified_revision is not None:
        report = request.coverage()
        groups = report.automatic if request.training_features is None else request.training_features
        report.check(groups)
        if report.datasets != datasets:
            raise ValueError("품질 확인 이후 공통 학습셋이 변경됐습니다.")
        request = replace(request, training_features=groups, pinned_datasets=datasets)
        job.update(request=request.to_record())
    job.update(resource_summary=resource_summary(request.estimate_input()))
    if request.tuning_trials is not None:
        request = tune_workflow_settings(job, request, datasets)
    job.boundary()
    train_workflow_model(job, request, datasets)
    job.boundary()
    return validate_and_publish(job, request, datasets)


@dataclass(frozen=True)
class WorkflowOutcome:
    output: str | None
    stopped_attempt: int | None = None


class WorkflowFailed(RuntimeError):
    """워크플로우 실패 기록과 함께 이미 수락한 정지 요청도 실행기에 전달한다."""

    def __init__(self, message: str, *, stop_requested: bool):
        super().__init__(message)
        self.stop_requested = stop_requested


def execute_workflow(job: WorkflowRecord) -> str | None:
    return execute_workflow_result(job).output


@local_job()
def execute_workflow_result(job: WorkflowRecord) -> WorkflowOutcome:
    with ExitStack() as stack:
        stack.enter_context(output_lock(job.root / ".workflow.lock"))
        with ExitStack() as startup:
            # 상태 파일이나 학습 중 발생한 파일 오류와 등록 경합을 구분한다.
            try:
                startup.enter_context(registration_lock(job.root))
            except FileExistsError as exc:
                raise StartRegistrationTimeout(str(exc)) from exc
            startup.enter_context(job.state_lock())
            data = job.read()
            entry_id = check_execution_order(job, data["request"].get("region", SEOUL))
            if data["status"] == "completed":
                return WorkflowOutcome(data["output"])
            stack.enter_context(job.execution_lock())
            attempt = data["attempt"] + 1
            job.write(
                {
                    **data,
                    "status": "running",
                    "attempt": attempt,
                    "stop_requested": False,
                    "queue_entry_id": entry_id,
                    "publishing": False,
                    "error": "",
                }
            )
        try:
            if "elevation" not in data["request"]["features"] and use_configured_api():
                output = training_workflow(str(job.root), job.id)
            else:
                with temporary_settings(
                    {PREFECT_API_URL: None, PREFECT_SERVER_EPHEMERAL_ENABLED: True}
                ):
                    output = training_workflow(str(job.root), job.id)
        except WorkflowStopped:
            job.finish_stop()
            return WorkflowOutcome(None, attempt)
        except Exception as exc:
            # 정지를 수락한 직후 복구 불가능한 오류가 나도 다음 실험을 시작하면 안 된다.
            with job.state_lock():
                state = job.read()
                stop_requested = state["status"] == "stopping"
                state.update(
                    status="failed", publishing=False, error=redact_user_home(str(exc)),
                    stop_requested=stop_requested,
                )
                job.write(state)
            raise WorkflowFailed(str(exc), stop_requested=stop_requested) from exc
        if not job.complete(output):
            job.finish_stop()
            return WorkflowOutcome(None, attempt)
        return WorkflowOutcome(output)


def use_configured_api() -> bool:
    value = PREFECT_API_URL.value()
    if not value:
        return False
    address = urlsplit(str(value))
    if address.hostname not in ("localhost", "127.0.0.1", "::1"):
        return True
    port = address.port or (443 if address.scheme == "https" else 80)
    try:
        with create_connection((address.hostname, port), timeout=1.5):
            return True
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    parser.add_argument("--resume")
    parser.add_argument(
        "--enqueue", action="store_true", help="지금 실행하지 않고 로컬 대기열에 등록"
    )
    parser.add_argument("--run-title", help="실험 제목 (기본값은 생성일)")
    parser.add_argument("--run-description", help="실험 설명")
    parser.add_argument("--group-id", help="함께 비교할 실험의 그룹 ID")
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), default=SEOUL)
    parser.add_argument("--drive-root", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--train-months", nargs="+")
    parser.add_argument("--unified-revision", type=int, help="월별 공통 학습셋 판본 번호")
    parser.add_argument("--validation-start")
    parser.add_argument("--validation-end")
    parser.add_argument(
        "--features",
        nargs="*",
        help="월별 학습셋에 넣을 피처 묶음 또는 등록된 custom_ ID",
    )
    parser.add_argument(
        "--training-features",
        nargs="*",
        help="--features 중 학습할 묶음 (생략하면 전체, 값 없이 지정하면 기본 열만)",
    )
    parser.add_argument(
        "--feature-mode",
        choices=FEATURE_MODES,
        help="피처를 하나씩 제외(drop-one), 추가(add-one), 전체 조합(all). --enqueue 없이 미리보기",
    )
    parser.add_argument(
        "--vary-features",
        nargs="+",
        help="조합에서 바꿀 피처. 나머지 학습 피처는 고정 (기본값은 학습 피처 전체)",
    )
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--include-estimated-zeros", action="store_true")
    parser.add_argument("--seoul-weight", type=float, help="서울 T02 추정 구간 학습 가중치 (0.1~1.0)")
    parser.add_argument("--target-policy", choices=("A", "B", "C"))
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--selection-metric", choices=SELECTION_METRICS)
    parser.add_argument(
        "--algorithm", choices=TRAINING_ALGORITHMS, help="학습 알고리즘 (기본 lightgbm)"
    )
    parser.add_argument(
        "--settings", type=Path, help="선택한 알고리즘의 학습 설정 JSON 경로"
    )
    parser.add_argument(
        "--tune-trials", type=int, help="최종 학습 전에 탐색할 공통 설정 수"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--tpe-startup-trials", type=int)
    add_early_stopping_arguments(parser)
    add_pruning_arguments(parser)
    source.add_argument(
        "--tune-space", type=Path, help="튜닝 후보 및 고정값을 담은 JSON"
    )
    parser.add_argument("--max-minutes", type=int, choices=SUPPORTED_HORIZONS)
    args = parser.parse_args()
    if args.unified_revision is not None and args.features is not None:
        parser.error("공통 학습셋에서는 --features 대신 --training-features로 학습 범위를 지정하세요.")
    if args.vary_features and not args.feature_mode:
        parser.error("--vary-features는 --feature-mode와 함께 지정하세요.")
    try:
        if args.resume:
            if (
                any(
                    value is not None
                    for value in (
                        args.algorithm,
                        args.selection_metric,
                        args.settings,
                        args.rounds,
                        args.drive_root,
                        args.dataset_dir,
                        args.models_dir,
                        args.train_months,
                        args.validation_start,
                        args.validation_end,
                        args.features,
                        args.unified_revision,
                        args.training_features,
                        args.feature_mode,
                        args.tune_trials,
                        args.tune_space,
                        args.preset,
                        cli_options(args.preset, args.tpe_startup_trials, args),
                        args.run_title,
                        args.run_description,
                        args.group_id,
                    )
                )
                or args.prepare_missing
                or args.max_minutes is not None
                or args.include_estimated_zeros
                or args.seoul_weight is not None
                or args.target_policy
            ):
                parser.error(
                    "--resume은 저장된 요청을 사용합니다. 변경할 설정은 새 실행에 지정하세요."
                )
            job = WorkflowRecord(
                regional_output(args.workflow_dir.resolve(), args.region), args.resume
            )
            if job.read()["request"].get("region", SEOUL) != args.region:
                raise ValueError("선택 지역과 저장된 워크플로우의 지역이 다릅니다.")
        else:
            if not all(
                (
                    args.drive_root,
                    args.train_months,
                    args.validation_start,
                    args.validation_end,
                )
            ):
                parser.error("Drive 경로, 학습 월과 검증 기간을 입력하세요.")
            operator = Operator.configured()
            request = WorkflowRequest(
                str(args.drive_root.resolve()),
                str((args.dataset_dir or storage_settings.TRAINING_SETS).resolve()),
                str((args.models_dir or DEFAULT_MODELS_DIR).resolve()),
                str(local_tracking_dir().resolve()),
                tuple(args.train_months),
                args.validation_start,
                args.validation_end,
                tuple(args.features or ()),
                args.prepare_missing,
                args.rounds,
                operator.id,
                operator.name,
                region=args.region,
                training_features=args.training_features,
                unified_revision=args.unified_revision,
                include_estimated_zeros=args.include_estimated_zeros,
                seoul_weight=1.0 if args.seoul_weight is None else args.seoul_weight,
                target_policy=args.target_policy,
                max_minutes=args.max_minutes or 60,
                tuning_trials=args.tune_trials,
                tuning_options=cli_options(args.preset, args.tpe_startup_trials, args),
                tuning_space=load_training_settings(args.tune_space)
                if args.tune_space
                else None,
                algorithm=args.algorithm or "lightgbm",
                selection_metric=args.selection_metric or "mae",
                settings=load_training_settings(args.settings)
                if args.settings
                else None,
            )
            if request.tuning_trials is not None:
                controls = resolve_tuning_options(
                    request.algorithm, request.tuning_options, selection_metric=request.selection_metric
                )
                space = controls.space(request.algorithm, request.tuning_space)
                print("실험별 탐색 계획 · " + search_budget(
                    space, request.tuning_trials, request.horizon.model_count
                ))
                if notice := controls.startup_notice("tpe", request.tuning_trials):
                    print(notice)
            metadata = {
                "title": args.run_title or "",
                "description": args.run_description or "",
                "group_id": args.group_id,
            }
            if args.feature_mode:
                plans = plan_feature_experiments(
                    args.workflow_dir,
                    request,
                    mode=args.feature_mode,
                    vary=tuple(args.vary_features) if args.vary_features else None,
                    **metadata,
                )
                print(plan_summary(request, len(plans)))
                for plan in plans:
                    keys = ", ".join(plan.spec.request.training_features or ())
                    print(f"{plan.spec.title} · {keys or '기본 열만'}")
                if args.enqueue:
                    entries = enqueue_feature_experiments(
                        WorkflowQueue(args.workflow_dir, recover_groups=False), plans
                    )
                    print(f"대기열 등록 · 그룹 {entries[0].group_id}")
                    for entry in entries:
                        print(f"{entry.id} · {entry.workflow_id} · {entry.title}")
                else:
                    print(
                        "미리보기만 완료했습니다. 대기열에 등록하려면 --enqueue를 추가하세요."
                    )
                return
            job = create_workflow(args.workflow_dir, request, **metadata)
        print(f"워크플로우 ID · {job.id}", flush=True)
        if args.enqueue:
            queue = WorkflowQueue(args.workflow_dir, recover_groups=False)
            entry = queue.enqueue(job)
            print(f"대기열 등록 · {entry.id} · {entry.title}")
            return
        output = execute_workflow(job)
        if output is None:
            print("안전 정지 완료")
            raise SystemExit(3)
        print(output)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        message = queue_error_message(exc) if args.enqueue else str(exc)
        parser.exit(1, f"워크플로우 오류 · {message}\n")


if __name__ == "__main__":
    main()
