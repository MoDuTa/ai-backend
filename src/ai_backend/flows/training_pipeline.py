"""Run and resume the local Prefect workflow for the shared Model C pipeline."""

import argparse
import errno
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path, PurePosixPath
from socket import create_connection
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

import duckdb
import pyarrow.parquet as pq
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run, task_run
from prefect.settings import (
    PREFECT_API_URL,
    PREFECT_SERVER_EPHEMERAL_ENABLED,
    temporary_settings,
)

from ai_backend.checkpoint_files import direct_path
from ai_backend.features import local_data
from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.features.data_versions import checksum, dataset_checksum, file_versions
from ai_backend.features.dataset_catalog import unversioned_feature_profile
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.features.monthly_inputs import PRESSURE_RELEASE, find_month_inputs
from ai_backend.features.monthly_quality import read_quality, read_report
from ai_backend.features.profile_versions import (
    GRID_GROUPS,
    LEGACY_ESTIMATED_SUFFIX,
    LEGACY_ESTIMATED_TARGET_BASIS,
    LEGACY_NOTICE,
    WEATHER_POLICY,
)
from ai_backend.features.regions import SEOUL, nationwide_destination
from ai_backend.features.registry import (
    FEATURE_LABELS,
    INVENTORY_COUNTS,
    RECENT_INPUT_GROUPS,
    RECENT_USAGE,
    RENTAL_COUNTS,
    REQUIRED_LABELS,
    SDOT_FEATURE_FILE,
)
from ai_backend.flows.workflow_state import (
    DEFAULT_WORKFLOWS_DIR,
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
    now,
)
from ai_backend.local_job import WorkflowStopped, local_job
from ai_backend.preprocessing.neighbor_usage_nd import nd_metadata
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.recent_usage import build_recent_usage
from ai_backend.preprocessing.rental_10min import (
    csv_streams,
    input_files,
    publish,
    stage_counts,
    write_months,
)
from ai_backend.preprocessing.rental_profile_pf import pf_metadata
from ai_backend.preprocessing.sdot import refresh_foot_traffic
from ai_backend.scratch import scratch_root
from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS
from ai_backend.training.evaluate_model_c import (
    restore_catboost,
    restore_random_forest,
    restore_xgboost,
)
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.inventory_benchmarks import METHODS
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.prediction_horizons import SUPPORTED_HORIZONS
from ai_backend.training.run_history import (
    Operator,
    local_tracking_dir,
    publish_run,
    read_run_export,
    redact_user_home,
)
from ai_backend.training.study_sharing import publish_study, read_shared_study
from ai_backend.training.train_model_c import (
    DEFAULT_MODELS_DIR,
    Selection,
    train_model_c,
)
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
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


def aggregate_rental_month(drive: Path, month: str) -> None:
    first = date.fromisoformat(f"{month}-01")
    before = first - timedelta(days=1)
    root = drive / "raw/bike/seoul/rental_history"
    folders = [root / str(year) for year in sorted({before.year, first.year})]
    paths = input_files([folder for folder in folders if folder.is_dir()])
    # 직전 달 원본이 있는 경우 해당 달 대여분의 반납도 포함합니다.
    previous = before.isoformat()[:7]
    with closing(
        csv_streams(paths, months={previous}, require_months=False)
    ) as streams:
        with_previous = next(streams, None) is not None
    sources = {month, previous} if with_previous else {month}
    january = first if first.month == 1 and with_previous else None
    with TemporaryDirectory(prefix="workflow-rentals-", dir=scratch_root()) as scratch:
        work = Path(scratch)
        versions = file_versions(tuple(paths))
        months = stage_counts(
            paths, work, 250_000, month, month, january=january, source_months=sources
        )
        if month not in months:
            raise ValueError(f"{month} 원본에서 정제할 대여·반납 실적이 없습니다.")
        outputs = write_months(work, months)
        if file_versions(tuple(paths)) != versions:
            raise ValueError("대여·반납 집계 중 원본이 변경됐습니다.")
        publish(outputs, drive / RENTAL_COUNTS, False)


@task(name="월별 원본 정제", task_run_name="정제 {month}", **IO_TASK)
def prepare_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> None:
    drive = Path(request.drive)

    def work() -> tuple[bool, str]:
        rental = drive / RENTAL_COUNTS / f"{month}.parquet"
        sdot = drive / SDOT_FEATURE_FILE.format(month=month)
        created = []
        if not rental.exists() and request.prepare_missing:
            aggregate_rental_month(drive, month)
            created.append("10분 대여·반납")
        if (
            request.prepare_missing
            and set(request.features).intersection(RECENT_INPUT_GROUPS)
            and not (drive / RECENT_USAGE.format(month=month)).exists()
        ):
            build_recent_usage(drive, month)
            created.append("직전 10·30·60분 대여·반납량")
        if "population_sdot" in request.features and refresh_foot_traffic(
            drive, month, sdot.parent.parent, prepare_missing=request.prepare_missing
        ):
            created.append("S-DoT")
        inputs = find_month_inputs(
            drive,
            month,
            custom_keys=request.features,
            check_status=request.include_estimated_zeros,
            horizon=request.horizon,
        )
        missing = {*REQUIRED_LABELS, *request.features} - inputs.files.keys()
        if missing:
            labels = (
                REQUIRED_LABELS
                | FEATURE_LABELS
                | {key: recipe.label for key, recipe in inputs.custom.items()}
            )
            raise ValueError(
                f"{month}에 사용할 입력을 확인하세요. {', '.join(labels.get(key, key) for key in sorted(missing))}"
            )
        if request.include_estimated_zeros and "rental_status" not in inputs.files:
            raise ValueError(inputs.custom_errors["rental_status"])
        return not created, "정제 완료 · " + ", ".join(
            created
        ) if created else "현재 정제 자료 확인"

    run_stage(job, f"prepare:{month}", work)


def month_folder(request: WorkflowRequest, month: str) -> Path:
    folder = request.dataset_root / request.profile / month
    root = Path(request.datasets)
    training, validation = request.months()
    if month not in (*training, *validation) or not all(
        direct_path(root, folder / name)
        for name in (
            "manifest.json",
            "features.parquet",
            "targets.parquet",
            "quality.json",
        )
    ):
        raise ValueError("학습셋 경로에 링크 또는 잘못된 월이 있습니다.")
    return folder


def _recorded_source_versions(
    manifest: dict, target_paths: set[str] | None = None
) -> dict[str, str | None] | None:
    stored = manifest.get("source_versions", [])
    if not isinstance(stored, list):
        return None
    recorded = {}
    for item in stored:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return None
        name = item["path"]
        if (target_paths is None or name not in target_paths) and (
            moved := nationwide_destination(PurePosixPath(name), SEOUL)
        ):
            name = moved.as_posix()
        if name in recorded:
            return None
        recorded[name] = item.get("sha256")
    return recorded


def matching_sources(request: WorkflowRequest, month: str, manifest: dict) -> None:
    if set(GRID_GROUPS).intersection(request.features):
        fallback = manifest.get("weather_fallback")
        if not isinstance(fallback, dict) or fallback.get("policy") != WEATHER_POLICY:
            raise ValueError(
                f"{month} 기존 학습셋의 인접 격자 기준이 다릅니다. 새 폴더에서 다시 생성하세요."
            )
    if (
        "pressure" in request.features
        and manifest.get("pressure_release") != PRESSURE_RELEASE
    ):
        raise ValueError(
            f"{month} 기존 학습셋의 해면기압 기준이 다릅니다. 새 폴더에서 다시 생성하세요."
        )
    if (
        manifest.get("target_basis") == ESTIMATED_TARGET_BASIS
    ) != request.include_estimated_zeros:
        raise ValueError(f"{month} 기존 학습셋의 추정 0건 포함 여부가 요청과 다릅니다.")
    drive = Path(request.drive)
    inputs = find_month_inputs(
        drive,
        month,
        custom_keys=request.features,
        check_status=request.include_estimated_zeros,
        horizon=request.horizon,
    )
    keys = (*REQUIRED_LABELS, *request.features)
    if any(key not in inputs.files for key in keys):
        raise ValueError(f"{month} 학습셋의 입력을 현재 Drive에서 확인할 수 없습니다.")
    if (nd := nd_metadata(request.features, inputs.files)) and manifest.get(
        "neighbor_nd"
    ) != nd:
        raise ValueError(
            f"{month} 기존 학습셋의 N-D 계산 기준이 다릅니다. 새 폴더에서 다시 생성하세요."
        )
    if "usual_pf" in request.features and manifest.get("usual_pf") != pf_metadata(
        inputs.files["usual_pf"], inputs.start
    ):
        raise ValueError(
            f"{month} 기존 학습셋의 P-F 계산 기준이 다릅니다. 새 폴더에서 다시 생성하세요."
        )
    paths = inputs.dataset_source_paths(
        request.features, include_estimated_zeros=request.include_estimated_zeros
    )
    versions = file_versions(paths)
    current = {local_data.source_name(path, drive): checksum(path) for path in paths}
    recorded = _recorded_source_versions(manifest, set(current))
    if (
        recorded is not None
        and file_versions(paths) == versions
        and current == recorded
    ):
        return
    raise ValueError(
        f"{month} 기존 학습셋의 입력 버전을 확인할 수 없습니다. "
        "해당 산출물을 확인하거나 새 학습셋 폴더에서 실행하세요."
    )


@task(name="월별 학습셋 생성", task_run_name="학습셋 {month}", **IO_TASK)
def generate_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> None:
    def work() -> tuple[bool, str]:
        folder = month_folder(request, month)
        if folder.exists():
            matching_sources(
                request, month, read_report(folder / "manifest.json", preserve_io=True)
            )
            return True, "기존 학습셋의 입력 체크섬 일치"
        features, targets = build_monthly_dataset(
            Path(request.drive),
            Path(request.datasets),
            month,
            request.features,
            include_estimated_zeros=request.include_estimated_zeros,
            horizon=request.horizon,
        )
        job.update_step(
            f"dataset:{month}", created_manifest=checksum(folder / "manifest.json")
        )
        return False, f"피처 {features:,}행 · 정답 {targets:,}행"

    run_stage(job, f"dataset:{month}", work)


def _checked_dataset_id(request: WorkflowRequest, month: str) -> str:
    folder = month_folder(request, month)
    manifest = read_report(folder / "manifest.json", preserve_io=True)
    quality = read_quality(folder / "quality.json", preserve_io=True)
    files = (folder / "features.parquet", folder / "targets.parquet")
    if (
        not quality
        or manifest.get("max_minutes", 60) != request.max_minutes
        or (
            request.max_minutes == 120
            and manifest.get("target_columns") != list(request.horizon.target_columns)
        )
        or manifest.get("month") != month
        or set(manifest.get("feature_groups", ())) != set(request.features)
        or not all(path.is_file() for path in files)
    ):
        raise ValueError(f"{month} 학습셋 파일 또는 품질 기록이 불완전합니다. {folder}")
    versions = file_versions(files)
    dataset_id = dataset_checksum(files)
    rows = tuple(pq.read_metadata(path).num_rows for path in files)
    if (
        dataset_id != manifest.get("dataset_id")
        or dataset_id != quality["dataset_id"]
        or rows != (manifest.get("feature_rows"), manifest.get("target_rows"))
        or rows != (quality.get("feature_rows"), quality.get("target_rows"))
        or not all(rows)
        or file_versions(files) != versions
    ):
        raise ValueError(f"{month} 학습셋 체크섬 또는 행 수가 품질 기록과 다릅니다.")
    return dataset_id


@task(name="월별 학습셋 품질 확인", task_run_name="품질 확인 {month}", **IO_TASK)
def verify_month(job: WorkflowRecord, request: WorkflowRequest, month: str) -> str:
    key = f"quality:{month}"
    prior = job.read()["steps"][key].get("message")

    def work() -> tuple[bool, str]:
        folder = month_folder(request, month)
        try:
            dataset_id = _checked_dataset_id(request, month)
        except (ValueError, FileNotFoundError):
            # Only repair a month created here, with its original manifest intact.
            # A finalized model must keep its original publication checks.
            pin = job.read()["steps"][f"dataset:{month}"].get("created_manifest")
            manifest = folder / "manifest.json"
            if (
                not pin
                or (Path(request.models) / job.model_id).exists()
                or month_folder(request, month) != folder
                or checksum(manifest) != pin
            ):
                raise
            job.boundary()
            original = read_report(manifest, preserve_io=True)
            matching_sources(request, month, original)
            with TemporaryDirectory(dir=folder.parent, prefix=".repair-") as tmp:
                staged = replace(request, datasets=tmp)
                build_monthly_dataset(
                    Path(request.drive),
                    Path(tmp),
                    month,
                    request.features,
                    include_estimated_zeros=request.include_estimated_zeros,
                    horizon=request.horizon,
                )
                ready = month_folder(staged, month)
                rebuilt = read_report(ready / "manifest.json", preserve_io=True)
                rebuilt_sources = _recorded_source_versions(rebuilt)
                original_sources = _recorded_source_versions(original)
                if (
                    _checked_dataset_id(staged, month) != original["dataset_id"]
                    or rebuilt.get("local_only") != original.get("local_only")
                    or not rebuilt_sources
                    or not original_sources
                    or rebuilt_sources != original_sources
                    or month_folder(request, month) != folder
                    or checksum(manifest) != pin
                ):
                    raise ValueError(f"{month} 복구 결과가 원래 학습셋과 다릅니다.")
                for name in ("features.parquet", "targets.parquet", "quality.json"):
                    target = folder / name
                    if not target.exists() or checksum(target) != checksum(
                        ready / name
                    ):
                        (ready / name).replace(target)
            dataset_id = _checked_dataset_id(request, month)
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
        published = publish_monthly_dataset(
            month_folder(request, month),
            Path(request.datasets),
            Path(request.drive),
            expected_id=dataset_id,
        )
        return False, str(published)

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
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> Path:
    folder = Path(request.models) / job.model_id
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
    if (
        not settings_match
        or request.selection_metric != run.manifest.get("selection_metric", "mae")
        or run.manifest.get("max_minutes", 60) != request.max_minutes
        or run.profile != request.profile
        or run.training_months != training
        or run.validation_months != validation
        or run.manifest.get("run_id") != job.model_id
        or run.manifest.get("rounds") != request.rounds
        or actual != expected
        or run.manifest.get("tuning_origin") != _workflow_origin(job, request)
    ):
        raise ValueError("저장 모델의 요청 설정 또는 데이터 버전이 일치하지 않습니다.")
    _verify_model_checksums(run)
    return folder


def _workflow_origin(job: WorkflowRecord, request: WorkflowRequest) -> dict | None:
    if request.tuning_trials is None:
        return None
    return job.read()["steps"]["tune"].get("tuning_origin")


@task(name="모델 C 학습", cache_policy=NO_CACHE, persist_result=False)
def train_workflow_model(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> None:
    folder = Path(request.models) / job.model_id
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
            return True, checked_model(job, request, datasets).name
        training, _ = request.months()
        drive = Path(request.drive)
        origin = _workflow_origin(job, request)
        source_study = (
            read_shared_study(drive, origin["study_uuid"], origin["share_digest"])
            if origin and origin.get("share_digest")
            else None
        )
        saved = train_model_c(
            request.dataset_root,
            Path(request.models),
            Selection(
                request.profile,
                training,
                request.start,
                request.end,
                request.max_minutes,
            ),
            inventory_dir=drive / INVENTORY_COUNTS,
            rental_dir=drive / RENTAL_COUNTS,
            rounds=request.rounds,
            settings=request.settings,
            algorithm=request.algorithm,
            selection_metric=request.selection_metric,
            progress=lambda event: job.update_step("train", message=event.message),
            operator=request.operator,
            tracking_dir=Path(request.tracking),
            run_id=job.model_id,
            resume=True,
            boundary=job.boundary,
            validation_dir=job.path.parent / "validation",
            expected_datasets=datasets,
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
        if "elevation" in request.features:
            return False, str(folder)
        job.begin_publish()
        try:
            return False, str(publish_run(folder, Path(request.drive)))
        except BaseException:
            job.update(publishing=False)
            raise

    output = run_stage(job, "validate", work)
    if job.read()["steps"]["train"]["status"] in {"running", "failed"}:
        job.update_step("train", status="reused", message=job.model_id)
    return output


def tune_workflow_settings(
    job: WorkflowRecord, request: WorkflowRequest, datasets: dict[str, str]
) -> WorkflowRequest:
    from ai_backend.flows.tuning_pipeline import run_tuning_flow
    from ai_backend.training.tune_model_c import study_summary
    from ai_backend.training.tuning_storage import load_local_study

    study_name = job.id.replace("workflow-", "study-", 1)
    storage = job.path.parent / "studies"
    training, _ = request.months()
    saved = job.read()["steps"]["tune"]

    def explore() -> tuple[bool, str]:
        drive = Path(request.drive)
        reused = "best_trial" in saved
        if reused:
            if saved["datasets"] != datasets:
                raise ValueError(
                    "이미 선택한 Trial과 월별 데이터 버전이 다릅니다. 새 워크플로우로 실행하세요."
                )
            number = saved["best_trial"]
            pinned = saved.get("tuning_origin")
            if pinned is None and (Path(request.models) / job.model_id).is_dir():
                # A pre-provenance bundle can finish its original interrupted publish.
                return True, f"{study_name} · Trial {number} 기존 모델 게시 재개"
            report = None
            if pinned and pinned.get("share_digest"):
                try:
                    report = read_shared_study(
                        drive, pinned["study_uuid"], pinned["share_digest"]
                    )
                except FileNotFoundError:
                    pass  # The first publish may have failed after checkpointing the selection.
            if report is None:
                report = study_summary(load_local_study(storage, study_name))
            origin = trial_origin(report, number)
            if (
                (pinned is not None and origin != pinned)
                or origin["study_uuid"] != saved["study_uuid"]
                or origin["study_id"] != saved["study_id"]
                or origin["score"] != saved["score"]
                or origin["training_settings"] != saved["training_settings"]
            ):
                raise ValueError("선택해 둔 원본 Study·Trial이 변경되었습니다.")
        else:
            try:
                load_local_study(storage, study_name)
            except FileNotFoundError:
                resume = False
            else:
                resume = True
            report = run_tuning_flow(
                request.dataset_root,
                Selection(
                    request.profile,
                    training,
                    request.start,
                    request.end,
                    request.max_minutes,
                ),
                tuning_space_from_config(request.algorithm, request.tuning_space),
                storage_dir=storage,
                study_name=study_name,
                resume=resume,
                workflow_job=job,
                n_trials=request.tuning_trials,
                selection_metric=request.selection_metric,
                tracking_dir=Path(request.tracking),
                operator=request.operator,
                expected_datasets=datasets,
            )
            job.boundary()
            number = report["ranking"][0]["trial"]
            origin = trial_origin(report, number)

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
        )
        job.boundary()
        if "share_digest" in origin and not report.get("share_digest"):
            publish_study(drive, report)
        return (
            reused,
            f"{study_name} · Trial {number} · {request.selection_metric.upper()} {origin['score']:.6g}",
        )

    run_stage(job, "tune", explore)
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
    previous = _UnversionedPublication(**record["request"])
    folder = Path(request.models) / job.model_id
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
    request = WorkflowRequest(**data["request"])
    pending = _pending_publication(job, request, data)
    if pending is not None:
        return validate_and_publish(job, *pending)
    if request.settings is None and not (Path(request.models) / job.model_id).exists():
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
        job.boundary()
        share_month(job, request, month, datasets[month])
    if request.tuning_trials is not None:
        request = tune_workflow_settings(job, request, datasets)
    job.boundary()
    train_workflow_model(job, request, datasets)
    job.boundary()
    return validate_and_publish(job, request, datasets)


@local_job()
def execute_workflow(job: WorkflowRecord) -> str | None:
    with ExitStack() as stack:
        stack.enter_context(output_lock(job.root / ".workflow.lock"))
        with job.state_lock():
            data = job.read()
            if data["status"] == "completed":
                return data["output"]
            stack.enter_context(job.execution_lock())
            job.write(
                {
                    **data,
                    "status": "running",
                    "attempt": data["attempt"] + 1,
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
            return None
        except Exception as exc:
            job.update(
                status="failed", publishing=False, error=redact_user_home(str(exc))
            )
            raise RuntimeError(str(exc)) from exc
        if not job.complete(output):
            job.finish_stop()
            return None
        return output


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
    parser.add_argument("--drive-root", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--train-months", nargs="+")
    parser.add_argument("--validation-start")
    parser.add_argument("--validation-end")
    parser.add_argument(
        "--features",
        nargs="*",
        help="기본 피처 이름 또는 등록된 custom_ ID",
    )
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--include-estimated-zeros", action="store_true")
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
    parser.add_argument(
        "--tune-space", type=Path, help="튜닝 후보 및 고정값을 담은 JSON"
    )
    parser.add_argument("--max-minutes", type=int, choices=SUPPORTED_HORIZONS)
    args = parser.parse_args()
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
                        args.tune_trials,
                        args.tune_space,
                    )
                )
                or args.prepare_missing
                or args.max_minutes is not None
                or args.include_estimated_zeros
            ):
                parser.error(
                    "--resume은 저장된 요청을 사용합니다. 변경할 설정은 새 실행에 지정하세요."
                )
            job = WorkflowRecord(args.workflow_dir.resolve(), args.resume)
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
            job = create_workflow(
                args.workflow_dir,
                WorkflowRequest(
                    str(args.drive_root.resolve()),
                    str((args.dataset_dir or Path("data/training_sets")).resolve()),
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
                    include_estimated_zeros=args.include_estimated_zeros,
                    max_minutes=args.max_minutes or 60,
                    tuning_trials=args.tune_trials,
                    tuning_space=load_training_settings(args.tune_space)
                    if args.tune_space
                    else None,
                    algorithm=args.algorithm or "lightgbm",
                    selection_metric=args.selection_metric or "mae",
                    settings=load_training_settings(args.settings)
                    if args.settings
                    else None,
                ),
            )
        print(f"워크플로우 ID · {job.id}", flush=True)
        output = execute_workflow(job)
        if output is None:
            print("안전 정지 완료")
            raise SystemExit(3)
        print(output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"워크플로우 오류 · {exc}\n")


if __name__ == "__main__":
    main()
