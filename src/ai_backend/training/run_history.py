"""Record Model C runs in local MLflow and exchange them through shared Drive."""

import argparse
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag, Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from sqlalchemy.exc import SQLAlchemyError

from ai_backend.core import settings as storage_settings
from ai_backend.features.data_versions import checksum, dataset_checksum, file_versions
from ai_backend.features.publish_directory import publish_directory
from ai_backend.features.regions import (
    artifact_path,
    artifact_region,
    evaluation_dir,
    shared_artifact_dir,
)
from ai_backend.features.sharing_policy import (
    NOTICE,
    restricted,
    restricted_file,
    run_local_only,
)
from ai_backend.local_job import WorkflowStopped
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.experiment_metadata import experiment_tags
from ai_backend.training.inventory_benchmarks import METHODS
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.training_settings import MODEL_ALGORITHMS

# 이전 평가기는 입력 열이 정확히 일치해야 한다. 선택 학습은 구버전 검색 경로와 분리한다.
SELECTED_FEATURE_MODELS = "v3"
EXPERIMENT = "moduta-model-c"
RUN_TAG = "moduta.run_id"
RUN_TITLE_TAG = "moduta.run_title"
RUN_DESCRIPTION_LIMIT = 500
SOURCE_RUN_TAG = "moduta.source_mlflow_run_id"
MODEL_IDENTITY_TAG = "moduta.model_identity"
OPERATOR_TAG = "moduta.operator_id"
OPERATOR_NAME_TAG = "moduta.operator_name"
CONTEXT_TAG = "mlflow.data.context"
RUN_KIND_TAG = "moduta.run_kind"
FAILURE_STAGE_TAG = "moduta.failure_stage"
FAILURE_SUMMARY_TAG = "moduta.failure_summary"
HISTORY_ERRORS = (OSError, MlflowException, SQLAlchemyError)
USER_HOME = re.compile(
    r"(?i)(?:[a-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+|/(?:home|Users)/)"
    r'[^\\/\'":\[\]\r\n]+'
)


def validate_run_description(run_description: str | None) -> str:
    description = (
        (run_description or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    )
    if len(description) > RUN_DESCRIPTION_LIMIT:
        raise ValueError(f"실행 설명은 {RUN_DESCRIPTION_LIMIT}자 이내로 입력하세요.")
    if "\x00" in description:
        raise ValueError("실행 설명에 널 문자를 사용할 수 없습니다.")
    return description


def redact_user_home(message: str) -> str:
    """Mask a home directory while retaining the file or subfolder named by the error."""
    home = Path(os.path.expanduser("~"))
    if home.is_absolute() and home != home.parent:
        for prefix in {str(home), home.as_posix(), str(home).replace("\\", "\\\\")}:
            message = re.sub(
                re.escape(prefix) + r"(?=$|[\\/\s'\"])",
                "<사용자 홈>",
                message,
                flags=re.IGNORECASE if os.name == "nt" else 0,
            )
    return USER_HOME.sub("<사용자 홈>", message)


@dataclass(frozen=True)
class Operator:
    id: str = ""
    name: str = ""

    @classmethod
    def configured(cls) -> "Operator":
        operator_id = os.environ.get("MODUTA_OPERATOR_ID", "").strip()
        return cls(
            operator_id,
            os.environ.get("MODUTA_OPERATOR_NAME", "").strip() if operator_id else "",
        )

    @classmethod
    def from_manifest(cls, manifest: dict) -> "Operator":
        operator_id = manifest.get("operator_id")
        name = manifest.get("operator_name")
        if not isinstance(operator_id, str) or not operator_id.strip():
            return cls()
        return cls(operator_id.strip(), name.strip() if isinstance(name, str) else "")

    @property
    def label(self) -> str:
        return f"{self.name} ({self.id})" if self.name else self.id or "미기록"


def local_tracking_dir() -> Path:
    return storage_settings.tracking_dir()


def tracking_client(directory: Path) -> MlflowClient:
    # Configure the run client without changing the process-wide MLflow URI.
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return MlflowClient(
        tracking_uri=f"sqlite:///{(directory / 'tracking.db').as_posix()}"
    )


def experiment_id(client: MlflowClient, directory: Path) -> str:
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        try:
            return client.create_experiment(
                EXPERIMENT,
                artifact_location=(directory.resolve() / "artifacts").as_uri(),
            )
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment = client.get_experiment_by_name(EXPERIMENT)
            if experiment is None:
                raise
    return experiment.experiment_id


@dataclass(frozen=True)
class TrainingFailure:
    run_id: str
    mlflow_run_id: str
    failed_at: datetime | None
    stage: str
    summary: str
    title: str


def list_training_failures(
    directory: Path, *, region: str | None = None
) -> list[TrainingFailure]:
    if not (directory / "tracking.db").is_file():
        return []
    client = tracking_client(directory)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    failures = []
    token = None
    kst = timezone(timedelta(hours=9))
    while True:
        page = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"attributes.status = 'FAILED' AND tags.{RUN_KIND_TAG} = 'training'",
            order_by=["attributes.end_time DESC", "attributes.start_time DESC"],
            page_token=token,
        )
        for run in page:
            if region is not None and run.data.params.get("region", "seoul") != region:
                continue
            ended = run.info.end_time
            tags = run.data.tags
            failures.append(
                TrainingFailure(
                    tags.get(RUN_TAG) or run.info.run_name or run.info.run_id,
                    run.info.run_id,
                    datetime.fromtimestamp(ended / 1000, kst)
                    if ended is not None
                    else None,
                    tags.get(FAILURE_STAGE_TAG, ""),
                    redact_user_home(tags.get(FAILURE_SUMMARY_TAG, "")),
                    tags.get(RUN_TITLE_TAG)
                    or datetime.fromtimestamp(run.info.start_time / 1000, kst)
                    .date()
                    .isoformat(),
                )
            )
        token = page.token
        if not token:
            return failures


def dataset_version(
    profile: str,
    month: str,
    paths: tuple[Path, Path],
    root: Path,
    purpose: str,
    *,
    content_paths: tuple[Path, Path] | None = None,
    policy: str | None = None,
) -> DatasetInput:
    # 로컬 스냅샷으로 평가해도 MLflow의 원본 위치는 팀원이 찾을 수 있는 경로를 기록합니다.
    from ai_backend.features import target_bundle
    from ai_backend.features.data_versions import checksum, dataset_id_from_hashes

    actual = content_paths or paths
    extra = []
    if profile.startswith(target_bundle.PREFIX):
        info = target_bundle.choose(json.loads(actual[0].with_name("manifest.json").read_bytes()), policy)
        feature_id, target_id = map(checksum, actual)
        if (info["feature_id"] != feature_id or info["target_sha256"] != target_id
                or actual[1].name != info["target_file"]):
            raise ValueError(f"{month} 공통 피처 또는 선택 정답 체크섬이 다릅니다.")
        identifier = dataset_id_from_hashes(feature_id, target_id)
        extra = [InputTag("moduta." + key, info[key]) for key in
                 ("feature_id", "target_sha256", "selected_policy", "target_policy_version", "target_basis")]
    else:
        identifier = dataset_checksum(actual)
    return DatasetInput(
        Dataset(
            name=f"{profile}/{month}",
            digest=identifier[:32],
            source_type="local",
            source=json.dumps({"uri": paths[0].parent.relative_to(root).as_posix()}),
        ),
        [InputTag(CONTEXT_TAG, purpose), InputTag("moduta.dataset_sha256", identifier), *extra],
    )


def dataset_reference(item: DatasetInput) -> dict[str, str]:
    tags = {tag.key: tag.value for tag in item.tags}
    return {
        "name": item.dataset.name,
        "context": tags[CONTEXT_TAG],
        "sha256": tags["moduta.dataset_sha256"],
        **{k.removeprefix("moduta."): v for k, v in tags.items() if k.startswith("moduta.") and k != "moduta.dataset_sha256"},
    }


@dataclass
class TrackedRun:
    client: MlflowClient
    id: str
    stage: str = "tracking"

    def fail(self, error: BaseException | None = None) -> None:
        if error is not None:
            summary = " ".join(redact_user_home(str(error)).split())[:500]
            summary = summary or type(error).__name__
            with suppress(*HISTORY_ERRORS):
                self.client.log_batch(
                    self.id,
                    tags=[
                        RunTag(FAILURE_STAGE_TAG, self.stage),
                        RunTag(FAILURE_SUMMARY_TAG, summary),
                    ],
                    synchronous=True,
                )
        with suppress(*HISTORY_ERRORS):
            self.client.set_terminated(self.id, status="FAILED")

    def finish(
        self, folder: Path, report: dict, training_rows: dict[str, int],
        *, defer_completion: bool = False,
    ) -> None:
        finished = time.time_ns() // 1_000_000
        duration = (finished - self.client.get_run(self.id).info.start_time) / 1000
        points = [Metric("duration_seconds", duration, finished, 0)]
        points.extend(
            Metric(f"training/{key}/samples", value, finished, 0)
            for key, value in training_rows.items()
        )
        split = (
            "test"
            if report.get("evaluation_kind") == "independent_test"
            else "validation"
        )
        for prefix, step, scores in (
            (split, 0, report["overall"]),
            *(
                (f"{split}/monthly", int(month.replace("-", "")), values)
                for month, values in report["monthly"].items()
            ),
        ):
            points.extend(
                Metric(f"{prefix}/{target}/{key}", value, finished, step)
                for target, row in scores.items()
                for key, value in row.items()
                if value is not None
            )
        if pooled := report.get("pooled_flows"):
            points.extend(
                Metric(f"{split}/pooled_flows/{key}", value, finished, 0)
                for key, value in pooled.items()
                if value is not None
            )
        if (score := report.get("selection_score")) is not None:
            points.append(Metric(f"{split}/score", score, finished, 0))
        if averages := report.get("target_averages"):
            mean_metric = PredictionHorizon(report.get("max_minutes", 60)).mean_metric
            for prefix, step, row in (
                (split, 0, averages["overall"]),
                *(
                    (f"{split}/monthly", int(month.replace("-", "")), values)
                    for month, values in averages["monthly"].items()
                ),
            ):
                points.extend(
                    Metric(f"{prefix}/{mean_metric}/{key}", value, finished, step)
                    for key, value in row.items()
                    if value is not None
                )
        for minutes, key in (
            (60, "inventory_comparison"),
            (120, "inventory_comparison_120"),
        ):
            if not (comparison := report.get(key)):
                continue
            prefix = f"{split}/inventory_{minutes}_comparison"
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
                points.extend(
                    Metric(f"{scope}/{key}", value, finished, step)
                    for key in (
                        "samples",
                        "candidate_samples",
                        "observed_samples",
                        "observation_coverage_pct",
                    )
                    if (value := row.get(key)) is not None
                )
                points.extend(
                    Metric(f"{scope}/{method}/{key}", value, finished, step)
                    for method in (*METHODS, "improvement_pct")
                    for key, value in row[method].items()
                    if value is not None
                )
        # MLflow accepts at most 1,000 metric points per batch.
        for start in range(0, len(points), 1000):
            self.client.log_batch(
                self.id, metrics=points[start : start + 1000], synchronous=True
            )
        self.client.log_artifacts(self.id, str(folder))
        if defer_completion:
            # 게시가 끝나야 확정할 수 있는 명세가 있다. 아직 공유용 완료 기록을 만들지 않는다.
            return
        self.client.set_terminated(self.id, status="FINISHED", end_time=finished)
        write_run_export(self.client, self.id, folder / "run.json")

    def finish_publication(self, folder: Path) -> None:
        """최종 명세를 반영한 뒤 완료된 실행 기록만 원자적으로 노출한다."""
        self.client.log_artifact(self.id, str(folder / "manifest.json"))
        with TemporaryDirectory(
            dir=folder.parent, prefix=".export-", ignore_cleanup_errors=True
        ) as temp:
            staged = Path(temp) / "run.json"
            self.client.set_terminated(self.id, status="FINISHED")
            write_run_export(self.client, self.id, staged)
            staged.replace(folder / "run.json")


@contextmanager
def tracked_run(
    directory: Path,
    run_id: str,
    started: datetime,
    operator: Operator,
    params: dict,
    *,
    model_run_id: str | None = None,
    model_identity: str | None = None,
    run_title: str | None = None,
    run_description: str | None = None,
    experiment: dict | None = None,
) -> Iterator[TrackedRun]:
    client = tracking_client(directory)
    tags = {
        RUN_TAG: run_id,
        RUN_KIND_TAG: "evaluation" if model_run_id else "training",
        **experiment_tags(experiment or {}),
    }
    if model_run_id:
        tags["moduta.model_run_id"] = model_run_id
    if run_title:
        tags[RUN_TITLE_TAG] = run_title
    if run_description:
        # MLflow의 실행 상세 화면에서도 같은 설명을 보여준다.
        tags["mlflow.note.content"] = run_description
    if model_identity:
        tags[MODEL_IDENTITY_TAG] = model_identity
    if operator.id:
        tags.update({OPERATOR_TAG: operator.id, "mlflow.user": operator.id})
        if operator.name:
            tags[OPERATOR_NAME_TAG] = operator.name
    result = client.create_run(
        experiment_id(client, directory),
        start_time=int(started.timestamp() * 1000),
        tags=tags,
        run_name=run_title or run_id,
    )
    run = TrackedRun(client, result.info.run_id)
    try:
        client.log_batch(
            run.id,
            params=[Param(key, str(value)) for key, value in params.items()],
            synchronous=True,
        )
        yield run
    except WorkflowStopped:
        for attempt in range(1, 4):
            try:
                run.client.set_terminated(run.id, status="KILLED")
                break
            except HISTORY_ERRORS:
                logging.getLogger(__name__).warning(
                    "MLflow 중지 기록 실패 · %s · %d/3", run.id, attempt, exc_info=True
                )
                if attempt < 3:
                    time.sleep(0.1 * attempt)
        raise
    except BaseException as exc:
        run.fail(exc)
        raise


def write_run_export(client: MlflowClient, run_id: str, path: Path) -> None:
    """Write the run JSON used by mlflow-export-import, without machine-specific URIs."""
    run = client.get_run(run_id)
    metadata = {
        key: getattr(run.info, key)
        for key in (
            "run_id",
            "experiment_id",
            "user_id",
            "status",
            "start_time",
            "end_time",
            "lifecycle_stage",
            "run_name",
        )
    }
    metadata["artifact_uri"] = "artifacts"
    data = {
        "system": {"export_file_version": "2", "mlflow_version": mlflow.__version__},
        "mlflow": {
            "info": metadata,
            "params": run.data.params,
            "tags": run.data.tags,
            "metrics": {
                key: [
                    {
                        "value": point.value,
                        "step": point.step,
                        "timestamp": point.timestamp,
                    }
                    for point in client.get_metric_history(run_id, key)
                ]
                for key in run.data.metrics
            },
            "inputs": {
                "dataset_inputs": [
                    {
                        "dataset": item.dataset.to_dictionary(),
                        "tags": [
                            {"key": tag.key, "value": tag.value} for tag in item.tags
                        ],
                    }
                    for item in run.inputs.dataset_inputs
                ],
                "model_inputs": [],
            },
            "outputs": {"model_outputs": []},
        },
    }
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def read_run_export(folder: Path) -> dict:
    payload = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    return payload["mlflow"]


def _publication_bundle(
    folder: Path, is_evaluation: bool
) -> tuple[dict, tuple[Path, ...]]:
    artifact_dir = folder / "artifacts" if (folder / "artifacts").is_dir() else folder
    manifest = artifact_dir / "manifest.json"
    names = ["manifest.json", "metrics.json"]
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if run_local_only(info):
        raise ValueError(NOTICE)
    if not is_evaluation:
        models = info["models"]
        horizon = PredictionHorizon(info.get("max_minutes", 60))
        count = horizon.model_count
        if (
            not isinstance(models, dict)
            or len(models) != count
            or ("max_minutes" in info and set(models) != set(horizon.targets))
            or len(set(models.values())) != count
        ):
            raise ValueError(f"공유할 모델 파일 {count}개의 이름이 필요합니다.")
        names.extend(models.values())
    if any(
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or any(char in name for char in "/\\:")
        for name in names
    ):
        raise ValueError("실행 폴더 내부의 산출물 파일명이 필요합니다.")
    if any(restricted_file(Path(name)) for name in names):
        raise ValueError(NOTICE)
    files = tuple(artifact_dir / name for name in names)
    if any(not path.is_file() for path in files):
        raise ValueError("실행에 필요한 모델 또는 검증 결과 파일이 누락됐습니다.")
    return info, files


def shared_manifest_bytes(path: Path, *, expected: dict | None = None) -> bytes:
    """Worker와 게시기가 같은 바이트를 사용한다. 디스크 여유는 로컬 명세에만 둔다."""
    raw = path.read_bytes()
    info = json.loads(raw)
    if expected is not None and info != expected:
        raise ValueError("게시 중 실행 정보가 변경되었습니다.")
    telemetry = info.get("training_telemetry")
    if telemetry is None:
        return raw
    stages = telemetry.get("stages") if isinstance(telemetry, dict) else None
    if not isinstance(stages, list) or not all(isinstance(row, dict) for row in stages):
        raise ValueError("공유할 학습 자원 측정 기록의 형식을 확인하세요.")
    if not any("min_free_bytes" in row for row in stages):
        return raw
    for row in stages:
        row.pop("min_free_bytes", None)
    return json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def artifacts_to_publish(folder: Path, is_evaluation: bool) -> tuple[Path, ...]:
    """Worker 체크섬 대상과 실제 게시 파일에 같은 검사를 적용한다."""
    return _publication_bundle(folder, is_evaluation)[1]


def _verify_experiment(metadata: dict, record: dict, metrics_path: Path) -> None:
    # 기존 V2 및 V3 초기 모델은 그룹 태그가 없다.
    tags = record["tags"]
    if "workflow_experiment" not in metadata and "moduta.group_id" not in tags:
        return
    expected = experiment_tags(metadata)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (
        not expected.get("moduta.group_id")
        or any(tags.get(k) != v for k, v in expected.items())
        or metrics.get("workflow_experiment") != metadata.get("workflow_experiment")
        or metrics.get("training_features") != metadata.get("training_features")
        or (
            "training_features" in metadata
            and metrics.get("feature_columns") != metadata.get("feature_columns")
        )
    ):
        raise ValueError("MLflow와 산출물의 실험 그룹 또는 학습 피처가 다릅니다.")


def publish_run(folder: Path, drive: Path, *, source_study: dict | None = None) -> Path:
    """Copy the completed run to Drive, with its artifacts in one importable folder."""
    if not drive.is_dir():
        raise FileNotFoundError(f"공유 Drive 폴더를 찾을 수 없습니다. {drive}")
    record = read_run_export(folder)
    if restricted(record["params"].get("profile", "")):
        raise ValueError(NOTICE)
    if record["tags"][RUN_TAG] != folder.name or record["info"]["status"] != "FINISHED":
        raise ValueError("게시할 수 있는 완료 실행을 찾지 못했습니다.")
    algorithm = record["params"]["algorithm"]
    if algorithm not in MODEL_ALGORITHMS:
        raise ValueError("지원하지 않는 모델 알고리즘입니다.")
    is_evaluation = record["tags"].get("moduta.run_kind") == "evaluation"
    metadata, files = _publication_bundle(folder, is_evaluation)
    _verify_experiment(
        metadata, record, next(p for p in files if p.name == "metrics.json")
    )
    region = artifact_region(metadata)
    if record["params"].get("region", region) != region:
        raise ValueError("실행 기록과 산출물의 지역이 다릅니다.")
    models = shared_artifact_dir(drive, "models", region)
    horizon = PredictionHorizon(metadata.get("max_minutes", 60))
    if str(record["params"].get("max_minutes", horizon.max_minutes)) != str(
        horizon.max_minutes
    ):
        raise ValueError("실행 기록과 공유 산출물의 예측 시간이 다릅니다.")
    models = horizon.dataset_root(models)
    if is_evaluation:
        model_version = record["tags"]["moduta.model_run_id"]
        if not model_version.startswith("run-") or any(
            c in model_version for c in "/\\:"
        ):
            raise ValueError("원래 모델 실행 ID가 올바르지 않습니다.")
        if identity := record["tags"].get(MODEL_IDENTITY_TAG):
            if not re.fullmatch(r"model-[a-f0-9]{64}", identity):
                raise ValueError("재검증 대상 모델 식별자가 올바르지 않습니다.")
            model_version = identity
        parent = evaluation_dir(models, model_version)
    elif "training_features" in metadata:
        # 명시적으로 필수 입력만 선택한 빈 목록도 포함한다.
        parent = artifact_path(models, SELECTED_FEATURE_MODELS, algorithm)
    else:
        parent = artifact_path(models, algorithm)
    # 원본 Study와 모델은 공유 폴더를 만들기 전에 검사한다. 수동 재게시에도 적용한다.
    if source_study and source_study.get("local_only"):
        raise ValueError(NOTICE)
    output = FileStore(drive).checked(artifact_path(parent, folder.name))
    parent.mkdir(parents=True, exist_ok=True)

    def ensure_study(artifacts: Path, expected: dict) -> None:
        manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError("게시 중 실행 정보가 변경되었습니다.")
        if is_evaluation:
            return
        origin = manifest.get("tuning_origin")
        if origin is not None:
            if not isinstance(origin, dict):
                raise ValueError("모델에 기록된 원본 Study 정보를 확인할 수 없습니다.")
            if artifact_region(origin) != region:
                raise ValueError("학습 모델과 튜닝 Study의 지역이 다릅니다.")
            from ai_backend.training.study_sharing import ensure_origin_study

            ensure_origin_study(drive, origin, source_study, local_run=folder)

    source_run = folder / "run.json"
    manifest_path, *other_files = files
    source_paths = (source_run, *files)
    source_versions = file_versions(source_paths)
    expected_hashes = {
        "run.json": checksum(source_run),
        **{file.name: checksum(file) for file in other_files},
    }
    if file_versions(source_paths) != source_versions:
        raise ValueError("게시 중 원본 산출물이 변경되었습니다.")
    if not is_evaluation:
        from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION

        if (
            "model_sha256" in metadata
            or metadata.get("scoring_version") == FLOW_SCORING_VERSION
        ):
            recorded = metadata.get("model_sha256")
            models_map = metadata.get("models")
            if (
                not isinstance(recorded, dict)
                or not isinstance(models_map, dict)
                or set(recorded) != set(models_map)
                or any(
                    expected_hashes.get(filename) != recorded[target]
                    for target, filename in models_map.items()
                )
            ):
                raise ValueError(
                    "저장 모델 파일의 체크섬이 manifest와 일치하지 않습니다."
                )
    if folder.resolve() == output.resolve():
        ensure_study(output / "artifacts", metadata)
        return output
    # Drive의 임시 폴더에도 개인 PC의 디스크 측정값을 쓰지 않는다.
    manifest_bytes = shared_manifest_bytes(manifest_path, expected=metadata)
    expected_hashes["manifest.json"] = sha256(manifest_bytes).hexdigest()
    with TemporaryDirectory(dir=parent, prefix=".pub-") as temp:
        prepared = Path(temp)
        artifacts = prepared / "artifacts"
        artifacts.mkdir()
        shutil.copyfile(source_run, prepared / "run.json")
        (artifacts / "manifest.json").write_bytes(manifest_bytes)
        for file in other_files:
            shutil.copyfile(file, artifacts / file.name)
        if file_versions(source_paths) != source_versions:
            raise ValueError("게시 중 원본 산출물이 변경되었습니다.")
        if checksum(prepared / "run.json") != expected_hashes["run.json"] or any(
            checksum(artifacts / file.name) != expected_hashes[file.name]
            for file in files
        ):
            raise ValueError("Drive 게시 복사본의 무결성 확인에 실패했습니다.")
        if read_run_export(prepared) != record:
            raise ValueError("게시 중 실행 기록이 변경되었습니다.")
        ensure_study(artifacts, json.loads(manifest_bytes))
        try:
            publish_directory(prepared, output)
        except OSError:
            if not output.is_dir():
                raise
            existing = read_run_export(output)
            if existing != record or not all(
                (destination := output / "artifacts" / path.name).is_file()
                and expected_hashes[path.name] == checksum(destination)
                for path in files
            ):
                raise
    return output


def import_run(folder: Path, directory: Path) -> str:
    """Restore one Drive export into a local MLflow, retaining its original times."""
    data = read_run_export(folder)
    info, tags = data["info"], data["tags"]
    original_id = tags[RUN_TAG]
    if not original_id.startswith(("run-", "eval-")) or not all(
        char.isascii() and (char.isalnum() or char == "-") for char in original_id
    ):
        raise ValueError("모두타 실행 ID가 올바르지 않습니다.")
    source_id = info["run_id"]
    if not isinstance(source_id, str) or not re.fullmatch(r"[0-9a-f]{32}", source_id):
        raise ValueError("원본 MLflow 실행 ID가 올바르지 않습니다.")
    if info["status"] != "FINISHED":
        raise ValueError("완료된 공유 실행만 가져올 수 있습니다.")
    artifacts = folder / "artifacts"
    if not artifacts.is_dir():
        raise ValueError("공유 실행의 artifacts 폴더가 누락됐습니다.")
    is_evaluation = original_id.startswith("eval-")
    metadata, files = _publication_bundle(folder, is_evaluation)
    _verify_experiment(metadata, data, artifacts / "metrics.json")
    versions = file_versions(files)
    required_sizes = {path.name: path.stat().st_size for path in files}
    if not all(required_sizes.values()):
        raise ValueError("아직 동기화되지 않았거나 비어 있는 산출물이 있습니다.")
    for name in ("manifest.json", "metrics.json"):
        document = json.loads((artifacts / name).read_text(encoding="utf-8"))
        id_key = (
            "evaluation_id" if is_evaluation and name == "metrics.json" else "run_id"
        )
        if not isinstance(document, dict) or document.get(id_key) != original_id:
            raise ValueError(f"공유 실행과 산출물의 실행 ID가 다릅니다. {name}")
    required_hashes = {path.name: checksum(path) for path in files}
    if file_versions(files) != versions:
        raise ValueError("공유 산출물이 검사 중에 변경됐습니다. 다시 실행하세요.")

    client = tracking_client(directory)
    experiment = experiment_id(client, directory)

    def complete(run_id: str) -> bool:
        sizes = {
            item.path: item.file_size
            for item in client.list_artifacts(run_id)
            if not item.is_dir
        }
        if any(sizes.get(name) != size for name, size in required_sizes.items()):
            return False
        try:
            uri = client.get_run(run_id).info.artifact_uri
            if uri.startswith("file:"):
                local = Path.from_uri(uri)
                return all(
                    checksum(local / name) == digest
                    for name, digest in required_hashes.items()
                )
            with TemporaryDirectory(prefix="moduta-artifact-check-") as temp:
                return all(
                    checksum(
                        Path(client.download_artifacts(run_id, name, dst_path=temp))
                    )
                    == digest
                    for name, digest in required_hashes.items()
                )
        except FileNotFoundError:
            return False
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                return False
            raise

    with output_lock(directory / ".import.lock"):
        matches = client.search_runs(
            [experiment],
            f"tags.`{RUN_TAG}` = '{original_id}' AND tags.`{SOURCE_RUN_TAG}` = '{source_id}'",
            max_results=1,
        )
        if matches:
            existing = matches[0].info
            if (
                existing.status == "FINISHED"
                and complete(existing.run_id)
                and file_versions(files) == versions
            ):
                return existing.run_id
        run = (
            matches[0]
            if matches
            else client.create_run(
                experiment,
                start_time=info["start_time"],
                tags={**tags, SOURCE_RUN_TAG: source_id},
                run_name=info["run_name"],
            )
        )
        restored = TrackedRun(client, run.info.run_id)
        try:
            client.log_batch(
                restored.id,
                params=[Param(key, value) for key, value in data["params"].items()],
                synchronous=True,
            )
            metrics = [
                Metric(key, row["value"], row["timestamp"], row["step"])
                for key, history in data["metrics"].items()
                for row in history
            ]
            for start in range(0, len(metrics), 1000):
                client.log_batch(
                    restored.id, metrics=metrics[start : start + 1000], synchronous=True
                )
            client.log_inputs(
                restored.id,
                datasets=[
                    DatasetInput(
                        Dataset(**item["dataset"]),
                        [InputTag(**tag) for tag in item["tags"]],
                    )
                    for item in data["inputs"]["dataset_inputs"]
                ],
            )
            client.log_artifacts(restored.id, str(artifacts))
            if not complete(restored.id) or file_versions(files) != versions:
                raise ValueError(
                    "Drive 원본과 로컬 산출물의 내용이 일치하지 않습니다. 다시 실행하세요."
                )
            client.set_terminated(
                restored.id, status=info["status"], end_time=info["end_time"]
            )
        except BaseException:
            restored.fail()
            raise
    return restored.id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish", help="완료된 로컬 실행을 Drive에 게시")
    publish.add_argument("run_dir", type=Path)
    publish.add_argument("--drive-root", required=True, type=Path)
    restore = commands.add_parser("import", help="Drive 실행을 로컬 MLflow로 가져오기")
    restore.add_argument("run_dir", type=Path)
    restore.add_argument("--tracking-dir", type=Path, default=local_tracking_dir())
    args = parser.parse_args()
    try:
        if args.command == "publish":
            print(publish_run(args.run_dir, args.drive_root))
        else:
            print(import_run(args.run_dir, args.tracking_dir))
    except (*HISTORY_ERRORS, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
