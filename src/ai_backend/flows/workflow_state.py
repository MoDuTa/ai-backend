"""Keep the dashboard's workflow request and stage history in an atomic local record."""

import json
import os
import re
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from uuid import uuid4

from ai_backend.checkpoint_files import windows_access
from ai_backend.core import settings as storage_settings
from ai_backend.features.custom_features import load_custom_features
from ai_backend.features.daejeon_periods import check_training_periods
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.features.regions import DAEJEON, SEOUL, regional_output, training_region
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.flows.queue_stop import record_stop, stop_pending
from ai_backend.local_job import WorkflowStopped
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.feature_selection import training_groups
from ai_backend.training.model_c_data import month_end, validation_months
from ai_backend.training.model_c_metrics import normalize_selection_metric
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.resource_estimate import EstimateInput
from ai_backend.training.run_history import Operator, validate_run_description
from ai_backend.training.seoul_weight import checked_weight
from ai_backend.training.training_settings import (
    resolve_training_settings,
    validate_run_title,
)
from ai_backend.training.tuning_options import resolve_tuning_options

DEFAULT_WORKFLOWS_DIR = storage_settings.WORKFLOWS
JOB_ID = re.compile(r"workflow-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}")
LABELS = {
    "prepare": "정제",
    "dataset": "학습셋 생성",
    "quality": "품질 확인",
    "share": "학습셋 공유",
    "tune": "Optuna 공통 설정 탐색",
    "train": "모델 학습",
    "validate": "저장 결과 검증·공유",
}


def now() -> datetime:
    return datetime.now(timezone(timedelta(hours=9)))


def month_range(start: str, end: str, label: str) -> tuple[str, ...]:
    """양 끝과 자료가 없는 중간 월까지 모두 포함한다."""
    if not all(m and MONTH_PATTERN.fullmatch(m) for m in (start, end)):
        raise ValueError(f"{label} 시작·종료 월을 YYYY-MM 형식으로 선택하세요.")
    if start > end:
        raise ValueError(f"{label} 종료 월은 시작 월 이후로 선택하세요.")
    months = []
    while start <= end:
        months.append(start)
        start = month_end(start).isoformat()[:7]
    return tuple(months)


def workflow_months(
    training: tuple[str, ...], start: str, end: str, region: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """화면의 사전 확인과 CLI·기록 재개가 동일한 기간 규칙을 사용한다."""
    if not training:
        raise ValueError("학습할 월을 한 개 이상 입력하세요.")
    if any(not MONTH_PATTERN.fullmatch(m) for m in (*training, start, end)):
        raise ValueError("학습·검증 월을 YYYY-MM 형식으로 입력하세요.")
    training = tuple(sorted(set(training)))
    available = set(training).union(month_range(start, end, "검증"))
    validation = validation_months(training, start, end, available)
    if region == DAEJEON:
        check_training_periods(training, validation)
    return training, validation


@dataclass(frozen=True)
class WorkflowRequest:
    drive: str
    datasets: str
    models: str
    tracking: str
    training: tuple[str, ...]
    start: str
    end: str
    features: tuple[str, ...]
    prepare_missing: bool
    rounds: int | None = None
    operator_id: str = ""
    operator_name: str = ""
    settings: dict | None = None
    algorithm: str = "lightgbm"
    selection_metric: str = "mae"
    tuning_trials: int | None = None
    tuning_space: dict | None = None
    include_estimated_zeros: bool = False
    max_minutes: int = 60
    region: str = SEOUL
    target_policy: str | None = None
    station_identity: bool | None = None
    # features는 월별 파일의 구성, training_features는 이 실행에만 적용할 부분집합.
    training_features: tuple[str, ...] | None = None
    unified_revision: int | None = None
    pinned_datasets: dict[str, str] | None = None
    unified_profile: str | None = None
    pinned_policy: dict | None = None
    tuning_options: dict | None = None
    seoul_weight: float = 1.0

    def __post_init__(self):
        PredictionHorizon(self.max_minutes)
        training_region(self.region)
        checked_weight(
            self.seoul_weight, estimated=self.region == SEOUL and self.include_estimated_zeros
        )
        if self.tuning_options is not None:
            controls = resolve_tuning_options(
                self.algorithm, self.tuning_options, selection_metric=self.selection_metric
            )
            object.__setattr__(self, "tuning_options", controls.to_dict())
            if self.tuning_trials is None:
                object.__setattr__(self, "tuning_trials", controls.default_trials)
        if self.unified_revision is not None:
            if self.unified_profile is None:
                plan = self.monthly
                object.__setattr__(self, "features", plan.features)
                object.__setattr__(self, "unified_profile", plan.profile)
                if self.region == DAEJEON:
                    object.__setattr__(self, "station_identity", plan.station_identity)
            from ai_backend.training.daejeon_policy import BASES, metadata
            if self.region == DAEJEON:
                if (self.target_policy or "A") not in BASES:
                    raise ValueError("대전 정답 정책 A·B·C 중 하나를 선택하세요.")
                expected = metadata(BASES[self.target_policy or "A"])
            else:
                expected = {"id": "T02", "version": "v2"} if self.include_estimated_zeros else {"id": "T01", "version": "v1"}
            if self.pinned_policy is not None and (
                self.pinned_policy != expected
                or isinstance(self.pinned_policy.get("estimated_weight"), bool)
            ):
                raise ValueError("대기열에 고정한 정답 정책·가중치가 변경됐습니다.")
            object.__setattr__(self, "pinned_policy", expected)
        elif self.pinned_datasets is not None or self.unified_profile is not None or self.pinned_policy is not None:
            raise ValueError("공통 판본을 확인하세요.")
        groups = training_groups(self.training_features, self.region, self.features)
        object.__setattr__(self, "training_features", groups)
        if self.region == DAEJEON:
            if set(self.features) - DAEJEON_LABELS.keys():
                raise ValueError("대전에서 지원하는 학습 피처를 선택하세요.")
            # 새 요청과 재개 요청 모두 정제 방식과 정답 기준을 확인한다.
            if self.target_policy is None:
                object.__setattr__(self, "target_policy", "A")
            if self.unified_revision is None:
                object.__setattr__(self, "station_identity", self.monthly.station_identity)
        elif self.target_policy is not None or self.station_identity:
            raise ValueError("대전 정답 정책은 대전 지역에서만 사용할 수 있습니다.")

    @property
    def model_root(self) -> Path:
        return regional_output(Path(self.models), self.region)

    @property
    def horizon(self):
        return PredictionHorizon(self.max_minutes)

    @property
    def dataset_root(self):
        return self.horizon.dataset_root(Path(self.datasets))

    def to_record(self) -> dict:
        """서울 요청은 지역 구분 이전의 실행기도 읽을 수 있는 형식으로 저장한다."""
        record = asdict(self)
        if self.seoul_weight == 1.0:
            del record["seoul_weight"]
        if self.tuning_options is None:
            del record["tuning_options"]
        for key in ("unified_revision", "pinned_datasets", "unified_profile", "pinned_policy"):
            if record[key] is None:
                del record[key]
        if self.training_features is None:
            del record["training_features"]
        else:
            record["training_features"] = list(self.training_features)
        if self.region == SEOUL:
            for key in ("region", "target_policy", "station_identity"):
                del record[key]
        if self.max_minutes == 60:
            del record["max_minutes"]
        return record

    def with_resolved_settings(self) -> "WorkflowRequest":
        """Pin defaults, including machine-dependent thread count, when the job is created."""
        settings = resolve_training_settings(
            self.algorithm, self.settings, rounds=self.rounds
        )
        return replace(
            self,
            rounds=settings["rounds"],
            settings=settings,
            selection_metric=normalize_selection_metric(self.selection_metric),
        )

    @property
    def monthly(self) -> MonthlyPipeline:
        plan = MonthlyPipeline(
            horizon=self.horizon,
            drive=Path(self.drive),
            datasets=Path(self.datasets),
            features=tuple(self.features),
            region=self.region,
            prepare_missing=self.prepare_missing,
            include_estimated_zeros=self.include_estimated_zeros,
            target_policy=self.target_policy,
            station_identity=self.station_identity,
            unified_revision=self.unified_revision,
        )

        if self.unified_profile is not None and self.unified_profile != plan.profile:
            raise ValueError("저장된 공통 피처 정의 또는 판본이 달라졌습니다.")
        return plan

    @property
    def profile(self) -> str:
        return self.unified_profile or self.monthly.profile

    @property
    def operator(self) -> Operator:
        return Operator(self.operator_id, self.operator_name)

    def estimate_input(self, variants=None) -> EstimateInput:
        training, validation = self.months()
        return EstimateInput(
            self.monthly.output / self.profile,
            self.model_root,
            training,
            validation,
            self.horizon,
            self.algorithm,
            variants or (self.training_features,), self.monthly.selected_policy,
            self.seoul_weight,
        )

    def coverage(self):
        from ai_backend.training.feature_coverage import period_report
        report = period_report(self.monthly.output / self.profile, *self.months(), self.monthly.selected_policy)
        if self.pinned_datasets is not None and self.pinned_datasets != report.datasets:
            raise ValueError("공통 학습셋 판본이 변경됐습니다. 실험을 다시 확인하세요.")
        return report

    def months(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return workflow_months(self.training, self.start, self.end, self.region)


@dataclass(frozen=True)
class ExperimentSpec:
    """한 실행의 식별 정보와 실제 입력을 묶되, 기존 request를 중복 저장하지 않는다."""

    experiment_id: str
    group_id: str
    title: str
    description: str
    request: WorkflowRequest

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", self.group_id
        ):
            raise ValueError("실험 그룹 ID는 영문·숫자로 시작하는 64자 이내 영문·숫자·_·- 조합입니다.")
        if not isinstance(self.title, str) or not isinstance(self.description, str):
            raise TypeError("실험 제목과 설명은 문자열로 입력하세요.")
        object.__setattr__(self, "title", validate_run_title(self.title))
        object.__setattr__(self, "description", validate_run_description(self.description))

    def to_record(self) -> dict:
        return {
            "experiment": {
                "schema_version": 1,
                "experiment_id": self.experiment_id,
                "group_id": self.group_id,
                "title": self.title,
                "description": self.description,
            },
            "request": self.request.to_record(),
        }


@contextmanager
def _short_lock(path: Path, *, wait: bool = True):
    with ExitStack() as stack:
        for attempt in range(101):
            try:
                stack.enter_context(output_lock(path))
                break
            except FileExistsError:
                if not wait or attempt == 100:
                    raise
                sleep(0.02)
        yield


def registration_lock(root: Path, *, wait: bool = True):
    """폴더 공개·등록과 실행 시작을 직렬화한다. 학습 중에는 등록을 허용한다."""
    return _short_lock(root / ".registration.lock", wait=wait)


@dataclass(frozen=True)
class WorkflowRecord:
    root: Path
    id: str

    def __post_init__(self) -> None:
        if not JOB_ID.fullmatch(self.id):
            raise ValueError("워크플로우 ID 형식을 확인하세요.")

    @property
    def path(self) -> Path:
        return self.root / self.id / "workflow.json"

    @property
    def model_id(self) -> str:
        return self.id.replace("workflow-", "run-", 1)

    def read(self) -> dict:
        return json.loads(windows_access(lambda: self.path.read_text(encoding="utf-8")))

    @property
    def experiment_id(self) -> str:
        return self.id.replace("workflow-", "experiment-", 1)

    @property
    def experiment_link(self) -> dict[str, str]:
        spec = self.experiment()
        return {"experiment_id": spec.experiment_id, "group_id": spec.group_id}

    def experiment(self, data: dict | None = None) -> ExperimentSpec:
        """구버전의 단독 실험도 파일을 바꾸지 않고 항상 같은 ID로 조회한다."""
        if data is None:
            data = self.read()
        request = WorkflowRequest(**data["request"])
        if "experiment" not in data:
            return ExperimentSpec(self.experiment_id, self.experiment_id, "", "", request)
        meta = data["experiment"]
        if (
            not isinstance(meta, dict)
            or type(meta.get("schema_version")) is not int
            or meta["schema_version"] != 1
            or meta.get("experiment_id") != self.experiment_id
            or data.get("id") != self.id
        ):
            raise ValueError("실험 명세 버전 또는 실행 ID를 확인하세요.")
        return ExperimentSpec(
            self.experiment_id,
            meta.get("group_id"),
            meta.get("title"),
            meta.get("description"),
            request,
        )

    def write(self, data: dict) -> None:
        # 브라우저가 조회할 때 항상 앞 버전 또는 새 버전 전체를 읽습니다.
        pending = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=".workflow-",
                delete=False,
            ) as stream:
                pending = Path(stream.name)
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            windows_access(lambda: os.replace(pending, self.path))
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    def update(self, **values: object) -> None:
        with self.state_lock():
            self.write({**self.read(), **values})

    def state_lock(self, *, wait=True):
        return _short_lock(self.path.with_suffix(".lock"), wait=wait)

    def execution_lock(self):
        return output_lock(self.path.parent / ".active")

    def active(self) -> bool:
        try:
            with self.execution_lock():
                return False
        except FileExistsError:
            return True

    def read_activity(self) -> tuple[dict, bool] | None:
        record = self.read()
        if record["status"] not in {"running", "stopping"}:
            return record, False
        # Serialize the temporary .active probe with execution startup.
        with ExitStack() as stack:
            try:
                stack.enter_context(self.state_lock(wait=False))
            except FileExistsError:
                # The dashboard will refresh on its next tick.
                return None
            record = self.read()
            active = record["status"] in {"running", "stopping"} and self.active()
            return record, active

    def complete(self, output: str | None) -> bool:
        with self.state_lock():
            data = self.read()
            if stop_pending(self.root, data):
                return False
            self.write(
                {**data, "status": "completed", "publishing": False, "output": output}
            )
            return True

    def request_stop(
        self,
        attempt: int | None = None,
        *,
        expected_entry_id: int | None = None,
    ) -> bool:
        with self.state_lock():
            data = self.read()
            if (
                data["status"] != "running"
                or data.get("publishing")
                or (attempt is not None and data["attempt"] != attempt)
                or not self.active()
                or not record_stop(self.root, data, expected_entry_id)
            ):
                return False
            self.write({**data, "status": "stopping"})
            return True

    def begin_publish(self) -> None:
        with self.state_lock():
            data = self.read()
            if stop_pending(self.root, data):
                raise WorkflowStopped("안전 정지 요청")
            self.write({**data, "publishing": True})

    def stopping(self) -> bool:
        return stop_pending(self.root, self.read())

    def boundary(self) -> None:
        if self.stopping():
            raise WorkflowStopped("안전 정지 요청")

    def finish_stop(self) -> None:
        with self.state_lock():
            data = self.read()
            attempt = data["attempt"]
            for step in data["steps"].values():
                if step["status"] == "running" and step.get("attempt") == attempt:
                    step["status"] = "stopped"
            self.write({**data, "status": "stopped", "publishing": False, "error": ""})

    def update_step(self, key: str, **values: object) -> None:
        with self.state_lock():
            data = self.read()
            step = data["steps"].setdefault(key, {"status": "pending"})
            if values.get("status") == "running" and "attempt" not in values:
                values["attempt"] = data["attempt"]
            step.update(values)
            self.write(data)


def prepare_workflow_request(request: WorkflowRequest) -> WorkflowRequest:
    """한 묶음의 공통 Drive 입력과 실행 설정을 한 번만 확인하고 고정한다."""
    if not Path(request.drive).is_dir():
        raise ValueError("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
    if request.region == SEOUL:
        known = (
            FEATURE_LABELS.keys()
            | load_custom_features(Path(request.drive), request.features).keys()
        )
        if set(request.features) - known:
            raise ValueError("선택한 학습 피처를 확인하세요.")
    if request.tuning_trials is not None:
        if type(request.tuning_trials) is not int or request.tuning_trials < 1:
            raise ValueError("튜닝 Trial 횟수는 1 이상의 정수여야 합니다.")
        if request.settings is not None or request.rounds is not None:
            raise ValueError("튜닝 시 고정값과 반복 횟수는 탐색 공간에 지정하세요.")
        controls = resolve_tuning_options(
            request.algorithm, request.tuning_options, selection_metric=request.selection_metric
        )
        space = controls.space(request.algorithm, request.tuning_space)
        request = replace(
            request, tuning_space=space.to_dict(), tuning_options=controls.to_dict()
        )
    elif request.tuning_space is not None:
        raise ValueError("탐색 공간을 사용하려면 튜닝 Trial 횟수를 지정하세요.")
    training, validation = request.months()
    if request.unified_revision is not None:
        plan = request.monthly
        if request.pinned_datasets is not None or all(plan.folder(m).exists() for m in (*training, *validation)):
            report = request.coverage()
            selected = report.automatic if request.training_features is None else request.training_features
            report.check(selected)
            request = replace(request, training_features=selected, pinned_datasets=report.datasets)
    return replace(
        request.with_resolved_settings(),
        training=training,
        features=tuple(request.features),
    )


@dataclass(frozen=True)
class WorkflowPlan:
    """파일을 만들기 전에 제목과 실행 조건을 검증하고 미리 볼 수 있는 단일 실험."""

    job: WorkflowRecord
    spec: ExperimentSpec
    created: datetime

    @classmethod
    def from_prepared(
        cls,
        root: Path,
        request: WorkflowRequest,
        *,
        title: str = "",
        description: str = "",
        group_id: str | None = None,
    ) -> "WorkflowPlan":
        created = now()
        job = WorkflowRecord(
            regional_output(root.resolve(), request.region),
            f"workflow-{created:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}",
        )
        spec = ExperimentSpec(
            job.experiment_id,
            job.experiment_id if group_id is None else group_id,
            title,
            description,
            request,
        )
        if not spec.title:
            spec = replace(spec, title=created.date().isoformat())
        return cls(job, spec, created)

    def save(self) -> WorkflowRecord:
        job, spec, created = self.job, self.spec, self.created
        request = spec.request
        training, validation = request.months()
        job.path.parent.mkdir(parents=True)
        steps = {
            f"{stage}:{month}": {"status": "pending"}
            for month in (*training, *validation)
            for stage in ("prepare", "dataset", "quality", "share")
        }
        if request.tuning_trials is not None:
            steps["tune"] = {"status": "pending"}
        steps.update({stage: {"status": "pending"} for stage in ("train", "validate")})
        job.write(
            {
                "id": job.id,
                **spec.to_record(),
                "scoring_version": FLOW_SCORING_VERSION,
                "created_at": created.isoformat(timespec="seconds"),
                "attempt": 0,
                "prefect_runs": [],
                "status": "pending",
                "steps": steps,
            }
        )
        return job


def create_workflow(
    root: Path,
    request: WorkflowRequest,
    *,
    title: str = "",
    description: str = "",
    group_id: str | None = None,
) -> WorkflowRecord:
    return WorkflowPlan.from_prepared(
        root,
        prepare_workflow_request(request),
        title=title,
        description=description,
        group_id=group_id,
    ).save()


def list_workflows(root: Path) -> dict[str, str]:
    return {
        path.name: path.name
        for path in sorted(root.glob("workflow-*"), reverse=True)
        if JOB_ID.fullmatch(path.name) and (path / "workflow.json").is_file()
    }
