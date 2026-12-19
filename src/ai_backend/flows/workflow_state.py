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
from ai_backend.features.custom_features import load_custom_features
from ai_backend.features.dataset_catalog import MONTH_PATTERN, feature_profile
from ai_backend.features.registry import FEATURE_LABELS
from ai_backend.local_job import WorkflowStopped
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.model_c_data import month_end, validation_months
from ai_backend.training.model_c_metrics import normalize_selection_metric
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import Operator
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.training.tuning_space import tuning_space_from_config

DEFAULT_WORKFLOWS_DIR = Path("data/workflows")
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

    def __post_init__(self):
        # 지원 종료된 예측 시간은 워크플로우를 만들거나 불러올 때 차단한다.
        PredictionHorizon(self.max_minutes)

    @property
    def horizon(self):
        return PredictionHorizon(self.max_minutes)

    @property
    def dataset_root(self):
        return self.horizon.dataset_root(Path(self.datasets))

    def to_record(self) -> dict:
        """기본 60분 요청은 예측 시간 필드가 없는 이전 버전에서도 읽을 수 있게 저장한다."""
        record = asdict(self)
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
    def profile(self) -> str:
        return feature_profile(
            self.features, include_estimated_zeros=self.include_estimated_zeros
        )

    @property
    def operator(self) -> Operator:
        return Operator(self.operator_id, self.operator_name)

    def months(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if not self.training:
            raise ValueError("학습할 월을 한 개 이상 입력하세요.")
        if any(
            not MONTH_PATTERN.fullmatch(month)
            for month in (*self.training, self.start, self.end)
        ):
            raise ValueError("학습·검증 월을 YYYY-MM 형식으로 입력하세요.")
        training = tuple(sorted(set(self.training)))
        available = set(training)
        current = self.start
        while current <= self.end:
            available.add(current)
            current = month_end(current).isoformat()[:7]
        return training, validation_months(training, self.start, self.end, available)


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

    @contextmanager
    def state_lock(self, *, wait=True):
        with ExitStack() as stack:
            for attempt in range(101):
                try:
                    stack.enter_context(output_lock(self.path.with_suffix(".lock")))
                    break
                except FileExistsError:
                    if not wait or attempt == 100:
                        raise
                    sleep(0.02)
            yield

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
            if data["status"] == "stopping":
                return False
            self.write(
                {**data, "status": "completed", "publishing": False, "output": output}
            )
            return True

    def request_stop(self, attempt: int | None = None) -> bool:
        with self.state_lock():
            data = self.read()
            if (
                data["status"] != "running"
                or data.get("publishing")
                or (attempt is not None and data["attempt"] != attempt)
                or not self.active()
            ):
                return False
            self.write({**data, "status": "stopping"})
            return True

    def begin_publish(self) -> None:
        with self.state_lock():
            data = self.read()
            if data["status"] == "stopping":
                raise WorkflowStopped("안전 정지 요청")
            self.write({**data, "publishing": True})

    def stopping(self) -> bool:
        return self.read()["status"] == "stopping"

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


def create_workflow(root: Path, request: WorkflowRequest) -> WorkflowRecord:
    if not Path(request.drive).is_dir():
        raise ValueError("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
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
        space = tuning_space_from_config(request.algorithm, request.tuning_space)
        request = replace(request, tuning_space=space.to_dict())
    elif request.tuning_space is not None:
        raise ValueError("탐색 공간을 사용하려면 튜닝 Trial 횟수를 지정하세요.")
    request = request.with_resolved_settings()
    training, validation = request.months()
    created = now()
    job = WorkflowRecord(
        root.resolve(), f"workflow-{created:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    )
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
            "request": request.to_record(),
            "scoring_version": FLOW_SCORING_VERSION,
            "created_at": created.isoformat(timespec="seconds"),
            "attempt": 0,
            "prefect_runs": [],
            "status": "pending",
            "steps": steps,
        }
    )
    return job


def list_workflows(root: Path) -> dict[str, str]:
    return {
        path.name: path.name
        for path in sorted(root.glob("workflow-*"), reverse=True)
        if JOB_ID.fullmatch(path.name) and (path / "workflow.json").is_file()
    }
