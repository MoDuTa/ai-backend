"""Keep dashboard jobs exclusive, with a separate PPO slot for each region."""

import logging
from asyncio import Task, create_task
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

from nicegui import background_tasks, run

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.training.train_model_c import Progress
from ai_backend.training.tuning_progress import TuningProgress
from ai_backend.ui.rl_runs import RunRequest
from ai_backend.ui.rl_training import PolicyJob

logger = logging.getLogger(__name__)
JOB_BUSY_MESSAGE = "학습·튜닝 또는 워크플로우가 진행 중입니다. 완료 후 다시 실행하세요."


@dataclass(frozen=True)
class TrainingStatus:
    label: str
    progress: Progress
    active_stage: str
    running: bool = True
    region: str = SEOUL


class EvaluationJob:
    """One regional evaluation slot shared across dashboard pages."""

    def __init__(self):
        self.task: Task | None = None
        self.message = ""
        self.label = ""

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, label: str, evaluate: Callable) -> Task | None:
        if self.running:
            return None
        self.label = label
        self.message = "검증을 준비하는 중"

        def progress(message: str):
            self.message = message

        async def execute():
            try:
                result = await run.io_bound(evaluate, progress=progress)
            except Exception:
                self.message = "검증 실패 · 실행 기록 확인 필요"
                raise
            self.message = f"검증 완료 · {result['evaluation_id']}"
            if warning := result.get("record_warning"):
                self.message += f" · 로컬 결과 저장됨 · {warning}"
            else:
                self.message += " · 모델 새로고침으로 결과 확인"
            return result

        self.task = create_task(execute(), name="model-c-evaluation")
        self.task.add_done_callback(self._clear_task)
        return self.task

    def _clear_task(self, task: Task) -> None:
        if self.task is task:
            self.task = None


class TrainingJob:
    def __init__(self) -> None:
        self.evaluations = {area: EvaluationJob() for area in (SEOUL, DAEJEON)}
        self.evaluation = self.evaluations[SEOUL]
        self.policies = {area: PolicyJob() for area in (SEOUL, DAEJEON)}
        self._policy_tasks: dict[str, Task[None]] = {}
        self.workflow_id: str | None = None
        self._status: TrainingStatus | None = None
        self._tuning: TuningProgress | None = None
        self._tuning_token = None
        self._lock = Lock()
        self._task: Task[None] | None = None

    @property
    def tuning(self) -> TuningProgress | None:
        with self._lock:
            return self._tuning

    def tuning_sink(self) -> Callable[[TuningProgress], None]:
        """Called only after start_task admits this dashboard job."""
        token = object()
        with self._lock:
            self._tuning_token = token
            self._tuning = None

        def receive(event: TuningProgress) -> None:
            with self._lock:
                old = self._tuning
                if token is not self._tuning_token:
                    return
                if old and (
                    old.execution_id != event.execution_id
                    or (event.attempt, event.seq) <= (old.attempt, old.seq)
                ):
                    return
                self._tuning = event

        return receive

    @property
    def occupied(self) -> bool:
        return self._exclusive_job_running() or any(
            not task.done() for task in self._policy_tasks.values()
        )

    def _exclusive_job_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _clear_tuning_progress(self) -> None:
        # 새 작업을 허용한 뒤에만 이전 튜닝의 표시와 늦은 콜백을 함께 무효화한다.
        with self._lock:
            self._tuning_token = self._tuning = None

    def can_start_policy(self, region: str) -> bool:
        task = self._policy_tasks.get(region)
        return (
            region in self.policies
            and not self._exclusive_job_running()
            and (task is None or task.done())
        )

    def start_policy(
        self, drive: Path, request: RunRequest, **options
    ) -> Task[None] | None:
        return self.policies[request.region].start(self, drive, request, **options)

    def start_policy_task(
        self, region: str, work: Callable[[], Awaitable[None]]
    ) -> Task[None] | None:
        # 대시보드 이벤트 루프에서 검사와 예약 사이에는 await가 없다.
        if not self.can_start_policy(region):
            return None
        self._clear_tuning_progress()
        task = background_tasks.create(work(), name=f"{region}-rl")
        self._policy_tasks[region] = task

        def clear(finished):
            if self._policy_tasks.get(region) is finished:
                del self._policy_tasks[region]

        task.add_done_callback(clear)
        return task

    def start_task(
        self,
        name: str,
        work: Callable[[], Awaitable[None]],
        *,
        context: AbstractContextManager | None = None,
    ) -> Task[None] | None:
        # Dashboard requests run on the same event loop. There is no await
        # between checking the current task and reserving its replacement.
        if self.occupied:
            return None
        self._clear_tuning_progress()
        task = background_tasks.create(work(), name=name, context=context)
        self._task = task
        task.add_done_callback(self._clear_task)
        return task

    def _clear_task(self, task: Task[None]) -> None:
        if self._task is task:
            self.workflow_id = None
            self._task = None

    @property
    def status(self) -> TrainingStatus | None:
        with self._lock:
            return self._status

    @property
    def running(self) -> bool:
        status = self.status
        return status is not None and status.running

    def start(
        self,
        label: str,
        train: Callable[[Callable[[Progress], None]], Path],
        *,
        region: str = SEOUL,
        max_minutes: int = 60,
    ) -> Task[None] | None:
        task = self.start_task(
            "model-c-training", lambda: run.io_bound(self._execute, train)
        )
        if task is None:
            return None
        with self._lock:
            self._status = TrainingStatus(
                label,
                Progress("data", "학습 실행 준비 중", max_minutes=max_minutes),
                "data",
                region=region,
            )
        return task

    def _execute(self, train: Callable[[Callable[[Progress], None]], Path]) -> None:
        completion: Progress | None = None

        def report(progress: Progress) -> None:
            nonlocal completion
            if progress.stage in {"done", "error"}:
                completion = progress
                return
            with self._lock:
                status = self._status
                assert status is not None
                self._status = replace(
                    status, progress=progress, active_stage=progress.stage
                )

        error = "학습 완료 결과를 받지 못했습니다."
        try:
            train(report)
        except Exception as exc:
            logger.debug("Dashboard training failed", exc_info=True)
            completion = None
            error = str(exc) or "학습 중 오류가 발생했습니다."

        with self._lock:
            status = self._status
            assert status is not None
            outcome = completion or Progress(
                "error",
                error,
                status.progress.fitted,
                status.progress.fraction,
                status.progress.max_minutes,
            )
            self._status = replace(status, progress=outcome, running=False)
