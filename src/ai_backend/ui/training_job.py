"""Admit one dashboard job at a time and retain the latest manual training status."""

import logging
from asyncio import Task
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

from nicegui import background_tasks, run

from ai_backend.training.train_model_c import Progress

logger = logging.getLogger(__name__)
JOB_BUSY_MESSAGE = "학습·튜닝 또는 워크플로우가 진행 중입니다. 완료 후 다시 실행하세요."


@dataclass(frozen=True)
class TrainingStatus:
    label: str
    progress: Progress
    active_stage: str
    running: bool = True


class TrainingJob:
    def __init__(self) -> None:
        self._status: TrainingStatus | None = None
        self._lock = Lock()
        self._task: Task[None] | None = None

    @property
    def occupied(self) -> bool:
        return self._task is not None and not self._task.done()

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
        task = background_tasks.create(work(), name=name, context=context)
        self._task = task
        task.add_done_callback(self._clear_task)
        return task

    def _clear_task(self, task: Task[None]) -> None:
        if self._task is task:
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
