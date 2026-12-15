"""Hold the current or most recent dashboard training independently of its page."""

import logging
from asyncio import Task
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

from nicegui import background_tasks, run

from ai_backend.training.train_model_c import Progress

logger = logging.getLogger(__name__)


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

    @property
    def status(self) -> TrainingStatus | None:
        with self._lock:
            return self._status

    @property
    def running(self) -> bool:
        status = self.status
        return status is not None and status.running

    def start(
        self, label: str, train: Callable[[Callable[[Progress], None]], Path]
    ) -> Task[None] | None:
        # Start requests run on the dashboard event loop, without awaiting between checks.
        if self.running:
            return None
        with self._lock:
            self._status = TrainingStatus(
                label, Progress("data", "학습 실행 준비 중"), "data"
            )
        return background_tasks.create(
            run.io_bound(self._execute, train), name="model-c-training"
        )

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
                "error", error, status.progress.fitted, status.progress.fraction
            )
            self._status = replace(status, progress=outcome, running=False)
