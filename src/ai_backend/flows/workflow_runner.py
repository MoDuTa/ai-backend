"""로컬 대기열을 등록 순서대로 비우며 각 실험을 독립된 Prefect 실행으로 기록한다."""

import argparse
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ai_backend.flows.training_pipeline import WorkflowFailed, execute_workflow
from ai_backend.flows.workflow_queue import (
    InvalidQueueEntry,
    RecoveredOutcome,
    WorkflowQueue,
)
from ai_backend.flows.workflow_state import DEFAULT_WORKFLOWS_DIR
from ai_backend.local_job import local_job
from ai_backend.training.queue_staging import queue_staging
from ai_backend.training.run_history import redact_user_home


@dataclass(frozen=True)
class QueueResult:
    completed: int
    failed: int
    stopped: bool


@local_job()
def run_queue(
    queue: WorkflowQueue,
    *,
    stop_on_error: bool = False,
    progress: Callable[[str], None] | None = None,
) -> QueueResult:
    """로컬 피처 명세만 미리 확인하고 실행권은 매번 한 건씩 얻는다."""
    with queue_staging(queue.planned_features):
        return _drain(queue, stop_on_error, progress)


def _drain(
    queue: WorkflowQueue,
    stop_on_error: bool,
    progress: Callable[[str], None] | None,
) -> QueueResult:
    # PC 실행권을 먼저 얻어야 다른 학습이 실행 중일 때 첫 대기 건을 잃지 않는다.
    # execute_workflow는 동일한 local_job 안에서 재진입할 수 있다.
    completed = failed = 0
    while True:
        try:
            with queue.claim_next(raise_on_invalid=True) as job:
                if job is None:
                    break
                if progress:
                    progress(f"실행 시작 · {job.id}")
                output = execute_workflow(job)
        except RecoveredOutcome as outcome:
            failed += int(outcome.failed)
            halt = outcome.stop_requested or (outcome.failed and stop_on_error)
            if progress:
                progress(redact_user_home(str(outcome)))
            # 실패 집계·중지 판단과 진행 알림이 끝나기 전에 복구 기록을 지우지 않는다.
            queue.acknowledge_recovery(outcome)
            if halt:
                return QueueResult(completed, failed, stopped=outcome.stop_requested)
            continue
        except (InvalidQueueEntry, WorkflowFailed) as exc:
            # 대기열과 워크플로우가 실패를 기록한 뒤에만 다음 실험으로 넘어간다.
            # DB·잠금·상태 저장 오류와 프로세스 종료는 여기서 삼키지 않는다.
            failed += 1
            if progress:
                detail = (
                    str(exc)
                    if isinstance(exc, InvalidQueueEntry)
                    else f"{job.id} · {exc}"
                )
                progress(f"실행 실패 · {redact_user_home(detail)}")
            if isinstance(exc, WorkflowFailed) and exc.stop_requested:
                return QueueResult(completed, failed, stopped=True)
            if stop_on_error:
                break
            continue

        if output is None:
            if progress:
                progress(f"안전 정지 완료 · {job.id}")
            return QueueResult(completed, failed, stopped=True)

        completed += 1
        if progress:
            progress(f"실행 완료 · {job.id} · {output}")

    return QueueResult(completed, failed, stopped=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--stop-on-error",
        action="store_true",
        help="첫 실험 실패 시 나머지를 대기로 유지",
    )
    options.add_argument(
        "--stop-current", action="store_true", help="현재 대기열 실험을 안전 정지"
    )
    args = parser.parse_args()

    try:
        queue = WorkflowQueue(args.workflow_dir)
        if args.stop_current:
            if not queue.request_stop():
                parser.exit(
                    1, "현재 안전 정지를 요청할 수 있는 대기열 실험이 없습니다.\n"
                )
            print("안전 정지 요청 완료 · 현재 작업 경계에서 멈춥니다.")
            return
        result = run_queue(
            queue,
            stop_on_error=args.stop_on_error,
            progress=lambda message: print(message, flush=True),
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"대기열 실행 오류 · {redact_user_home(str(exc))}\n")

    print(f"대기열 종료 · 완료 {result.completed}건 · 실패 {result.failed}건")
    if result.stopped:
        raise SystemExit(3)
    if result.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
