"""로컬 대기열을 등록 순서대로 비우며 각 실험을 독립된 Prefect 실행으로 기록한다."""

import argparse
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ai_backend.flows.training_pipeline import WorkflowFailed, execute_workflow
from ai_backend.flows.workflow_queue import (
    InvalidQueueEntry,
    RecoveredOutcome,
    WorkflowQueue,
    queue_error_message,
    request_current_stop,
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
    pending: tuple[int, ...] = field(default=(), compare=False)
    halted: bool = field(default=False, compare=False)
    stop_confirmed: bool = field(default=False, compare=False)

    @property
    def summary(self) -> str:
        if not self.stopped:
            return "실행 종료"
        return "정지 완료" if self.stop_confirmed else "정지 요청 · 종료 미확인"


@local_job()
def run_queue(
    queue: WorkflowQueue,
    *,
    stop_on_error: bool = False,
    progress: Callable[[str], None] | None = None,
    defer_ack: bool = True,
    acknowledge: int | None = None,
    on_group_error: Callable[[str], None] | None = None,
) -> QueueResult:
    """실행 결과를 전달한 뒤 호출자가 queue.acknowledge(result.pending)로 확인한다.

    defer_ack=False는 결과 반환 전 종료 시 통지가 사라져도 되는 경우에만 사용한다.
    """
    if acknowledge is not None:
        outcome = queue.pending_outcome()
        if outcome is None or outcome.entry_id != acknowledge:
            raise ValueError("확인할 대기열 결과 번호가 일치하지 않습니다.")
        queue.acknowledge((acknowledge,))
    with queue_staging(queue.planned_features):
        result = _drain(queue, stop_on_error, progress, on_group_error)
    if not defer_ack:
        queue.acknowledge(result.pending)
    return result


def _drain(
    queue: WorkflowQueue,
    stop_on_error: bool,
    progress: Callable[[str], None] | None,
    on_group_error: Callable[[str], None] | None,
) -> QueueResult:
    # PC 실행권을 먼저 얻어야 다른 학습이 실행 중일 때 첫 대기 건을 잃지 않는다.
    # execute_workflow는 동일한 local_job 안에서 재진입할 수 있다.
    completed = failed = 0
    pending = []
    reported: set[str] = set()

    def report_once(message: str) -> None:
        if on_group_error and message not in reported:
            on_group_error(message)
            reported.add(message)

    while True:
        after = pending[-1] if pending else 0
        try:
            with queue.claim_next(
                raise_on_invalid=True, after=after, stop_on_error=stop_on_error,
                on_group_error=report_once if on_group_error else None,
            ) as job:
                if job is None:
                    return QueueResult(completed, failed, False, tuple(pending))
                if progress:
                    progress(f"실행 시작 · {job.id}")
                output = execute_workflow(job)
        except RecoveredOutcome as outcome:
            pending.append(outcome.entry_id)
            failed += int(outcome.failed)
            if progress:
                progress(redact_user_home(str(outcome)))
            if outcome.stop_requested or (outcome.failed and (outcome.fail_fast or stop_on_error)):
                return QueueResult(
                    completed, failed, outcome.stop_requested, tuple(pending),
                    halted=True, stop_confirmed=outcome.stop_confirmed,
                )
            continue
        except (InvalidQueueEntry, WorkflowFailed):
            # 정상 실패도 다음 실행권 요청에서 영속화한 결과로 한 번만 집계한다.
            if queue.pending_outcome(after) is None:
                raise
            continue

        if output is None:
            if queue.pending_outcome(after) is None:
                raise RuntimeError("대기열의 정지 결과를 확인할 수 없습니다.")
            continue
        completed += 1
        if progress:
            progress(f"실행 완료 · {job.id} · {output}")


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
    parser.add_argument(
        "--acknowledge", type=int, metavar="ID", help="직전 중단 결과 번호를 확인하고 계속 실행"
    )
    args = parser.parse_args()
    if args.stop_current and args.acknowledge is not None:
        parser.error("정지 요청과 결과 확인은 함께 사용할 수 없습니다.")

    try:
        if args.stop_current:
            if not request_current_stop(args.workflow_dir):
                parser.exit(
                    1, "현재 안전 정지를 요청할 수 있는 대기열 실험이 없습니다.\n"
                )
            print("안전 정지 요청 완료 · 현재 작업 경계에서 멈춥니다.")
            return
        queue = WorkflowQueue(args.workflow_dir, recover_groups=False)
        result = run_queue(
            queue,
            stop_on_error=args.stop_on_error,
            progress=lambda message: print(message, flush=True),
            defer_ack=True,
            acknowledge=args.acknowledge,
            on_group_error=lambda message: print(message, flush=True),
        )
        print(f"대기열 {result.summary} · 완료 {result.completed}건 · 실패 {result.failed}건", flush=True)
        # 프로세스는 자신의 종료 코드 전달을 확인할 수 없다. 중단한 항목만
        # 다음 호출이 명시적으로 확인하게 해, 종료 직전 재중단에도 대기 상태를 지킨다.
        if result.halted:
            print(f"이 결과를 확인하고 계속하려면 --acknowledge {result.pending[-1]} 옵션을 추가하세요.", flush=True)
        queue.acknowledge(result.pending[:-1] if result.halted else result.pending)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"대기열 실행 오류 · {queue_error_message(exc)}\n")

    if result.stopped:
        raise SystemExit(3)
    if result.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
