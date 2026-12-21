"""Serialize resource-intensive jobs across this user's local dashboards and CLIs."""

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from ai_backend.preprocessing.output_lock import output_lock


class WorkflowStopped(Exception):
    """An explicit cooperative stop at a safe workflow boundary."""


@dataclass
class _Lease:
    pid: int = field(default_factory=os.getpid)
    active: bool = True


_owner: ContextVar[_Lease | None] = ContextVar("moduta_local_job", default=None)


def _lock_folder() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    folder = base / "MoDuTa"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def catboost_worker_lock():
    # 모든 타깃 워커가 이전 버전의 CatBoost와 같은 잠금을 사용한다.
    return output_lock(_lock_folder() / "catboost-worker.lock")


@contextmanager
def local_job() -> Iterator[None]:
    # Only calls descended from this job can re-enter. Other UI sessions and
    # independent thread contexts in the same process still take the OS lock.
    current = _owner.get()
    if current is not None and current.active and current.pid == os.getpid():
        yield
        return

    with ExitStack() as stack:
        try:
            stack.enter_context(output_lock(_lock_folder() / "training-platform.lock"))
            # A killed owner releases the job lock before its native worker exits.
            with catboost_worker_lock():
                pass
        except FileExistsError:
            raise FileExistsError(
                "이 PC에서 학습·튜닝·재검증·데이터 생성 중인 작업이 있습니다. "
                "현재 작업이 끝난 뒤 다시 실행하세요."
            ) from None
        lease = _Lease()
        token = _owner.set(lease)
        try:
            yield
        finally:
            lease.active = False
            _owner.reset(token)
