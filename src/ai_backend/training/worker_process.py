"""학습 타깃 하나에만 유효한 워커 프로세스와 부모 연결을 관리한다."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Thread
from time import sleep

from ai_backend.local_job import catboost_worker_lock

CANDIDATE_ERROR_EXIT = 2


def run_guarded(folder: Path, main: Callable[[Path], None]) -> None:
    # The parent owns the only writer of stdin. Require its acknowledgement
    # *after* locking, so a late-starting orphan cannot begin a native fit.
    with catboost_worker_lock():
        print(
            json.dumps({"stage": "worker_ready", "iteration": 0, "pid": os.getpid()}),
            flush=True,
        )
        fd = sys.stdin.fileno()
        if os.read(fd, 1) != b"1":
            return
        # A blocking CRT read on Windows can also block native libraries
        # inspecting stdin during import. Poll briefly without holding the fd.
        os.set_blocking(fd, False)

        def stop_on_disconnect():
            try:
                while True:
                    try:
                        os.read(fd, 1)
                        break
                    except BlockingIOError:
                        sleep(0.25)
            finally:
                os._exit(1)

        Thread(target=stop_on_disconnect, daemon=True).start()
        main(folder)


def run_worker(
    folder: Path,
    target: str,
    on_iteration: Callable[[int], None],
    on_memory: Callable[[dict], None] | None,
    *,
    algorithm: str = "catboost",
) -> None:
    # Use a fresh interpreter without starting the dashboard or Prefect again.
    # stderr goes to disk so native warnings cannot fill an unread pipe.
    with (
        (folder / "worker.log").open("w+b") as errors,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ai_backend.training.catboost_worker"
                if algorithm == "catboost"
                else "ai_backend.training.target_worker",
                str(folder),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as worker,
    ):
        original_error = None
        candidate_error = None
        try:
            if on_memory:
                on_memory({"stage": "worker_started", "pid": worker.pid})
            for line in worker.stdout:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    # A broken worker protocol must interrupt the study.
                    raise RuntimeError(
                        f"{algorithm} 워커의 진행 메시지를 읽을 수 없습니다."
                    ) from exc
                if event["stage"] == "candidate_error":
                    candidate_error = event["message"]
                if on_memory:
                    on_memory(event)
                if event["stage"] == "worker_ready":
                    worker.stdin.write(b"1")
                    worker.stdin.flush()
                if event["iteration"]:
                    on_iteration(event["iteration"])
            code = worker.wait()
            if (
                algorithm == "catboost"
                and code == CANDIDATE_ERROR_EXIT
                and isinstance(candidate_error, str)
            ):
                from catboost import CatBoostError

                # Restore the native exception handled by Optuna's candidate boundary.
                raise CatBoostError(candidate_error)
            if code:
                errors.seek(max(0, errors.tell() - 4096))
                detail = errors.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"{algorithm} {target} 작업 종료 (코드 {code}). {detail}"
                )
        except BaseException as exc:
            original_error = exc
            raise
        finally:
            if worker.poll() is None:
                # Windows 가상환경에서는 Popen이 실행기일 수 있다. 먼저 실제 워커에 EOF를 보낸다.
                try:
                    worker.stdin.close()
                    worker.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    worker.kill()
            code = worker.wait()
            if on_memory:
                try:
                    on_memory({"stage": "worker_exit", "exit_code": code})
                except Exception as log_error:
                    if original_error is None:
                        raise
                    original_error.add_note(f"종료 코드 {code} 기록 실패: {log_error}")
