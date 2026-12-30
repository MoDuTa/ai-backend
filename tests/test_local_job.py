import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import pytest

from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.local_job import catboost_worker_lock, local_job


@pytest.fixture
def isolated_user(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME", str(tmp_path)
    )
    return tmp_path


def test_nested_work_is_allowed_but_another_request_is_rejected(isolated_user):
    with local_job(), ThreadPoolExecutor(max_workers=1) as threads:
        with local_job():
            old_context = copy_context()
        with pytest.raises(FileExistsError, match="이 PC에서"):
            threads.submit(
                build_monthly_dataset, isolated_user, isolated_user, "2024-01", ()
            ).result()
    # A copied context must lose its privilege when the owning workflow returns.
    with local_job(), pytest.raises(FileExistsError, match="이 PC에서"):
        old_context.run(
            lambda: build_monthly_dataset(isolated_user, isolated_user, "2024-01", ())
        )


def test_competing_process_and_abnormal_exit(isolated_user: Path):
    script = """from ai_backend.local_job import local_job
import os, sys
with local_job():
    print('locked', flush=True)
    sys.stdin.read(1)
    os._exit(17)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout.readline().strip() == "locked"
            with pytest.raises(FileExistsError, match="이 PC에서"), local_job():
                pytest.fail("A second process acquired the running job's lease")
        finally:
            # Windows 가상환경에서는 Popen.pid가 잠금을 가진 Python이 아닌
            # 실행기일 수 있다. 잠금 보유자가 정리 코드 없이 종료할 때까지 기다린다.
            try:
                process.communicate("x", timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
        assert process.returncode == 17
    with local_job():
        assert (isolated_user / "MoDuTa" / "training-platform.lock").is_file()


def test_surviving_worker_blocks_new_top_level_job(isolated_user):
    with (
        catboost_worker_lock(),
        pytest.raises(FileExistsError, match="이 PC에서"),
        local_job(),
    ):
        pytest.fail("A new job started before the previous worker exited")
    with local_job():
        pass
