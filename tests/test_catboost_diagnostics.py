import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from ai_backend.local_job import local_job
from ai_backend.training import catboost_checkpoints as diagnostics
from ai_backend.training.catboost_adapter import _run_worker


def test_killing_parent_ends_silent_guarded_worker(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME", str(tmp_path)
    )
    # Replace the native fit with a silent pause after the real worker handshake.
    child_code = """
from ai_backend.training import catboost_worker as w
import os, time
def silent_fit(folder):
    print(os.getpid(), flush=True)
    time.sleep(60)
w.main = silent_fit
w.run_guarded(None)
"""
    parent_code = """
from ai_backend.local_job import local_job
import os, subprocess, sys, time
with local_job():
    worker = subprocess.Popen([sys.executable, '-c', sys.argv[1]], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert 'worker_ready' in worker.stdout.readline()
    worker.stdin.write('1')
    worker.stdin.flush()
    print(os.getpid(), worker.stdout.readline().strip(), flush=True)
    time.sleep(60)
"""
    with subprocess.Popen(
        [sys.executable, "-c", parent_code, child_code],
        stdout=subprocess.PIPE,
        text=True,
    ) as parent:
        try:
            owner_pid, worker_pid = map(int, parent.stdout.readline().split())
            worker = psutil.Process(worker_pid)
            psutil.Process(owner_pid).kill()
            parent.wait(timeout=10)
            worker.wait(timeout=10)
            with local_job():
                pass
        finally:
            if parent.poll() is None:
                parent.kill()


def test_callback_error_keeps_exit_code_and_original_cause(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(
        "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME", str(tmp_path)
    )
    (tmp_path / "training.tsv").write_text("1\t1\n2\t2\n3\t3\n4\t4\n")
    (tmp_path / "columns.cd").write_text("0\tLabel\n1\tNum\n")
    (tmp_path / "request.json").write_text(
        json.dumps(
            {
                "rounds": 3,
                "metadata": {},
                "columns": ["x"],
                "params": {
                    "thread_count": 1,
                    "verbose": False,
                    "allow_writing_files": False,
                },
            }
        )
    )
    exits = []

    def record(event):
        if event["stage"] == "worker_exit":
            exits.append(event["exit_code"])
            raise OSError("diagnostic write failed")

    def cancel(iteration):
        raise ValueError("progress failed")

    with pytest.raises(ValueError, match="progress failed") as failure:
        _run_worker(tmp_path, "rental_0_30", cancel, record)
    assert len(exits) == 1 and isinstance(exits[0], int)
    assert "diagnostic write failed" in failure.value.__notes__[0]


def test_parent_samples_silent_worker_and_keeps_last_phase_on_exit(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(diagnostics, "SAMPLE_SECONDS", 0.02)
    log = tmp_path / "run.jsonl"
    recorder = diagnostics.CatBoostCheckpoints(tmp_path, log)
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"]
    ) as worker:
        try:
            with (
                pytest.raises(RuntimeError, match="pool_start.*run.jsonl"),
                recorder.observe("rental_0_30", 20, 4) as record,
            ):
                record({"stage": "worker_started", "pid": worker.pid})
                record({"stage": "pool_start"})
                deadline = time.monotonic() + 5
                while (
                    '"stage": "sample"' not in log.read_text()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                worker.kill()
                record({"stage": "worker_exit", "exit_code": worker.wait()})
                raise RuntimeError("unexpected termination")
        finally:
            if worker.poll() is None:
                worker.kill()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(
        r["stage"] == "sample" and r["pid"] != os.getpid() and r["worker_rss_bytes"] > 0
        for r in rows
    )
    assert rows[-1]["stage"] == "failed" and rows[-1]["phase"] == "pool_start"
    assert rows[-1]["exit_code"] == worker.returncode != 0
    assert rows[-1]["worker_peak_sample_bytes"] > 0
