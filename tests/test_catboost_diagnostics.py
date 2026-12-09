import json
import os
import subprocess
import sys
import time

import pytest

from ai_backend.training import catboost_checkpoints as diagnostics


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
