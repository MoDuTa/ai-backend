"""강화학습 워커의 실제 spawn, 상태 전달 및 비정상 종료를 확인한다."""

import os
from datetime import date
from threading import Event

import pytest

from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
from ai_backend.ui.rl_runs import RunRequest
from ai_backend.ui.rl_worker import TrainingPaused, run_in_process


def _probe(drive, request, report, stop, *, queued_at):
    assert queued_at == 1.0
    assert drive.is_dir() and request.policy == "T"
    report(stage="배차", pid=os.getpid())
    if request.run_id == "crash":
        os._exit(17)
    if request.run_id == "error":
        raise ValueError("입력 파일 누락")
    if request.run_id == "pause":
        assert stop.wait(10)
        report(saved=144)
        raise TrainingPaused


@pytest.mark.parametrize("action", ["done", "pause", "error", "crash"])
def test_spawn_lifecycle(tmp_path, action):
    day = date(2026, 1, 2)
    request = RunRequest(
        action, "T", day, day, 42, 288, region="daejeon", experiment=TRUCK_EXPERIMENT
    )
    stop = Event()
    progress = []

    def report(**patch):
        progress.append(patch)
        if action == "pause" and "pid" in patch:
            stop.set()

    def run():
        run_in_process(_probe, tmp_path, request, report, stop, queued_at=1.0)

    if action == "pause":
        with pytest.raises(TrainingPaused):
            run()
        assert progress[-1] == {"saved": 144}
    elif action in ("error", "crash"):
        with pytest.raises(RuntimeError, match="입력 파일 누락" if action == "error" else "17"):
            run()
    else:
        run()
    assert progress[0]["stage"] == "배차"
    assert progress[0]["pid"] != os.getpid()
