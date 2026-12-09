"""Run one native CatBoost fit. Its Pool and native allocator die with this process."""

import json
import os
import sys
from pathlib import Path
from threading import Thread
from time import sleep

import psutil

from ai_backend.local_job import catboost_worker_lock

CANDIDATE_ERROR_EXIT = 2


def main(folder: Path) -> None:
    from catboost import CatBoostError, CatBoostRegressor, Pool

    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    process = psutil.Process()
    rounds = request["rounds"]

    def event(stage: str, iteration: int = 0, **details) -> None:
        print(
            json.dumps(
                {
                    "stage": stage,
                    "iteration": iteration,
                    "pid": process.pid,
                    "worker_rss_bytes": process.memory_info().rss,
                    **details,
                }
            ),
            flush=True,
        )

    class ProgressCallback:
        def after_iteration(self, info):
            if (
                info.iteration == 1
                or info.iteration % 10 == 0
                or info.iteration == rounds
            ):
                event("fit", info.iteration)
            return True

    event("pool_start")
    pool = Pool(
        str(folder / "training.tsv"),
        column_description=str(folder / "columns.cd"),
        delimiter="\t",
        thread_count=request["params"]["thread_count"],
    )
    pool.set_feature_names(request["columns"])
    event("pool_ready")
    event("fit_start")
    try:
        model = CatBoostRegressor(
            iterations=rounds, metadata=request["metadata"], **request["params"]
        )
        model.fit(pool, callbacks=[ProgressCallback()])
    except CatBoostError as exc:
        event("candidate_error", message=str(exc))
        raise SystemExit(CANDIDATE_ERROR_EXIT) from exc
    model.save_model(str(folder / "model.cbm"), format="cbm")
    event("model_saved")


def run_guarded(folder: Path) -> None:
    # The parent owns the only writer of stdin. Require its acknowledgement
    # *after* locking, so a late-starting orphan cannot begin a native fit.
    with catboost_worker_lock():
        print(json.dumps({"stage": "worker_ready", "iteration": 0}), flush=True)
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


if __name__ == "__main__":
    run_guarded(Path(sys.argv[1]))
