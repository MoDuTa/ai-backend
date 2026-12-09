"""Run one native CatBoost fit. Its Pool and native allocator die with this process."""

import json
import sys
from pathlib import Path

import psutil
from catboost import CatBoostRegressor, Pool


def main(folder: Path) -> None:
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    process = psutil.Process()
    rounds = request["rounds"]

    def event(stage: str, iteration: int = 0) -> None:
        print(
            json.dumps(
                {
                    "stage": stage,
                    "iteration": iteration,
                    "pid": process.pid,
                    "worker_rss_bytes": process.memory_info().rss,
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
    model = CatBoostRegressor(
        iterations=rounds, metadata=request["metadata"], **request["params"]
    )
    event("fit_start")
    model.fit(pool, callbacks=[ProgressCallback()])
    model.save_model(str(folder / "model.cbm"), format="cbm")
    event("model_saved")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
