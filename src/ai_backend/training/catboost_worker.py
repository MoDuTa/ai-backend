"""Run one native CatBoost fit. Its Pool and native allocator die with this process."""

import json
import sys
from pathlib import Path

from catboost import CatBoostRegressor, Pool


def main(folder: Path) -> None:
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    rounds = request["rounds"]

    class ProgressCallback:
        def after_iteration(self, info):
            if (
                info.iteration == 1
                or info.iteration % 10 == 0
                or info.iteration == rounds
            ):
                print(info.iteration, flush=True)
            return True

    pool = Pool(
        str(folder / "training.tsv"),
        column_description=str(folder / "columns.cd"),
        delimiter="\t",
        thread_count=request["params"]["thread_count"],
    )
    pool.set_feature_names(request["columns"])
    model = CatBoostRegressor(
        iterations=rounds, metadata=request["metadata"], **request["params"]
    )
    model.fit(pool, callbacks=[ProgressCallback()])
    model.save_model(str(folder / "model.cbm"), format="cbm")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
