"""준비된 로컬 Parquet에서 하나의 회귀 모델만 학습하고 저장한다."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.training.worker_process import run_guarded


def main(folder: Path) -> None:
    import duckdb
    import psutil

    from ai_backend.training.model_artifacts import write_model
    from ai_backend.training.model_c_data import install_encoding
    from ai_backend.training.prediction_horizons import PredictionHorizon
    from ai_backend.training.target_data import TargetData

    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    algorithm = request["algorithm"]
    target = request["target"]
    horizon = PredictionHorizon(request["max_minutes"])
    if target not in horizon.targets:
        raise ValueError(f"지원하지 않는 학습 타깃입니다. {target}")
    options = {}
    if algorithm == "lightgbm":
        from ai_backend.training.lightgbm_adapter import fit_lightgbm_regressor as fit
    elif algorithm == "random_forest":
        from ai_backend.training.random_forest_adapter import (
            fit_random_forest_regressor as fit,
        )
    elif algorithm == "xgboost":
        from ai_backend.training.xgboost_adapter import fit_xgboost_regressor as fit

        options["categories"] = request["categories"]
    else:
        raise ValueError(f"지원하지 않는 워커 알고리즘입니다. {algorithm}")

    rounds = request["rounds"]
    output = sys.stdout
    process = psutil.Process()

    def progress(iteration: int) -> None:
        if iteration == 1 or iteration % 10 == 0 or iteration == rounds:
            print(
                json.dumps(
                    {
                        "stage": "fit",
                        "iteration": iteration,
                        "pid": process.pid,
                        "worker_rss_bytes": process.memory_info().rss,
                    }
                ),
                file=output,
                flush=True,
            )

    with (
        redirect_stdout(sys.stderr),
        duckdb.connect(
            config={
                "threads": request["threads"],
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": request["scratch"],
            }
        ) as db,
    ):
        data = TargetData(
            target_basis=request.get("target_basis", ""),
            seoul_weight=request.get("seoul_weight", 1.0),
            db=db,
            columns=tuple(request["feature_columns"]),
            train_files=request["train_files"],
            training_rows={target: request["rows"]},
            encoding=request["category_values"],
            categorical=request["categorical"],
            horizon=horizon,
        )
        if algorithm != "xgboost":
            install_encoding(db, data.encoding)
        model = fit(data, target, rounds, request["params"], progress, **options)
        write_model(folder / request["filename"], model, target, request)


if __name__ == "__main__":
    run_guarded(Path(sys.argv[1]), main)
