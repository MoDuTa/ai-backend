"""Measure a real Model C Random Forest run without publishing to shared storage."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

import psutil

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.local_job import local_job
from ai_backend.scratch import scratch_root
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.training_settings import (
    load_training_settings,
    resolve_training_settings,
)


@local_job()
def benchmark(dataset_dir: Path, selection: Selection, settings: dict) -> dict:
    """Sample parent and worker RSS at the same instant, including mapped pages."""
    process = psutil.Process()
    start = monotonic()
    stage = "prepare"
    initial = process.memory_info().rss
    peaks = {stage: initial}
    worker_peaks = {}
    combined_peaks = {stage: initial}
    done = Event()

    def sample():
        while not done.is_set():
            key = stage
            parent_rss = process.memory_info().rss
            worker_rss = 0
            # 자식은 학습 직후 종료되므로 프로세스 조회와 RSS 읽기 사이에 사라질 수 있다.
            # Windows 가상환경의 python.exe가 실제 인터프리터를 한 번 더 실행할 수 있다.
            for child in process.children(recursive=True):
                try:
                    worker_rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peaks[key] = max(peaks.get(key, 0), parent_rss)
            worker_peaks[key] = max(worker_peaks.get(key, 0), worker_rss)
            combined_peaks[key] = max(
                combined_peaks.get(key, 0), parent_rss + worker_rss
            )
            done.wait(0.1)

    def progress(event):
        nonlocal stage
        stage = event.stage
        print(
            f"{monotonic() - start:.1f}s {event.message}", file=sys.stderr, flush=True
        )

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        # 실험용 모델과 MLflow DB를 격리한다. 사용자 Drive와 학습 이력에 쓰지 않는다.
        with TemporaryDirectory(prefix="rf-check-", dir=scratch_root()) as tmp:
            root = Path(tmp)
            folder = train_model_c(
                dataset_dir,
                root / "models",
                selection,
                algorithm="random_forest",
                settings=settings,
                tracking_dir=root / "tracking",
                require_tracking=True,
                progress=progress,
            )
            train_seconds = monotonic() - start
            stage = "reload"
            run = read_model_run(folder, "로컬 점검")
            report = saved_report(run)
            if report is None:
                raise ValueError("저장된 검증 지표가 없습니다.")
            checked = evaluate_saved_model(
                run, dataset_dir, selection.validation_start, selection.validation_end
            )
            for target in TARGETS:
                before = report["overall"][target]
                after = checked["overall"][target]
                if before["samples"] != after["samples"] or not before["samples"]:
                    raise ValueError(f"{target} 검증 표본을 확인하세요.")
                for metric in ("mae", "mse", "rmse"):
                    if not math.isclose(
                        before[metric], after[metric], rel_tol=1e-10, abs_tol=1e-10
                    ):
                        raise ValueError(f"{target} 재검증 결과가 다릅니다. {metric}")
            result = {
                "profile": selection.profile,
                "training_months": run.training_months,
                "duckdb_memory_limit": duckdb_memory_limit(),
                "sklearn_version": run.manifest["random_forest_version"],
                "validation_months": run.validation_months,
                "settings": run.manifest["training_settings"],
                "features": len(run.columns),
                "training_rows": run.manifest["training_rows"],
                "validation_rows": {
                    key: checked["overall"][key]["samples"] for key in TARGETS
                },
                "model_bytes": sum(p.stat().st_size for p in run.files.values()),
                "train_validate_save_seconds": round(train_seconds, 2),
                "reload_validate_seconds": round(
                    monotonic() - start - train_seconds, 2
                ),
                "initial_rss_bytes": initial,
                "windows_peak_working_set_bytes": getattr(
                    process.memory_info(), "peak_wset", None
                ),
            }
    finally:
        done.set()
        worker.join()

    # 마지막 표본의 세 최댓값이 모두 반영된 다음에만 보고서에 담는다.
    return {
        **result,
        "sampled_peak_rss_bytes": peaks.copy(),
        "sampled_worker_peak_rss_bytes": worker_peaks.copy(),
        "sampled_combined_peak_rss_bytes": combined_peaks.copy(),
    }


def main() -> None:
    # Windows에서도 측정 직후 임시 SQLite 파일을 정리할 수 있게 한다.
    os.environ["MLFLOW_SQLALCHEMYSTORE_POOLCLASS"] = "NullPool"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--train-months", nargs="+", required=True)
    parser.add_argument("--validation-month", required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--rounds", type=int, help="모델별 트리 수")
    args = parser.parse_args()
    selection = Selection(
        args.profile,
        tuple(args.train_months),
        args.validation_month,
        args.validation_month,
    )
    settings = load_training_settings(args.settings) if args.settings else {}
    settings = resolve_training_settings("random_forest", settings, rounds=args.rounds)
    print(json.dumps(benchmark(args.dataset_dir, selection, settings), indent=2))


if __name__ == "__main__":
    main()
