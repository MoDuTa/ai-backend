"""서울 한 달을 로컬에 생성하며 단계별 시간과 프로세스 RSS를 측정한다."""

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import psutil

from ai_backend.duckdb_config import monthly_config, station_batch_size
from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.training.prediction_horizons import PredictionHorizon

BASIC = (
    "month",
    "season",
    "weekend",
    "capacity",
    "srtm_elevation",
    "holidays",
    "weather",
    "precipitation",
    "pressure",
)
C = BASIC + ("usual_pf", "commute")
PROFILES = {"basic": BASIC, "C": C, "F": C + ("recent_t4", "nd_sd", "nd_od", "nd_dc")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("month")
    parser.add_argument("--profile", choices=PROFILES, default="basic")
    parser.add_argument("--estimated", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.drive.resolve()):
        parser.error("벤치마크 출력은 공유 Drive 밖의 로컬 폴더를 지정하세요.")
    process = psutil.Process()
    stop = Event()
    start = monotonic()
    stage = "START"
    peaks = {}

    def sample():
        while not stop.is_set():
            name = stage
            rss = process.memory_info().rss
            peaks[name] = max(peaks.get(name, 0), rss)
            stop.wait(0.2)

    def emit(**fields):
        print(
            json.dumps(
                {"stage": stage, "elapsed_s": round(monotonic() - start, 2), **fields},
                ensure_ascii=False,
            ),
            flush=True,
        )

    def progress(value):
        nonlocal stage
        stage = value.name
        emit()

    emit(
        month=args.month,
        profile=args.profile,
        estimated=args.estimated,
        memory_limit=monthly_config()["memory_limit"],
        threads=monthly_config()["threads"],
        batch_size=station_batch_size(),
    )
    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        features, targets = build_monthly_dataset(
            args.drive,
            args.output,
            args.month,
            PROFILES[args.profile],
            include_estimated_zeros=args.estimated,
            horizon=PredictionHorizon(120),
            progress=progress,
            batch_progress=lambda batch: emit(
                completed=batch.completed, total=batch.total
            ),
        )
        emit(feature_rows=features, target_rows=targets)
    except Exception as error:
        emit(error=str(error))
        raise
    finally:
        stop.set()
        worker.join()
        emit(peak_rss_mib={k: round(v / 2**20, 1) for k, v in peaks.items()})


if __name__ == "__main__":
    main()
