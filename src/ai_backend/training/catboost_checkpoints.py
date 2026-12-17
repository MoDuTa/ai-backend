"""Local recovery and memory telemetry for an interrupted Model C fit."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import psutil
from catboost import CatBoostRegressor

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

SAMPLE_SECONDS = 3


@dataclass
class CatBoostCheckpoints:
    folder: Path
    log: Path
    horizon: PredictionHorizon = DEFAULT_HORIZON

    def record(self, target: str, event: dict) -> None:
        row = {
            "time": datetime.now(UTC).isoformat(),
            "target": target,
            **event,
            "parent_rss_bytes": psutil.Process().memory_info().rss,
            "available_bytes": psutil.virtual_memory().available,
        }
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    @contextmanager
    def observe(self, target: str, rows: int, features: int):
        """Sample from the parent even when the worker cannot emit progress."""
        started = monotonic()
        lock = Lock()
        stop = Event()
        phase = "prepare"
        worker = None
        peak = 0
        last_rss = None
        code = None

        def write(event: dict) -> None:
            nonlocal phase, worker, peak, last_rss, code
            with lock:
                stage = event["stage"]
                if stage not in {"sample", "worker_exit", "failed"}:
                    phase = stage
                if stage in {"worker_started", "worker_ready"} and "pid" in event:
                    try:
                        worker = psutil.Process(event["pid"])
                    except psutil.NoSuchProcess:
                        pass
                if worker is not None:
                    try:
                        last_rss = worker.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                last_rss = event.get("worker_rss_bytes", last_rss)
                peak = max(peak, last_rss or 0)
                code = event.get("exit_code", code)
                self.record(
                    target,
                    {
                        "phase": phase,
                        "elapsed_s": round(monotonic() - started, 3),
                        "pid": worker.pid if worker else None,
                        "worker_rss_bytes": last_rss,
                        "worker_peak_sample_bytes": peak,
                        "exit_code": code,
                        **event,
                    },
                )

        def sample() -> None:
            while not stop.wait(SAMPLE_SECONDS):
                write({"stage": "sample"})

        write({"stage": "prepare", "rows": rows, "features": features, "device": "CPU"})
        monitor = Thread(target=sample, daemon=True)
        monitor.start()
        try:
            try:
                yield write
            finally:
                # 실패 기록 뒤에 늦은 메모리 샘플이 추가되지 않게 먼저 종료한다.
                stop.set()
                monitor.join()
        except Exception as exc:
            try:
                write({"stage": "failed", "error": str(exc)})
            except (OSError, psutil.Error) as log_error:
                exc.add_note(f"실패 진단 기록 오류: {log_error}")
            raise RuntimeError(
                f"{target} · {phase} · 진단 로그 {self.log} · {exc}"
            ) from exc

    def restore(self, target: str) -> CatBoostRegressor | None:
        model = self.folder / f"{target}.cbm"
        marker = model.with_suffix(".sha256")
        if (
            marker.is_file()
            and model.is_file()
            and (checksum(model).encode("ascii") == marker.read_bytes())
        ):
            self.record(target, {"stage": "restored"})
            return CatBoostRegressor().load_model(str(model))
        return None

    def save(self, target: str, model: CatBoostRegressor) -> None:
        path = self.folder / f"{target}.cbm"
        pending = path.with_suffix(".tmp")
        model.save_model(str(pending), format="cbm")
        digest = checksum(pending)
        pending.replace(path)
        # Publish the marker last. A crash between writes forces a fresh fit.
        pending.write_text(digest, encoding="ascii")
        pending.replace(path.with_suffix(".sha256"))
        self.record(target, {"stage": "checkpoint_saved"})


@contextmanager
def catboost_checkpoints(
    models_dir: Path,
    run_id: str,
    identity: dict,
    *,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
):
    # Bump the schema when preparation or training semantics change.
    # v3부터 마지막 예측 구간이 경계를 넘어도 짧은 구간의 표본은 학습에 남긴다.
    key_parts = [3, identity, horizon.targets]
    key = sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
    root = models_dir / ".catboost"
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)
    with output_lock(folder / "fit.lock"):
        checkpoints = CatBoostCheckpoints(folder, root / f"{run_id}.jsonl", horizon)
        yield checkpoints
        # Keep interrupted targets until the complete local run has been published.
        for target in horizon.targets:
            for suffix in (".cbm", ".sha256", ".tmp"):
                (folder / f"{target}{suffix}").unlink(missing_ok=True)
