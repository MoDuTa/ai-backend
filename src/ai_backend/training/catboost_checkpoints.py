"""Local recovery and memory telemetry for an interrupted four-target fit."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import psutil
from catboost import CatBoostRegressor

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.training.model_c_data import TARGETS


@dataclass
class CatBoostCheckpoints:
    folder: Path
    log: Path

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
def catboost_checkpoints(models_dir: Path, run_id: str, identity: dict):
    # Bump the schema when preparation or training semantics change.
    key = sha256(json.dumps([1, identity], sort_keys=True).encode()).hexdigest()
    root = models_dir / ".catboost"
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)
    with output_lock(folder / "fit.lock"):
        checkpoints = CatBoostCheckpoints(folder, root / f"{run_id}.jsonl")
        yield checkpoints
        # Keep interrupted targets until the complete local run has been published.
        for target in TARGETS:
            for suffix in (".cbm", ".sha256", ".tmp"):
                (folder / f"{target}{suffix}").unlink(missing_ok=True)
