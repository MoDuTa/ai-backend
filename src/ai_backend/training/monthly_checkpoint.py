"""Local workflow validation statistics. Never publish these with a model."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_backend.features.data_versions import checksum
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.training.inventory_benchmarks import (
    HISTORY_DAYS,
    InventoryScores,
    StockErrors,
)
from ai_backend.training.model_c_data import month_end


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def inventory_inputs(month, cutoff, inventory_dir, rental_dir):
    """Include absent files too so late arrivals invalidate a previous result."""
    inputs = {}
    if inventory_dir is None:
        return inputs

    def fingerprint(key, path):
        try:
            inputs[key] = checksum(path)
        except FileNotFoundError:
            # A missing month is allowed, a disconnected drive is not.
            inventory_dir.parent.stat()
            inputs[key] = None

    fingerprint("stock", inventory_dir / f"{month}.parquet")
    if inputs["stock"] is None:
        return inputs
    following = month_end(month)
    if following < cutoff:
        fingerprint("next", inventory_dir / f"{following:%Y-%m}.parquet")
    if rental_dir is not None:
        before = date.fromisoformat(f"{month}-01")
        cursor = before - timedelta(days=HISTORY_DAYS)
        while cursor < before:
            key = f"{cursor:%Y-%m}"
            fingerprint(key, rental_dir / f"{key}.parquet")
            cursor = month_end(key)
        for relative in TARGET_EVIDENCE_FILES:
            name = Path(relative).name
            fingerprint(name, rental_dir.parent / "features" / name)
    return inputs


def errors(values):
    return {key: StockErrors(**row) for key, row in values.items()}


def restore_stock(row):
    return InventoryScores(
        candidates=row["candidates"],
        model=StockErrors(**row["model"]),
        common=errors(row["common"]),
        periods={key: errors(value) for key, value in row["periods"].items()},
    )


@dataclass(frozen=True)
class MonthlyCheckpoint:
    root: Path
    model: dict
    boundary: Callable[[], None]

    def identity(self, month, months, horizon, metric, inputs):
        return {
            "version": 1,
            "model": self.model,
            "month": month,
            "months": list(months),
            "intervals": horizon.intervals,
            "metric": metric,
            "history_days": HISTORY_DAYS,
            "inputs": inputs,
        }

    def load(self, month, identity):
        try:
            record = json.loads((self.root / f"{month}.json").read_bytes())
            payload = record["payload"]
            if (
                record["sha256"] == digest(payload)
                and payload["status"] == "completed"
                and digest(payload["identity"]) == digest(identity)
            ):
                return errors(payload["flows"]), {
                    int(key): restore_stock(row)
                    for key, row in payload["stocks"].items()
                }
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    def save(self, month, identity, flows, stocks, *, partial=False):
        payload = {
            "identity": identity,
            "status": "partial" if partial else "completed",
            "flows": {k: asdict(v) for k, v in flows.items()},
            "stocks": {str(k): asdict(v) for k, v in stocks.items()},
        }
        content = json.dumps(
            {"payload": payload, "sha256": digest(payload)}, allow_nan=False
        ).encode()
        self.root.mkdir(exist_ok=True, parents=True)
        target = self.root / f"{month}.json"
        failed = self.root / f"{month}.partial.json"
        with NamedTemporaryFile(dir=self.root, delete=False) as stream:
            pending = Path(stream.name)
        try:
            with pending.open("wb") as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
            if pending.read_bytes() != content:
                raise OSError("월별 검증 통계 저장 확인 실패")
            pending.replace(failed if partial else target)
            if not partial:
                failed.unlink(missing_ok=True)
        finally:
            pending.unlink(missing_ok=True)
