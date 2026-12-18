"""Local workflow validation statistics. Never publish these with a model."""

import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_backend.checkpoint_files import direct_path, windows_access
from ai_backend.features.data_versions import checksum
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


def directory_files(folder: Path) -> set[str] | None:
    """A missing optional folder is valid only when its parent confirms absence."""
    try:
        return {item.name for item in folder.iterdir()}
    except FileNotFoundError:
        if folder.name in {item.name for item in folder.parent.iterdir()}:
            raise
        return None


def inventory_inputs(month, cutoff, inventory_dir, rental_dir, evidence=None):
    """Hash exactly the stock, history and evidence selected for this month."""
    inputs = {}
    if inventory_dir is None:
        return inputs

    def fingerprint(key, path):
        names = directory_files(path.parent)
        if names is not None and path.name in names:
            inputs[key] = checksum(path)
        else:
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
        has_history = False
        while cursor < before:
            key = f"{cursor:%Y-%m}"
            fingerprint(key, rental_dir / f"{key}.parquet")
            has_history |= inputs[key] is not None
            cursor = month_end(key)
        if evidence and has_history:
            for path in evidence:
                inputs[path.name] = checksum(path)
    return inputs


def errors(values):
    return {key: StockErrors(**row) for key, row in values.items()}


def serialize_stock(score: InventoryScores) -> dict:
    data = asdict(score)
    data["by_hour"] = {str(hour): row for hour, row in data["by_hour"].items()}
    return data


def restore_stock(row):
    return InventoryScores(
        candidates=row["candidates"],
        model=StockErrors(**row["model"]),
        common=errors(row["common"]),
        periods={key: errors(value) for key, value in row["periods"].items()},
        by_hour={
            int(key): StockErrors(**value) for key, value in row["by_hour"].items()
        },
        by_capacity=errors(row["by_capacity"]),
    )


@dataclass(frozen=True)
class MonthlyCheckpoint:
    root: Path
    model: dict
    boundary: Callable[[], None]

    def identity(self, month, months, horizon, metric, inputs):
        return {
            "version": 2,
            "model": self.model,
            "month": month,
            "months": list(months),
            "intervals": horizon.intervals,
            "metric": metric,
            "history_days": HISTORY_DAYS,
            "inputs": inputs,
        }

    def _check_directories(self, month: str, previous: dict, identity: dict) -> None:
        directories = identity.get("directories", {})
        for key, present in previous.get("directories", {}).items():
            if present and directories.get(key) is False:
                raise OSError(
                    f"{month} 이전에 사용한 검증 경로에 접근할 수 없습니다. {key}"
                )

    def _read_payload(self, path: Path) -> dict | None:
        if not direct_path(self.root.parent, path):
            return None
        try:
            record = json.loads(path.read_bytes())
            payload = record["payload"]
            if record["sha256"] != digest(payload):
                return None
            return payload
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def load(self, month, identity):
        target = self.root / f"{month}.json"
        partial = self.root / f"{month}.partial.json"
        payload = self._read_payload(target)
        if payload is not None:
            try:
                if payload["status"] == "completed":
                    previous = payload["identity"]
                    self._check_directories(month, previous, identity)
                    directories = identity.get("directories", {})
                    if "directories" in identity and "directories" not in previous:
                        # v1 hashed absent evidence as two null fields.
                        previous["directories"] = directories
                        for name in tuple(previous["inputs"]):
                            if (
                                name not in identity["inputs"]
                                and previous["inputs"][name] is None
                            ):
                                del previous["inputs"][name]
                    if digest(previous) == digest(identity):
                        return errors(payload["flows"]), {
                            int(key): restore_stock(row)
                            for key, row in payload["stocks"].items()
                        }
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
        # 완료 파일이 없거나 재사용 불가라도 부분 기록의 이전 경로 상태를 확인한다.
        partial_payload = self._read_payload(partial)
        if partial_payload is not None:
            try:
                if partial_payload.get("status") == "partial":
                    self._check_directories(
                        month, partial_payload["identity"], identity
                    )
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
        return None

    def cleanup(self, months):
        for month in months:
            for suffix in (".json", ".partial.json"):
                path = self.root / (month + suffix)
                try:
                    if not direct_path(self.root.parent, path) or not path.is_file():
                        continue
                    record = json.loads(path.read_bytes())
                    payload = record["payload"]
                    identity = payload["identity"]
                    if (
                        digest(payload) == record["sha256"]
                        and identity["month"] == month
                        and identity["model"]["run_id"] == self.model["run_id"]
                    ):
                        path.unlink()
                except (OSError, ValueError, TypeError, KeyError):
                    logging.getLogger(__name__).warning(
                        "월별 검증 임시 파일 정리 실패: %s", path, exc_info=True
                    )

    def save(self, month, identity, flows, stocks, *, partial=False):
        payload = {
            "identity": identity,
            "status": "partial" if partial else "completed",
            "flows": {k: asdict(v) for k, v in flows.items()},
            "stocks": {str(k): serialize_stock(v) for k, v in stocks.items()},
        }
        content = json.dumps(
            {"payload": payload, "sha256": digest(payload)}, allow_nan=False
        ).encode()
        target = self.root / f"{month}.json"
        failed = self.root / f"{month}.partial.json"
        if not direct_path(self.root.parent, target) or not direct_path(
            self.root.parent, failed
        ):
            raise OSError(f"{month} 검증 체크포인트 경로에 링크가 있습니다.")
        self.root.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=self.root, delete=False) as stream:
            pending = Path(stream.name)
        try:
            with pending.open("wb") as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
            if pending.read_bytes() != content:
                raise OSError("월별 검증 통계 저장 확인 실패")
            windows_access(lambda: pending.replace(failed if partial else target))
            if not partial:
                try:
                    failed.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning(
                        "부분 검증 기록 정리 실패: %s", failed, exc_info=True
                    )
        finally:
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).warning(
                    "검증 임시 파일 정리 실패: %s", pending, exc_info=True
                )
