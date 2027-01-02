"""Local workflow validation statistics. Never publish these with a model."""

import json
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_backend.checkpoint_files import direct_path, windows_access
from ai_backend.features.data_versions import checksum
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.training.flow_errors import FlowErrors
from ai_backend.training.inventory_benchmarks import (
    HISTORY_DAYS,
    InventoryScores,
    StockErrors,
    inventory_sample_basis,
)
from ai_backend.training.model_c_data import month_end


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def directory_files(folder: Path, *, observed=None) -> set[str] | None:
    """A missing optional folder is valid only when its parent confirms absence."""
    try:
        scan = os.scandir(folder)
    except FileNotFoundError:
        with os.scandir(folder.parent) as siblings:
            if any(entry.name == folder.name for entry in siblings):
                raise
        return None
    # Python 3.13 Path.iterdir() buffers the entire scan before returning entries.
    names = set() if observed is None else observed
    with scan as entries:
        for entry in entries:
            names.add(entry.name)
    return names


def history_months(month: str):
    before = date.fromisoformat(f"{month}-01")
    cursor = before - timedelta(days=HISTORY_DAYS)
    while cursor < before:
        key = f"{cursor:%Y-%m}"
        yield key
        cursor = month_end(key)


def inventory_paths(month, cutoff, inventory_dir, rental_dir):
    yield "stock", inventory_dir / f"{month}.parquet"
    following = month_end(month)
    if following < cutoff:
        yield "next", inventory_dir / f"{following:%Y-%m}.parquet"
    if rental_dir is not None:
        for key in history_months(month):
            yield key, rental_dir / f"{key}.parquet"


class InventorySnapshot:
    """One evaluation, including months restored from completed checkpoints."""

    def __init__(self):
        self.versions: dict[Path, str | None] = {}
        self.evidence_selections = set()

    def observe(self, path, version):
        # The same stock file can be both 'next' and 'stock'.
        if self.versions.setdefault(path, version) != version:
            raise ValueError(f"검증 중 입력 자료가 변경되었습니다. {path.name}")

    def check_evidence(self, evidence):
        self.evidence_selections.add(evidence)
        if len(self.evidence_selections) > 1:
            raise ValueError("검증 중 수집 근거 선택이 변경되었습니다.")

    def verify(self, evidence, listings=None):
        if self.evidence_selections:
            self.check_evidence(evidence)
        if listings is None:
            listings = {
                folder: directory_files(folder)
                for folder in {p.parent for p in self.versions}
            }
        for path, version in self.versions.items():
            current = (
                checksum(path) if path.name in (listings[path.parent] or ()) else None
            )
            if current != version:
                raise ValueError(f"검증 중 입력 자료가 변경되었습니다. {path.name}")


def inventory_inputs(
    month,
    cutoff,
    inventory_dir,
    rental_dir,
    evidence=None,
    *,
    snapshot=None,
    before_hash=None,
    listings=None,
):
    """Select paths before reading contents so a failed hash cannot erase presence."""
    if inventory_dir is None:
        return {}
    paths = {}
    if listings is None:
        listings = {}
    has_history = False
    for key, path in inventory_paths(month, cutoff, inventory_dir, rental_dir):
        if path.parent not in listings:
            listings[path.parent] = directory_files(path.parent)
        present = path.name in (listings[path.parent] or ())
        paths[key] = path if present else None
        if not present and snapshot is not None:
            snapshot.observe(path, None)
        if key == "stock" and not present:
            break
        if key not in ("stock", "next") and present:
            has_history = True
    if has_history:
        if snapshot is not None:
            snapshot.check_evidence(evidence)
        for path in evidence or ():
            paths[path.name] = path
    if before_hash and paths["stock"] is not None:
        before_hash({key: True if path else None for key, path in paths.items()})
    inputs = {}
    for key, path in paths.items():
        inputs[key] = checksum(path) if path else None
        if snapshot is not None and path:
            snapshot.observe(path, inputs[key])
    return inputs


def stage_inventory_inputs(folder, month, stock, history, evidence, inputs):
    """Read only verified private copies throughout this month's scoring."""

    def copy(source, group, key):
        target = folder / group / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        if checksum(target) != inputs[key]:
            raise ValueError(f"검증 자료 복사 중 내용이 변경되었습니다. {source.name}")
        return target

    local = copy(stock / f"{month}.parquet", "stock", "stock").parent
    if inputs.get("next"):
        copy(stock / f"{month_end(month):%Y-%m}.parquet", "stock", "next")
    files = tuple(
        copy(history / f"{key}.parquet", "history", key)
        for key in history_months(month)
        if inputs.get(key)
    )
    selected = None
    if files and evidence:
        selected = tuple(copy(path, "evidence", path.name) for path in evidence)
    return local, files, selected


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
        sample_basis=inventory_sample_basis(row.get("sample_basis")),
    )


@dataclass(frozen=True)
class MonthlyCheckpoint:
    root: Path
    model: dict
    boundary: Callable[[], None]

    def identity(self, month, months, horizon, metric, inputs):
        return {
            # v4부터 검증된 사본으로 재고 통계를 계산한다.
            "version": 4 if "stock" in inputs else 2,
            "flow_statistics": 2,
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

    def _check_previous_inputs(
        self, month: str, previous: dict, identity: dict, *, present=None
    ) -> None:
        # 모델 정보 없이 경로 상태만 기록한 경우에도 연결 단절을 검사한다.
        prev_model = previous.get("model", {})
        curr_model = identity.get("model", {})
        if (
            previous.get("month") != month
            or not isinstance(prev_model, dict)
            or not isinstance(curr_model, dict)
            or prev_model.get("run_id") != curr_model.get("run_id")
        ):
            return
        self._check_directories(month, previous, identity)
        prev_inputs = previous.get("inputs")
        curr_inputs = identity.get("inputs")
        if not isinstance(prev_inputs, dict) or not isinstance(curr_inputs, dict):
            return
        # next는 검증 기간 안의 월 경계에서만 입력으로 선택된다.
        for key in ("stock", "next"):
            if prev_inputs.get(key) and "stock" in curr_inputs:
                currently_present = (
                    curr_inputs.get(key) is not None
                    if key in curr_inputs
                    else (present is not None and key in present)
                )
                if not currently_present:
                    missing = month if key == "stock" else f"{month_end(month):%Y-%m}"
                    raise OSError(
                        f"{month} 검증에 사용한 {missing} 실측 재고 파일에 접근할 수 없습니다."
                    )
        for key in history_months(month):
            if (
                prev_inputs.get(key)
                and not curr_inputs.get(key)
                and (present is None or key not in present)
            ):
                raise OSError(
                    f"{month} 검증에 사용한 {key} 과거 이용량 파일에 접근할 수 없습니다."
                )
        if "evidence" in identity.get("directories", {}):
            for relative in TARGET_EVIDENCE_FILES:
                name = Path(relative).name
                if (
                    prev_inputs.get(name)
                    and not curr_inputs.get(name)
                    and (present is None or name not in present)
                ):
                    raise OSError(
                        f"{month} 검증에 사용한 수집 근거 파일에 접근할 수 없습니다. {name}"
                    )

    def _read_payload(self, path: Path, *, strict=False) -> dict | None:
        if not direct_path(self.root.parent, path):
            if strict:
                raise OSError(f"검증 기록 경로에 링크가 있습니다. {path.name}")
            return None
        try:
            record = json.loads(path.read_bytes())
            payload = record["payload"]
            if record["sha256"] != digest(payload):
                raise ValueError("checksum")
            status = payload.get("status")
            if strict and (
                not isinstance(payload["identity"]["inputs"], dict)
                or payload["identity"]["month"] != path.name.split(".")[0]
            ):
                raise ValueError("identity")
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if strict:
                raise ValueError(
                    f"검증 기록 손상 · {path.name} · 정상 기록을 복원하거나 입력 확인 후 새 실행을 시작하세요."
                ) from exc
            return None

        expected = "partial" if path.name.endswith(".partial.json") else "completed"
        if status != expected:
            raise ValueError(
                f"검증 기록 손상 · {path.name} · 파일명과 저장 상태가 일치하지 않습니다."
            )
        return payload

    def remember_interrupted_listing(self, month, identity):
        """An interrupted listing proves presence only. Keep earlier requirements."""
        partial = self._read_payload(self.root / f"{month}.partial.json", strict=True)
        if partial:
            previous = partial["identity"]
            if previous.get("model", {}).get("run_id") == self.model.get("run_id"):
                if all(
                    previous.get(field, {}).get(key)
                    for field in ("inputs", "directories")
                    for key, value in identity[field].items()
                    if value
                ):
                    return
                for field in ("inputs", "directories"):
                    identity[field] = {
                        **identity[field],
                        **{
                            key: value
                            for key, value in previous.get(field, {}).items()
                            if value
                        },
                    }
        self.save(month, identity, {}, {}, partial=True)

    def remember_selection(self, month, identity):
        """Persist newly selected paths before hashing. Never reuse presence as a hash."""
        known = set()
        for suffix in (".partial.json", ".json"):
            payload = self._read_payload(self.root / (month + suffix), strict=True)
            if payload is None:
                continue
            previous = payload["identity"]
            self._check_previous_inputs(month, previous, identity)
            if previous.get("model", {}).get("run_id") == self.model.get("run_id"):
                known.update(key for key, value in previous["inputs"].items() if value)
        if any(value and key not in known for key, value in identity["inputs"].items()):
            self.save(month, identity, {}, {}, partial=True)

    def load(self, month, identity, *, present=None):
        target = self.root / f"{month}.json"
        partial = self.root / f"{month}.partial.json"
        # 재고 없이 완료한 뒤 새 재고로 재검증하다 실패하면 두 기록이 공존한다.
        # 이전 완료 결과가 일치해도 재검증에서 확인한 파일의 유실을 먼저 검사한다.
        strict = "stock" in identity.get("inputs", {})
        partial_payload = self._read_payload(partial, strict=strict)
        if partial_payload is not None:
            try:
                if partial_payload.get("status") == "partial":
                    self._check_previous_inputs(
                        month, partial_payload["identity"], identity, present=present
                    )
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
        payload = self._read_payload(target, strict=strict)
        if payload is not None:
            try:
                if payload["status"] == "completed":
                    previous = payload["identity"]
                    self._check_previous_inputs(
                        month, previous, identity, present=present
                    )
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
                        flows = {
                            k: FlowErrors.restore(v)
                            for k, v in payload["flows"].items()
                        }
                        return flows, {
                            int(key): restore_stock(row)
                            for key, row in payload["stocks"].items()
                        }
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

    def demand_inputs(self, month):
        """재고 파일을 먼저 기록하는 경우에도 기존 기준선에 필요한 입력을 보존한다."""
        inputs = {}
        for suffix in (".json", ".partial.json"):
            record = self._read_payload(self.root / (month + suffix))
            if record and record["identity"].get("model") == self.model:
                inputs.update(record["identity"].get("demand_baseline", {}).get("inputs", {}))
        return inputs

    def save(self, month, identity, flows, stocks, *, partial=False):
        if (
            partial and "demand_baseline" not in identity
            and (inputs := self.demand_inputs(month))
        ):
            identity = {**identity, "demand_baseline": {"inputs": inputs}}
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
