"""선택한 학습일 전체의 관측·보상 통계. Drive에는 숫자와 식별 해시만 게시한다."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .date_split import check_calendar_inputs
from .engine.budget import _publish_once

logger = logging.getLogger(__name__)
SCHEMA = "rl-normalization-v1"
MAX_BYTES = 64 * 1024


def _digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _identity(spec: dict) -> str:
    check_calendar_inputs(spec)
    # 검산 결과는 실행별 기록이다. 실제 입력은 inputs에 모든 학습일별로 들어 있다.
    inputs = {k: v for k, v in spec.items() if k not in ("run_id", "ppo", "threads")}
    if "independent" in inputs:
        inputs["independent"] = {
            k: v
            for k, v in inputs["independent"].items()
            if k not in ("preflight_sha256", "criteria")
        }
    inputs["torch"] = spec["torch"].split("+")[0]
    return _digest([SCHEMA, np.__version__, inputs])


def _read(path: Path, selection: str) -> dict:
    if path.is_symlink() or not path.is_file() or path.resolve() != path.absolute():
        raise ValueError("캐시 파일을 확인하세요.")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("통계 파일이 너무 큽니다.")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise TypeError("통계 형식 오류")
    checksum = record.pop("sha256", None)
    if (
        record.get("schema") != SCHEMA
        or record.get("selection") != selection
        or record.get("identity") != path.stem
        or checksum != _digest(record)
        or not isinstance(record.get("stats"), dict)
    ):
        raise ValueError("통계 판본 또는 체크섬 불일치")
    return record


def numeric_statistics(stats) -> bool:
    # NumPy 혼합 배열의 True → 1 변환과 JSON 비교의 False == 0을 모두 막는다.
    if not isinstance(stats, dict):
        return False
    for name, raw in stats.items():
        allowed = (int,) if name.endswith("count") else (int, float)
        if any(
            type(x) not in allowed for x in (raw if isinstance(raw, list) else [raw])
        ):
            return False
    return True


def _restore(model, stats: dict, *, tashu=False, optional_missing=None) -> None:
    """전부 검증한 다음 한 번에 복사한다. 외부 파일을 torch.load로 열지 않는다."""
    import torch

    buffers = model.normalization_buffers()
    if not numeric_statistics(stats) or stats.keys() != buffers.keys():
        raise ValueError("통계 항목 오류")
    values = {}
    for name, target in buffers.items():
        raw = np.asarray(stats[name])
        count = name.endswith("count")
        kinds = "iu" if count and raw.size else "iuf"
        if raw.shape != tuple(target.shape) or raw.dtype.kind not in kinds:
            raise ValueError("통계 크기 또는 형식 오류")
        value = torch.as_tensor(raw, dtype=target.dtype, device=target.device)
        if (
            not value.isfinite().all()
            or (count and (value < 0).any())
            or (name.endswith("scale") and (value <= 0).any())
        ):
            raise ValueError("통계 범위 오류")
        values[name] = value
    if not values["valid_count"][0] or values["reward_scale"] < 1:
        raise ValueError("유효 표본 또는 보상 통계 오류")
    model.check_training_coverage(tashu=tashu, stats=values)
    if tashu and optional_missing != coverage_notes(
        model, counts=values["valid_count"].tolist()
    ):
        raise ValueError("대전 정규화 선택 열 근거가 다릅니다.")
    for key, value in values.items():
        buffers[key].copy_(value)


def coverage_notes(model, *, counts=None):
    if model.width != 24:
        return {}
    if counts is None:
        counts = model.valid_count.tolist()
    return {
        name: {
            "count": 0,
            "reason": "no_neighbors" if not counts[19] else "missing_neighbor_usage",
        }
        for name, count in zip(model.columns[19:], counts[19:], strict=True)
        if not count
    }


def _folder(root: Path, selection: str) -> Path:
    # 설정한 캐시 경로 아래의 링크를 따라 다른 위치에 읽거나 쓰지 않는다.
    folder = root / selection[:20]
    if folder.resolve() != folder.absolute():
        raise ValueError("캐시 폴더에 외부 연결이 있습니다.")
    return folder


def _save(path: Path, data: bytes, shared: bool):
    path.parent.mkdir(exist_ok=True, parents=True)
    if shared:
        if path.is_symlink() or (path.exists() and path.stat().st_size > MAX_BYTES):
            raise ValueError("공유 파일 경로를 확인하세요.")
        _publish_once(path, data, label="표준화 통계")
    else:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_bytes(data)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


_INVALID = (OSError, ValueError, TypeError, OverflowError, RecursionError)


@dataclass(frozen=True)
class NormalizationCache:
    local: Path
    drive: Path | None
    selection: str
    publish: bool
    only: bool
    report: Callable | None
    check_stop: Callable[[], None] | None = None

    def _check_precompute(self):
        if self.only and self.check_stop is not None:
            self.check_stop()

    def candidates(self) -> str:
        """입력 준비 전에는 같은 설정의 파일 유무만 알 수 있다."""
        unavailable = False
        for name, root in (("로컬", self.local), ("Drive", self.drive)):
            if root is None:
                continue
            try:
                for path in _folder(root, self.selection).glob("*.json"):
                    try:
                        _read(path, self.selection)
                    except _INVALID:
                        continue
                    return f"{name} 캐시 후보 있음 · 실행 시 입력 판본 대조"
            except _INVALID:
                unavailable = True
        return (
            "캐시 경로 확인 필요"
            if unavailable
            else "일치하는 캐시 없음 · 새 학습 시 자동 계산"
        )

    def prepare(self, model, spec, calculate: Callable):
        self._check_precompute()
        key = _identity(spec)
        tashu = bool(spec.get("execution", {}).get("calendar"))
        if tashu:
            from .version import CHECKPOINT_SCHEMA, check_checkpoint

            check_checkpoint(
                {"schema": CHECKPOINT_SCHEMA, "spec": spec}, spec["region"]
            )
            if (
                list(model.columns) != spec["policy"]["columns"]
                or list(model.layout.station_ids) != spec["policy"]["station_ids"]
                or list(model.layout.center_ids) != spec["policy"]["center_ids"]
            ):
                raise ValueError("대전 정규화 모델 열 또는 지점 순서가 다릅니다.")
        source = "새로 계산"
        for name, root in (("로컬", self.local), ("Drive", self.drive)):
            if root is None:
                continue
            try:
                path = _folder(root, self.selection) / f"{key}.json"
                if not path.exists():
                    continue
                record = _read(path, self.selection)
                if tashu:
                    _restore(
                        model,
                        record["stats"],
                        tashu=True,
                        optional_missing=record.get("optional_missing"),
                    )
                else:
                    _restore(model, record["stats"])
            except _INVALID:
                logger.warning(
                    "%s 표준화 캐시를 사용할 수 없습니다.", name, exc_info=True
                )
                continue
            source = name
            break
        else:
            self._check_precompute()
            calculate()
            model.check_training_coverage(tashu=tashu)

        self._check_precompute()
        record = {
            "schema": SCHEMA,
            "selection": self.selection,
            "identity": key,
            **({"optional_missing": coverage_notes(model)} if tashu else {}),
            "stats": {k: v.tolist() for k, v in model.normalization_buffers().items()},
        }
        record["sha256"] = _digest(record)
        data = json.dumps(record, sort_keys=True, allow_nan=False).encode()
        notes = []
        available = source != "새로 계산"
        for name, root in (("로컬", self.local), ("Drive", self.drive)):
            if root is None or name == source or (name == "Drive" and not self.publish):
                continue
            try:
                path = _folder(root, self.selection) / f"{key}.json"
                self._check_precompute()
                _save(path, data, name == "Drive")
            except (OSError, ValueError):
                logger.warning("%s 통계 저장 실패", name, exc_info=True)
                notes.append(f"{name} 저장 실패")
            else:
                available = True
                notes.append(f"{name} 저장")
        self._check_precompute()
        if self.only and not available:
            raise ValueError(
                "표준화 통계를 저장할 수 없습니다. 저장 경로를 확인하세요."
            )
        status = "캐시 사용 가능" if available else "이번 학습에만 사용"
        if self.report:
            self.report(normalization=" · ".join([status, source, *notes]))
