"""Trial 간 공유하는 검증 표본. 순위는 별도로 전체 검증에서 결정한다."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from statistics import mean
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ai_backend.training.flow_errors import FlowErrors
from ai_backend.training.model_c_metrics import (
    fill_feature_batch,
    normalize_selection_metric,
)

if TYPE_CHECKING:
    from ai_backend.training.model_c_preparation import PreparedModelCData


@dataclass(frozen=True)
class MonitorSpec:
    selection_metric: str = "mae"
    max_rows: int = 4096
    version: str = "v1"

    def __post_init__(self):
        if (
            self.version != "v1"
            or type(self.max_rows) is not int
            or not 1 <= self.max_rows <= 4096
        ):
            raise ValueError("검증 표본 v1은 타깃별로 1~4096행을 지정하세요.")
        object.__setattr__(
            self, "selection_metric", normalize_selection_metric(self.selection_metric)
        )


@dataclass(frozen=True, eq=False)
class TargetMonitorSample:
    target: str
    X: np.ndarray
    y: np.ndarray
    monthly_counts: Mapping[str, int]
    version: str
    digest: str

    @property
    def count(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class TuningMonitor:
    spec: MonitorSpec
    columns: tuple[str, ...]
    categorical: tuple[str, ...]
    _samples: Mapping[str, TargetMonitorSample]

    def for_target(self, target: str) -> TargetMonitorSample:
        if target not in self._samples:
            raise ValueError(f"검증 표본에 없는 타깃입니다. {target}")
        return self._samples[target]

    def metadata(self) -> dict:
        """Study의 데이터셋·정책·기간 조건과 함께 비교할 공개 가능한 부분만 반환한다."""
        return {
            "version": self.spec.version,
            "max_rows": self.spec.max_rows,
            "selection_metric": self.spec.selection_metric,
            "targets": {
                key: {
                    "count": sample.count,
                    "monthly_counts": dict(sample.monthly_counts),
                    "digest": sample.digest,
                }
                for key, sample in self._samples.items()
            },
        }

    def score(self, target: str, predictions: ArrayLike) -> float:
        sample = self.for_target(target)
        values = np.asarray(predictions)
        if values.shape != (sample.count,) or values.dtype.kind not in "iuf":
            raise ValueError(
                f"{target} 검증 예측은 표본 수와 같은 1차원 실수 배열이어야 합니다."
            )
        values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"{target} 검증 예측에 유한하지 않은 값이 있습니다.")
        errors = FlowErrors()
        with np.errstate(over="ignore", invalid="ignore"):
            errors.add_pairs(sample.y, np.maximum(values, 0), sample.count)
            return errors.report()[self.spec.selection_metric]

    def average(self, scores: Mapping[str, float]) -> float:
        """현재까지 채점한 타깃을 표본 수와 무관하게 한 번씩 반영한다."""
        if not scores or not scores.keys() <= self._samples.keys():
            raise ValueError("집계할 검증 타깃을 확인하세요.")
        if any(not isfinite(value) or value < 0 for value in scores.values()):
            raise ValueError("유효하지 않은 중간 검증 점수입니다.")
        return float(mean(scores.values()))


def _json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _sample(data, spec, target, quotas, context) -> TargetMonitorSample:
    fields, joins = data.encoded_projection
    width = len(data.columns)
    matrix = np.empty((spec.max_rows, width), dtype=np.float32)
    labels = np.empty(spec.max_rows, dtype=np.float64)
    digest = sha256(context + target.encode())
    counts = {}
    offset = 0
    for month, limit in quotas.items():
        if data.check_stop:
            data.check_stop(force=True)
        # stage_month가 유일성을 검사한 원래 키로 먼저 제한한 뒤 학습 범주를 조인한다.
        # 미등록 대여소는 인코딩 후 NULL이 될 수 있으므로 원래 키로 순서를 복원한다.
        rows = data.db.sql(
            f"""
            SELECT {fields}, x.target_{target}, x.station_no, epoch_us(x.prediction_at_kst)
            FROM (
                SELECT *, md5_number_lower(station_no::VARCHAR || ':' ||
                    epoch_us(prediction_at_kst)::VARCHAR) AS sample_hash
                FROM read_parquet(?)
                WHERE isfinite(target_{target})
                ORDER BY sample_hash, station_no, prediction_at_kst LIMIT ?
            ) x {joins}
            ORDER BY x.sample_hash, x.station_no, x.prediction_at_kst
            """,
            params=[str(data.staged[month]), limit],
        ).to_arrow_table()
        counts[month] = rows.num_rows
        digest.update(_json([month, rows.num_rows]))
        for batch in rows.to_batches():
            end = offset + batch.num_rows
            fill_feature_batch(batch, matrix[offset:end])
            labels[offset:end] = batch.column(width).to_numpy(zero_copy_only=False)
            keys = zip(
                batch.column(width + 1).to_pylist(), batch.column(width + 2).to_pylist()
            )
            for key in keys:
                digest.update(_json(key))
            offset = end
    if not offset:
        raise ValueError(f"{target}에 유효한 검증 표본이 없습니다.")
    matrix = matrix[:offset]
    labels = labels[:offset]
    for array in (matrix, labels):
        array.setflags(write=False)
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return TargetMonitorSample(
        target,
        matrix,
        labels,
        MappingProxyType(counts),
        spec.version,
        digest.hexdigest(),
    )


def _quotas(spec, months):
    base, extra = divmod(spec.max_rows, len(months))
    return {month: base + (index < extra) for index, month in enumerate(sorted(months))}


def validate_monitor_metadata(record: Mapping, spec: MonitorSpec | None) -> None:
    from ai_backend.training.prediction_horizons import PredictionHorizon

    if spec is None:
        if "monitor_metadata" in record:
            raise ValueError("비활성 Study에 monitor_metadata가 있습니다.")
        return
    raw = record.get("monitor_metadata")
    months = record.get("validation_months")
    targets = PredictionHorizon(record.get("max_minutes", 60)).targets
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("targets"), dict)
        or raw["targets"].keys() != set(targets)
        or type(raw.get("max_rows")) is not int
        or raw != {**asdict(spec), "targets": raw["targets"]}
        or not months
    ):
        raise ValueError("Study의 monitor_metadata와 검증 표본 설정이 다릅니다.")
    quotas = _quotas(spec, months)
    for key, sample in raw["targets"].items():
        if (
            not isinstance(sample, dict)
            or sample.keys() != {"count", "monthly_counts", "digest"}
            or not isinstance(sample["digest"], str)
            or not re.fullmatch("[0-9a-f]{64}", sample["digest"])
            or type(sample["count"]) is not int
            or not isinstance(record.get("validation_rows"), dict)
            or type(record["validation_rows"].get(key)) is not int
            or not 1 <= sample["count"] <= record["validation_rows"][key]
            or not isinstance(counts := sample["monthly_counts"], dict)
            or counts.keys() != quotas.keys()
            or any(type(n) is not int or not 0 <= n <= quotas[m] for m, n in counts.items())
            or sum(counts.values()) != sample["count"]
        ):
            raise ValueError(f"{key}의 monitor_metadata를 확인하세요.")


def build_monitor(data: "PreparedModelCData", spec: MonitorSpec) -> TuningMonitor:
    """입력 준비 후 필요한 실행에서만 한 번 호출한다. 부족분은 다른 달에 이월하지 않는다."""
    months = sorted(data.validation_features)
    if not months or any(month not in data.staged for month in months):
        raise ValueError("준비된 검증 월을 확인하세요.")
    if not data.columns or any(
        name.lower().startswith(
            ("last_estimate_", "target_", "estimated_slots_", "weight_")
        )
        for name in data.columns
    ):
        raise ValueError("검증 피처에 정답이나 증빙 열을 사용할 수 없습니다.")
    quotas = _quotas(spec, months)
    context = sha256(
        _json(
            [
                spec.version,
                spec.max_rows,
                data.region,
                data.horizon.storage_key,
                data.target_basis,
                data.columns,
                data.categorical,
                data.encoding,
            ]
        )
    ).digest()
    samples = {
        target: _sample(data, spec, target, quotas, context)
        for target in data.horizon.targets
    }
    if data.check_stop:
        data.check_stop(force=True)
    return TuningMonitor(
        spec, data.columns, tuple(data.categorical), MappingProxyType(samples)
    )
