"""Mergeable statistics for paired Model C flow observations."""

from dataclasses import dataclass, fields
from math import isfinite

import numpy as np

from ai_backend.training.inventory_benchmarks import StockErrors


@dataclass
class FlowErrors(StockErrors):
    candidates: int = 0
    actual_absolute: float = 0.0
    actual_mean: float = 0.0
    actual_m2: float = 0.0

    @classmethod
    def restore(cls, row: dict) -> "FlowErrors":
        if row.keys() != {field.name for field in fields(cls)}:
            raise ValueError("이용량 검증 통계가 불완전합니다.")
        result = cls(**row)
        if (
            type(result.samples) is not int
            or type(result.candidates) is not int
            or not 0 <= result.samples <= result.candidates
            or result.actual_absolute < 0
            or result.actual_m2 < 0
            or not all(isfinite(value) for value in row.values())
        ):
            raise ValueError("이용량 검증 통계가 올바르지 않습니다.")
        return result

    def add_pairs(
        self, actual: np.ndarray, predicted: np.ndarray, candidates: int
    ) -> None:
        if actual.shape != predicted.shape or not np.isfinite(predicted).all():
            raise ValueError("모델이 유효한 예측값을 반환하지 않았습니다.")
        usable = np.isfinite(actual)
        values = actual[usable].astype(np.float64, copy=False)
        batch = FlowErrors(candidates=candidates)
        if values.size:
            batch.add(predicted[usable] - values)
            batch.actual_absolute = float(np.abs(values).sum())
            # Center first so a constant such as 0.1 has exactly zero variance.
            centered = values - float(values[0])
            offset = float(centered.mean())
            batch.actual_mean = float(values[0]) + offset
            batch.actual_m2 = float(np.square(centered - offset).sum())
        self.merge(batch)

    def merge(self, other: "FlowErrors") -> None:
        # Combine centered sums of squares, including the between-batch variance.
        if other.samples:
            n = self.samples + other.samples
            delta = other.actual_mean - self.actual_mean
            self.actual_m2 += other.actual_m2 + delta * delta * (
                self.samples * other.samples / n
            )
            self.actual_mean += delta * (other.samples / n)
        self.candidates += other.candidates
        self.actual_absolute += other.actual_absolute
        super().merge(other)

    def report(self) -> dict:
        stats = super().report()
        values = {
            "samples": self.samples,
            "candidate_samples": self.candidates,
            "mae": stats["mae"],
            "mse": self.squared / self.samples if self.samples else None,
            "rmse": stats["rmse"],
            "bias": stats["bias"],
            "wape": self.absolute / self.actual_absolute * 100
            if self.actual_absolute
            else None,
            "r2": 1 - self.squared / self.actual_m2
            if self.samples >= 2 and self.actual_m2 > 0
            else None,
        }
        if any(v is not None and not isfinite(v) for v in values.values()):
            raise ValueError("이용량 검증 통계가 유한한 범위를 벗어났습니다.")
        return values
