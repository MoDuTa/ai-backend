"""Evaluate 60-minute inventory on the same rows for all three methods."""

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

HISTORY_DAYS = 56
METHODS = ("model_c", "persistence", "historical")
PERIODS = {"overnight": (0, 6), "morning": (7, 10), "evening": (17, 20)}


def load_history(
    db: duckdb.DuckDBPyConnection, rental_dir: Path | None, before: date
) -> bool:
    if rental_dir is None:
        return False
    since = before - timedelta(days=HISTORY_DAYS)
    files = sorted(
        str(path)
        for path in rental_dir.glob("20??-??.parquet")
        if since.isoformat()[:7] <= path.stem < before.isoformat()[:7]
    )
    if not files:
        return False
    # 기록이 확인된 10분 칸 여섯 개로만 시간별 평균을 계산합니다.
    # 파일이 없거나 빈 칸을 0건으로 대체하면 과거 평균이 낮아질 수 있습니다.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE inventory_history AS
        WITH hourly AS (
            SELECT station_no, date_trunc('hour', bucket_start_kst) AS hour_start,
                   sum(return_count) - sum(rental_count) AS net_returns
            FROM read_parquet(?)
            WHERE bucket_start_kst >= ?::DATE AND bucket_start_kst < ?::DATE
              AND bucket_start_kst = time_bucket(INTERVAL '10 minutes', bucket_start_kst)
            GROUP BY station_no, hour_start
            HAVING count(*) = 6
               AND bit_or(1 << (minute(bucket_start_kst)::INTEGER // 10)) = 63
               AND count(rental_count) = 6 AND count(return_count) = 6
               AND min(rental_count) >= 0 AND min(return_count) >= 0
        )
        SELECT station_no, isodow(hour_start) AS weekday, hour(hour_start) AS hour,
               avg(net_returns)::DOUBLE AS net_returns
        FROM hourly
        GROUP BY station_no, weekday, hour
        """,
        [files, since, before],
    )
    return True


@dataclass
class StockErrors:
    samples: int = 0
    absolute: float = 0.0
    squared: float = 0.0
    signed: float = 0.0

    def add(self, residuals: np.ndarray) -> None:
        self.samples += len(residuals)
        self.absolute += float(np.abs(residuals).sum())
        self.squared += float(np.square(residuals).sum())
        self.signed += float(residuals.sum())

    def merge(self, other: "StockErrors") -> None:
        self.samples += other.samples
        self.absolute += other.absolute
        self.squared += other.squared
        self.signed += other.signed

    def report(self) -> dict:
        return {
            "samples": self.samples,
            "mae": self.absolute / self.samples if self.samples else None,
            "rmse": (self.squared / self.samples) ** 0.5 if self.samples else None,
            "bias": self.signed / self.samples if self.samples else None,
        }


def by_method() -> dict[str, StockErrors]:
    return {method: StockErrors() for method in METHODS}


@dataclass
class InventoryScores:
    candidates: int = 0
    model: StockErrors = field(default_factory=StockErrors)
    common: dict[str, StockErrors] = field(default_factory=by_method)
    periods: dict[str, dict[str, StockErrors]] = field(
        default_factory=lambda: {period: by_method() for period in (*PERIODS, "other")}
    )

    def add(
        self,
        current: np.ndarray,
        actual: np.ndarray,
        predicted: np.ndarray,
        historical_net: np.ndarray,
        hours: np.ndarray,
    ) -> None:
        self.model.add(predicted - actual)
        # 평소 이용량을 확보한 공통 표본만 세 예측에 동일하게 사용합니다.
        valid = np.isfinite(historical_net)
        if not valid.any():
            return
        hours = hours[valid]
        observed = actual[valid]
        residuals = (
            predicted[valid] - observed,
            current[valid] - observed,
            np.maximum(current[valid] + historical_net[valid], 0) - observed,
        )
        windows = {
            name: (hours >= start) & (hours < end)
            for name, (start, end) in PERIODS.items()
        }
        windows["other"] = ~np.logical_or.reduce(tuple(windows.values()))
        for method, errors in zip(METHODS, residuals, strict=True):
            self.common[method].add(errors)
            for name, mask in windows.items():
                self.periods[name][method].add(errors[mask])

    def merge(self, other: "InventoryScores") -> None:
        self.candidates += other.candidates
        self.model.merge(other.model)
        for method in METHODS:
            self.common[method].merge(other.common[method])
            for period in self.periods:
                self.periods[period][method].merge(other.periods[period][method])

    def comparison(self) -> dict:
        return {
            "candidate_samples": self.candidates,
            "observed_samples": self.model.samples,
            "observation_coverage_pct": (
                100 * self.model.samples / self.candidates if self.candidates else None
            ),
            **compare_methods(self.common),
        }


def compare_methods(scores: dict[str, StockErrors]) -> dict:
    methods = {method: stats.report() for method, stats in scores.items()}
    model = methods["model_c"]
    return {
        "samples": model["samples"],
        **methods,
        "improvement_pct": {
            method: 100
            * (methods[method]["mae"] - model["mae"])
            / methods[method]["mae"]
            if methods[method]["mae"] and model["mae"] is not None
            else None
            for method in ("persistence", "historical")
        },
    }
