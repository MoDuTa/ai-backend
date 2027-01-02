"""Evaluate 60-minute inventory on the same rows for all three methods."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

from ai_backend.features.rental_windows import MERGED_EVIDENCE_SQL, load_evidence

HISTORY_DAYS = 56
# Change when the inventory benchmark or the scored-row encoding changes.
SAMPLE_BASIS_VERSION = "inventory-sample-inputs-v1"
METHODS = ("model_c", "persistence", "historical")
PERIODS = {"overnight": (0, 6), "morning": (7, 10), "evening": (17, 20)}


def inventory_sample_basis(value: object) -> dict[str, str] | None:
    """Accept only a supported format with both scored-input fingerprints."""
    if not isinstance(value, dict) or value.get("version") != SAMPLE_BASIS_VERSION:
        return None
    digests = {key: value.get(key) for key in ("observed_sha256", "common_sha256")}
    if any(
        not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        for digest in digests.values()
    ):
        return None
    return {"version": SAMPLE_BASIS_VERSION, **digests}


def load_history(
    db: duckdb.DuckDBPyConnection,
    rental_dir: Path | None,
    before: date,
    *,
    evidence: tuple[Path, Path] | None = None,
    minutes: int = 60,
    selected_files: tuple[Path, ...] | None = None,
) -> bool:
    if minutes not in (60, 120):
        raise ValueError("지원하지 않는 재고 비교 기간입니다.")
    windows = (
        "SELECT * FROM eligible"
        if minutes == 60
        else """
        SELECT a.station_no, a.hour_start, a.net_returns + b.net_returns AS net_returns
        FROM eligible a JOIN eligible b ON a.station_no=b.station_no
            AND b.hour_start=a.hour_start + INTERVAL '1 hour'
    """
    )
    if rental_dir is None:
        return False
    since = before - timedelta(days=HISTORY_DAYS)
    # 빈 튜플도 확정된 선택이다. 재탐색하면 일시적으로 사라진 월을 놓칠 수 있다.
    files = selected_files
    if files is None:
        files = sorted(
            path
            for path in rental_dir.glob("20??-??.parquet")
            if since.isoformat()[:7] <= path.stem < before.isoformat()[:7]
        )
    if not files:
        return False
    prefix = "WITH"
    confirmed_hours = ""
    confirmed_rows = ""
    params = [[str(path) for path in files], since, before]
    if evidence is not None:
        load_evidence(db, *evidence)
        prefix = MERGED_EVIDENCE_SQL + ","
        confirmed_hours = """
        , collected AS (
            SELECT h.hour_start
            FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '1 hour') h(hour_start)
            JOIN coverage c ON h.hour_start >= c.start_kst
               AND h.hour_start + INTERVAL '1 hour' <= c.end_kst
            WHERE strftime(h.hour_start, '%Y-%m') IN (SELECT unnest(?::VARCHAR[]))
        ), confirmed AS (
            SELECT o.station_no, c.hour_start
            FROM collected c JOIN operations o ON c.hour_start >= o.start_kst
               AND c.hour_start + INTERVAL '1 hour' <= o.end_kst
        )
        """
        # 월 원본이 있고 한 시간 전체의 운영과 수집이 확인된 경우만 빈 칸을 0으로 봅니다.
        confirmed_rows = """
            UNION ALL
            SELECT c.station_no, c.hour_start, coalesce(h.net_returns, 0)
            FROM confirmed c LEFT JOIN hourly h USING (station_no, hour_start)
            WHERE h.bins IS NULL OR (h.valid AND h.bins < 6)
        """
        params.extend((since, before, [path.stem for path in files]))
    db.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE inventory_history AS
        {prefix} hourly AS (
            SELECT ltrim(trim(station_no::VARCHAR), '0') AS station_no,
                   date_trunc('hour', bucket_start_kst) AS hour_start,
                   sum(return_count) - sum(rental_count) AS net_returns,
                   count(*) AS bins,
                   count(*) = count(DISTINCT bucket_start_kst)
                       AND count(rental_count) = count(*) AND count(return_count) = count(*)
                       AND min(rental_count) >= 0 AND min(return_count) >= 0 AS valid
            FROM read_parquet(?)
            WHERE bucket_start_kst >= ?::DATE AND bucket_start_kst < ?::DATE
              AND bucket_start_kst = time_bucket(INTERVAL '10 minutes', bucket_start_kst)
            GROUP BY 1, 2
        )
        {confirmed_hours}
        , eligible AS (
            SELECT station_no, hour_start, net_returns FROM hourly WHERE valid AND bins = 6
            {confirmed_rows}
        )
        SELECT station_no, isodow(hour_start) AS weekday, hour(hour_start) AS hour,
               avg(net_returns)::DOUBLE AS net_returns
        FROM ({windows})
        GROUP BY station_no, weekday, hour
        """,
        params,
    )
    return True


@dataclass
class StockErrors:
    samples: int = 0
    absolute: float = 0.0
    squared: float = 0.0
    signed: float = 0.0
    within_one: int = 0
    within_two: int = 0

    def add(self, residuals: np.ndarray) -> None:
        self.samples += len(residuals)
        absolute = np.abs(residuals)
        self.absolute += float(absolute.sum())
        self.within_one += int(np.count_nonzero(absolute <= 1))
        self.within_two += int(np.count_nonzero(absolute <= 2))
        self.squared += float(np.square(residuals).sum())
        self.signed += float(residuals.sum())

    def merge(self, other: "StockErrors") -> None:
        self.samples += other.samples
        self.absolute += other.absolute
        self.squared += other.squared
        self.signed += other.signed
        self.within_one += other.within_one
        self.within_two += other.within_two

    def report(self) -> dict:
        return {
            "samples": self.samples,
            "mae": self.absolute / self.samples if self.samples else None,
            "rmse": (self.squared / self.samples) ** 0.5 if self.samples else None,
            "within_1_pct": 100 * self.within_one / self.samples
            if self.samples
            else None,
            "within_2_pct": 100 * self.within_two / self.samples
            if self.samples
            else None,
            "bias": self.signed / self.samples if self.samples else None,
        }


def by_method() -> dict[str, StockErrors]:
    return {method: StockErrors() for method in METHODS}


@dataclass
class InventoryScores:
    candidates: int | None = 0
    model: StockErrors = field(default_factory=StockErrors)
    common: dict[str, StockErrors] = field(default_factory=by_method)
    periods: dict[str, dict[str, StockErrors]] = field(
        default_factory=lambda: {period: by_method() for period in (*PERIODS, "other")}
    )

    by_hour: dict[int, StockErrors] = field(default_factory=dict)
    by_capacity: dict[str, StockErrors] = field(default_factory=dict)
    sample_basis: dict[str, str] | None = None

    def add(
        self,
        current: np.ndarray,
        actual: np.ndarray,
        predicted: np.ndarray,
        historical_net: np.ndarray,
        hours: np.ndarray,
        capacity: np.ndarray | None = None,
    ) -> None:
        # 전체 실측 표본에서만 집계한다. 과거 순유입 기준선의 가용성과 무관하다.
        residual = predicted - actual
        self.model.add(residual)
        for hour in np.unique(hours):
            self.by_hour.setdefault(int(hour), StockErrors()).add(
                residual[hours == hour]
            )
        if capacity is not None:
            valid_capacity = np.isfinite(capacity) & (capacity > 0)
            groups = {
                "1-10": valid_capacity & (capacity <= 10),
                "11-20": valid_capacity & (capacity > 10) & (capacity <= 20),
                "21-30": valid_capacity & (capacity > 20) & (capacity <= 30),
                "31+": valid_capacity & (capacity > 30),
                "unknown": ~valid_capacity,
            }
            for name, mask in groups.items():
                self.by_capacity.setdefault(name, StockErrors()).add(residual[mask])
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
        # Monthly fingerprints cannot be reused for an aggregate.
        self.sample_basis = None
        if self.candidates is None or other.candidates is None:
            self.candidates = None
        else:
            self.candidates += other.candidates
        self.model.merge(other.model)
        for hour, errors in other.by_hour.items():
            self.by_hour.setdefault(hour, StockErrors()).merge(errors)
        for name, errors in other.by_capacity.items():
            self.by_capacity.setdefault(name, StockErrors()).merge(errors)
        for method in METHODS:
            self.common[method].merge(other.common[method])
            for period in self.periods:
                self.periods[period][method].merge(other.periods[period][method])

    def comparison(self) -> dict:
        return {
            "candidate_samples": self.candidates,
            "observed_samples": self.model.samples,
            **({"sample_basis": self.sample_basis} if self.sample_basis else {}),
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
