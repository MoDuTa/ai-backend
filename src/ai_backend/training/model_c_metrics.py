"""Score held-out flow labels and, where observed, actual station inventory."""

from datetime import date
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pyarrow as pa

from ai_backend.training.model_c_data import BATCH_ROWS, TARGETS, month_end

METRICS = (*TARGETS, "rental_0_60", "return_0_60", "inventory_60")


def feature_batch(batch: pa.RecordBatch, feature_count: int) -> np.ndarray:
    matrix = np.empty((batch.num_rows, feature_count), dtype=np.float32)
    for index in range(feature_count):
        matrix[:, index] = batch.column(index).to_numpy(zero_copy_only=False)
    return matrix


def errors(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, int]:
    usable = np.isfinite(actual)
    return float(np.abs(actual[usable] - predicted[usable]).sum()), int(usable.sum())


def add_errors(
    scores: dict[str, tuple[float, int]],
    key: str,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> None:
    error, count = errors(actual, predicted)
    total, rows = scores.get(key, (0.0, 0))
    scores[key] = total + error, rows + count


def predict(
    models: dict[str, lgb.Booster], matrix: np.ndarray, threads: int
) -> dict[str, np.ndarray]:
    return {
        key: np.maximum(model.predict(matrix, num_threads=threads), 0)
        for key, model in models.items()
    }


def score_flows(
    db: duckdb.DuckDBPyConnection,
    source: str,
    fields: str,
    joins: str,
    feature_count: int,
    models: dict[str, lgb.Booster],
    threads: int,
) -> dict[str, tuple[float, int]]:
    scores = {}
    labels = ", ".join(f"x.target_{target}" for target in TARGETS)
    batches = db.sql(
        f"SELECT {fields}, {labels} FROM read_parquet(?) x {joins}", params=[source]
    )
    for batch in batches.to_arrow_reader(BATCH_ROWS):
        estimates = predict(models, feature_batch(batch, feature_count), threads)
        actuals = {
            key: batch.column(feature_count + index).to_numpy(zero_copy_only=False)
            for index, key in enumerate(TARGETS)
        }
        for key in TARGETS:
            add_errors(scores, key, actuals[key], estimates[key])
        for mode in ("rental", "return"):
            first, second = f"{mode}_0_30", f"{mode}_30_60"
            add_errors(
                scores,
                f"{mode}_0_60",
                actuals[first] + actuals[second],
                estimates[first] + estimates[second],
            )
    return scores


def score_inventory(
    db: duckdb.DuckDBPyConnection,
    inventory_dir: Path | None,
    feature_source: Path,
    month: str,
    cutoff: date,
    fields: str,
    joins: str,
    feature_count: int,
    models: dict[str, lgb.Booster],
    threads: int,
) -> tuple[float, int]:
    if inventory_dir is None or not (inventory_dir / f"{month}.parquet").is_file():
        return 0.0, 0
    following = month_end(month)
    files = [
        str(path)
        for key in (month, following.isoformat()[:7])
        if (path := inventory_dir / f"{key}.parquet").is_file()
    ]
    # 실제 정각 재고를 두 시점에서 모두 관측한 행을 평가합니다.
    # 대여·반납 정답의 유무는 재고 평가 표본을 결정하지 않습니다.
    batches = db.sql(
        f"""
        WITH stock AS (
            SELECT station_no, observed_at_kst, max(stock_count) AS stock_count
            FROM read_parquet(?)
            WHERE observed_at_kst >= ?::DATE AND observed_at_kst <= ?::DATE
              AND stock_count >= 0
            GROUP BY station_no, observed_at_kst HAVING count(DISTINCT stock_count) = 1
        )
        SELECT {fields}, s0.stock_count, s1.stock_count
        FROM read_parquet(?) x
        JOIN stock s0 ON s0.station_no=x.station_no
            AND s0.observed_at_kst=x.prediction_at_kst
        JOIN stock s1 ON s1.station_no=x.station_no
            AND s1.observed_at_kst=x.prediction_at_kst + INTERVAL '1 hour'
        {joins}
        WHERE x.prediction_at_kst >= ?::DATE AND x.prediction_at_kst < ?::DATE
          AND x.prediction_at_kst <= ?::DATE - INTERVAL '60 minutes'
          AND date_trunc('hour', x.prediction_at_kst)=x.prediction_at_kst
        """,
        params=[
            files,
            f"{month}-01",
            following,
            str(feature_source),
            f"{month}-01",
            following,
            cutoff,
        ],
    )
    scores = {}
    for batch in batches.to_arrow_reader(BATCH_ROWS):
        estimates = predict(models, feature_batch(batch, feature_count), threads)
        current = batch.column(feature_count).to_numpy(zero_copy_only=False)
        actual = batch.column(feature_count + 1).to_numpy(zero_copy_only=False)
        expected = np.maximum(
            current
            + estimates["return_0_30"]
            + estimates["return_30_60"]
            - estimates["rental_0_30"]
            - estimates["rental_30_60"],
            0,
        )
        add_errors(scores, "inventory_60", actual, expected)
    return scores.get("inventory_60", (0.0, 0))


def summarize(
    scores: dict[str, tuple[float, int]],
) -> dict[str, dict[str, float | int | None]]:
    result = {}
    for key in METRICS:
        absolute_error, count = scores.get(key, (0.0, 0))
        result[key] = {
            "mae": absolute_error / count if count else None,
            "samples": count,
        }
    return result
