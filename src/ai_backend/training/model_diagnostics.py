"""저장 모델의 진단용 집계. 개별 대여소 행과 예측값은 내보내지 않는다."""

from collections.abc import Callable

import duckdb
import numpy as np
import pyarrow as pa

from ai_backend.training.model_c_data import KEYS, identifier
from ai_backend.training.model_c_metrics import nonnegative_estimates

SAMPLE_ROWS = 4096


def sample_split(
    db: duckdb.DuckDBPyConnection, files: list[str], columns: tuple[str, ...] = KEYS
) -> pa.Table:
    """이미 경계 검사를 마친 월에서 같은 수까지 뽑아 특정 월로 쏠리지 않게 한다."""
    projection = ", ".join(identifier(name) for name in columns)
    limit = max(1, SAMPLE_ROWS // len(files))
    parts = []
    for path in files:
        # 시각과 대여소를 해시해 물리적 행 순서·셔플과 무관한 고정 표본을 얻는다.
        rows = db.sql(
            f"""
            SELECT {projection} FROM read_parquet(?)
            ORDER BY hash(station_no, prediction_at_kst), station_no, prediction_at_kst
            LIMIT ?
            """,
            params=[str(path), limit],
        ).to_arrow_table()
        parts.append(rows)
    return pa.concat_tables(parts, promote_options="permissive")


def importance(model, algorithm: str, columns, threads: int) -> tuple[int, str, dict]:
    """트리 모델별 중요도를 모델 안에서 100% 기준으로 정규화한다."""
    if algorithm == "lightgbm":
        rounds = model.current_iteration()
        method = "gain"
        raw = model.feature_importance(importance_type="gain")
    elif algorithm == "xgboost":
        rounds = model.num_boosted_rounds()
        method = "total_gain"
        gains = model.get_score(importance_type=method)
        raw = [gains.get(name, 0) for name in columns]
    elif algorithm == "catboost":
        rounds = model.tree_count_
        method = "PredictionValuesChange"
        raw = model.get_feature_importance(type=method, thread_count=threads)
    else:
        rounds = len(model.estimators_)
        method = "impurity_decrease"
        raw = model.feature_importances_
    weights = np.asarray(raw, dtype=float)
    if len(weights) != len(columns) or not np.isfinite(weights).all():
        return rounds, method, {}
    weights = np.maximum(weights, 0)
    if not weights.sum():
        return rounds, method, {}
    ratios = weights / weights.sum() * 100
    return (
        rounds,
        method,
        {
            columns[i]: float(ratios[i])
            for i in np.argsort(-ratios, kind="stable")[:20]
            if ratios[i] > 0
        },
    )


class TrainingDiagnostics:
    """정식 검증에서 읽은 모델을 하나씩 재사용한다. 모델 자체는 보관하지 않는다."""

    def __init__(self, data, algorithm: str, threads: int):
        self.data = data
        self.algorithm = algorithm
        self.threads = threads
        self.samples = {}
        self.targets = {}

    def measure(self, target: str, model, scorer: Callable) -> None:
        if target in self.targets:
            return
        rounds, method, top = importance(
            model, self.algorithm, self.data.columns, self.threads
        )
        row = {"method": method, "importance": top, "rounds": rounds, "curve": []}
        self.targets[target] = row
        db = self.data.db
        if not self.samples:
            # 정렬 키는 DuckDB 안에서만 쓴다. 다른 실험의 피처나 가중치를
            # Arrow로 옮기지 않고 현재 실험의 모든 타깃이 같은 표본을 공유한다.
            columns = (*self.data.columns, *self.data.horizon.target_columns)
            self.samples = {
                "train": sample_split(db, self.data.train_files, columns),
                "validation": sample_split(
                    db, [self.data.staged[m] for m in self.data.validation_features], columns
                ),
            }
        # 각 반복 지점에 같은 키·정답과 실제 서비스의 범주 변환을 적용한다.
        batches = {}
        full = scorer({target: model})
        for split, sample in self.samples.items():
            db.register("diagnostic_rows", sample)
            try:
                label = f"x.target_{target}"
                table = (
                    db.sql(
                        f"SELECT {full.fields}, {label} FROM diagnostic_rows x {full.joins} "
                        f"WHERE {label} IS NOT NULL"
                    )
                    .to_arrow_table()
                    .combine_chunks()
                )
            finally:
                db.unregister("diagnostic_rows")
            row[split + "_n"] = table.num_rows
            if table.num_rows:
                batches[split] = table.to_batches()[0]
        for step in np.unique(np.linspace(1, rounds, min(10, rounds), dtype=int)):
            point = {"round": int(step)}
            engine = (
                full
                if step == rounds
                else scorer({target: model}, tree_limit=int(step))
            )
            for split, batch in batches.items():
                actual = batch.column(engine.count).to_numpy(zero_copy_only=False)
                prediction = nonnegative_estimates(engine, batch)[target]
                point[split] = float(np.abs(actual - prediction).mean())
            row["curve"].append(point)
