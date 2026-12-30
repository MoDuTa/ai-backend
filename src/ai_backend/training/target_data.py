"""단일 타깃 학습 입력. 검증 데이터나 MLflow 세션은 워커에 전달하지 않는다."""

from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from tempfile import TemporaryFile

import duckdb
import numpy as np
import pyarrow as pa

from ai_backend.scratch import check_space, scratch_root
from ai_backend.training.daejeon_policy import WEIGHTED
from ai_backend.training.model_c_data import BATCH_ROWS, encoded_sql, feature_batch_rows
from ai_backend.training.model_c_metrics import fill_feature_batch
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.seoul_weight import ESTIMATED_TARGET_BASIS, checked_weight
from ai_backend.training.tuning_control import StopCheck


@dataclass(frozen=True, kw_only=True)
class TargetData:
    db: duckdb.DuckDBPyConnection
    columns: tuple[str, ...]
    train_files: list[str]
    training_rows: dict[str, int]
    encoding: dict[str, list[str]]
    categorical: list[str]
    horizon: PredictionHorizon = DEFAULT_HORIZON
    target_basis: str = ""
    seoul_weight: float = 1.0
    check_stop: StopCheck | None = None
    on_stage: Callable[[str, str], None] | None = None
    on_monitor_seconds: Callable[[float], None] | None = None

    @property
    def encoded_projection(self) -> tuple[str, str]:
        return encoded_sql(self.columns, self.encoding)

    def weight_sql(self, target: str) -> str:
        """두 방향은 한 구간의 추정 칸을 공유한다. 검증 SQL에는 사용하지 않는다."""
        if target not in self.horizon.targets:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        interval = target.split("_", 1)[1]
        factor = checked_weight(
            self.seoul_weight, estimated=self.target_basis == ESTIMATED_TARGET_BASIS
        )
        if self.target_basis == WEIGHTED:
            return ", x.weight_" + interval
        if factor == 1:
            return ""
        # 같은 구간에 추정 칸이 여러 개 있어도 한 번만 적용한다.
        return (
            f", IF(x.last_estimate_{interval} IS NULL, 1.0, {factor})::FLOAT"
            f" AS weight_{interval}"
        )

    def training_batches(
        self, target: str, *, ordered_file: str | None = None
    ) -> pa.RecordBatchReader:
        """Stream encoded features and observed labels for one regression target."""
        if target not in self.horizon.targets:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        fields, joins = self.encoded_projection
        order = " ORDER BY x.station_no, x.prediction_at_kst" if ordered_file else ""
        rows = self.db.sql(
            f"SELECT {fields}, x.target_{target}{self.weight_sql(target)} "
            f"FROM read_parquet(?) x {joins} WHERE x.target_{target} IS NOT NULL{order}",
            params=[[ordered_file] if ordered_file else self.train_files],
        )
        return rows.to_arrow_reader(feature_batch_rows(len(self.columns), BATCH_ROWS))

    def _ordered_batches(self, target: str) -> Generator[pa.RecordBatch]:
        # 병렬 조인의 출력 순서는 일정하지 않다. 학습 월 순서를 유지하고 조인 후
        # 월별 고유 키로 정렬해 같은 행 번호의 표본을 재현한다.
        for path in self.train_files:
            if self.check_stop:
                self.check_stop()
            with self.training_batches(target, ordered_file=path) as batches:
                yield from batches

    @contextmanager
    def training_matrix(
        self, target: str, *, label_dtype: type = np.float32
    ) -> Iterator[tuple[np.memmap, np.memmap]]:
        with self.weighted_matrix(target, label_dtype=label_dtype) as (x, y, weights):
            if weights is not None:
                raise ValueError(
                    "가중치가 포함된 학습 행렬을 사용하세요."
                )
            yield x, y

    @contextmanager
    def weighted_matrix(
        self, target: str, *, label_dtype: type = np.float32, stable_order: bool = False
    ) -> Iterator[tuple[np.memmap, np.memmap, np.memmap | None]]:
        """Stage one target on disk, using the same category codes as validation."""
        if self.on_stage:
            self.on_stage("matrix", target)
        if target not in self.horizon.targets:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        if self.check_stop:
            self.check_stop(force=True)
        count = self.training_rows[target]
        if count == 0:
            raise ValueError(f"{target} 학습에 사용할 정답이 없습니다.")
        width = len(self.columns)
        folder = scratch_root()
        row_bytes = (
            width * np.dtype(np.float32).itemsize + np.dtype(label_dtype).itemsize
        )
        weighted = bool(self.weight_sql(target))
        check_space(folder, count * (row_bytes + (4 if weighted else 0)))
        # 임시 파일은 타깃마다 닫는다. 여러 달의 배열을 RAM에 한꺼번에 쌓지 않는다.
        with (
            TemporaryFile(dir=folder) as x_file,
            TemporaryFile(dir=folder) as y_file,
            TemporaryFile(dir=folder) as w_file,
        ):
            matrix = np.memmap(
                x_file, mode="w+", dtype=np.float32, shape=(count, width)
            )
            labels = np.memmap(y_file, mode="w+", dtype=label_dtype, shape=(count,))
            weights = (
                np.memmap(w_file, mode="w+", dtype=np.float32, shape=(count,))
                if weighted
                else None
            )
            offset = 0
            reader = (
                closing(self._ordered_batches(target))
                if stable_order
                else self.training_batches(target)
            )
            with reader as batches:
                for batch in batches:
                    if self.check_stop:
                        self.check_stop()
                    end = offset + batch.num_rows
                    if end > count:
                        raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
                    fill_feature_batch(batch, matrix[offset:end])
                    labels[offset:end] = batch.column(width).to_numpy(
                        zero_copy_only=False
                    )
                    if weights is not None:
                        weights[offset:end] = batch.column(width + 1).to_numpy(
                            zero_copy_only=False
                        )
                    offset = end
                    # 다음 배치나 모델이 할당되는 동안 직전 Arrow 버퍼를 붙잡지 않는다.
                    del batch
            if offset != count:
                raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
            if self.check_stop:
                self.check_stop(force=True)
            if self.on_stage:
                self.on_stage("fit", target)
            yield matrix, labels, weights
