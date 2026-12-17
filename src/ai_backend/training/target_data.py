"""단일 타깃 학습 입력. 검증 데이터나 MLflow 세션은 워커에 전달하지 않는다."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryFile

import duckdb
import numpy as np
import pyarrow as pa

from ai_backend.scratch import check_space, scratch_root
from ai_backend.training.model_c_data import BATCH_ROWS, encoded_sql
from ai_backend.training.model_c_metrics import feature_batch
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon


@dataclass(frozen=True, kw_only=True)
class TargetData:
    db: duckdb.DuckDBPyConnection
    columns: tuple[str, ...]
    train_files: list[str]
    training_rows: dict[str, int]
    encoding: dict[str, list[str]]
    categorical: list[str]
    horizon: PredictionHorizon = DEFAULT_HORIZON

    @property
    def encoded_projection(self) -> tuple[str, str]:
        return encoded_sql(self.columns, self.encoding)

    def training_batches(self, target: str) -> pa.RecordBatchReader:
        """Stream encoded features and observed labels for one regression target."""
        if target not in self.horizon.targets:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        fields, joins = self.encoded_projection
        rows = self.db.sql(
            f"SELECT {fields}, x.target_{target} FROM read_parquet(?) x {joins} "
            f"WHERE x.target_{target} IS NOT NULL",
            params=[self.train_files],
        )
        return rows.to_arrow_reader(BATCH_ROWS)

    @contextmanager
    def training_matrix(
        self, target: str, *, label_dtype: type = np.float32
    ) -> Iterator[tuple[np.memmap, np.memmap]]:
        """Stage one target on disk, using the same category codes as validation."""
        if target not in self.horizon.targets:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        count = self.training_rows[target]
        if count == 0:
            raise ValueError(f"{target} 학습에 사용할 정답이 없습니다.")
        width = len(self.columns)
        folder = scratch_root()
        row_bytes = (
            width * np.dtype(np.float32).itemsize + np.dtype(label_dtype).itemsize
        )
        check_space(folder, count * row_bytes)
        # 임시 파일은 타깃마다 닫는다. 여러 달의 배열을 RAM에 한꺼번에 쌓지 않는다.
        with TemporaryFile(dir=folder) as x_file, TemporaryFile(dir=folder) as y_file:
            matrix = np.memmap(
                x_file, mode="w+", dtype=np.float32, shape=(count, width)
            )
            labels = np.memmap(y_file, mode="w+", dtype=label_dtype, shape=(count,))
            offset = 0
            with self.training_batches(target) as batches:
                for batch in batches:
                    end = offset + batch.num_rows
                    if end > count:
                        raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
                    matrix[offset:end] = feature_batch(batch, width)
                    labels[offset:end] = batch.column(width).to_numpy(
                        zero_copy_only=False
                    )
                    offset = end
            if offset != count:
                raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
            yield matrix, labels
