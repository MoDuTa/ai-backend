"""한 대여소의 월 전체 시계열을 한 배치에 보관한다."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import station_batch_size


@dataclass(frozen=True)
class BatchProgress:
    completed: int
    total: int
    batch_size: int

    @property
    def fraction(self) -> float:
        return self.completed / self.total

    @property
    def label(self) -> str:
        completed = (self.completed + self.batch_size - 1) // self.batch_size
        batches = (self.total + self.batch_size - 1) // self.batch_size
        return (
            f"대여소 {self.completed:,}/{self.total:,}곳 · "
            f"{completed}/{batches} 배치 완료 · {int(self.fraction * 100)}%"
        )


BatchCallback = Callable[[BatchProgress], None]


def write_station_batches(
    db: duckdb.DuckDBPyConnection,
    output: Path,
    stations: list[str],
    query: str,
    parameters: Callable[[str, str], list],
    *,
    batch_progress: BatchCallback | None = None,
) -> None:
    """SQL과 동일한 문자열 순서로 정렬한 고유 번호의 양 끝을 바인딩한다."""
    size = station_batch_size()
    if batch_progress and stations:
        batch_progress(BatchProgress(0, len(stations), size))
    writer = None
    try:
        # 유효한 거래가 한 건도 없는 경우에도 빈 정답 파일의 스키마가 필요하다.
        for index in range(0, max(1, len(stations)), size):
            group = stations[index : index + size]
            args = parameters(group[0], group[-1]) if group else parameters("", "")
            with db.sql(query, params=args).to_arrow_reader(100_000) as rows:
                if writer is None:
                    writer = pq.ParquetWriter(output, rows.schema, compression="zstd")
                for batch in rows:
                    writer.write_batch(batch)
            if batch_progress and group:
                batch_progress(BatchProgress(index + len(group), len(stations), size))
    finally:
        if writer is not None:
            writer.close()
