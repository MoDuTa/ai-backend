"""한 대여소의 월 전체 시계열을 한 배치에 보관한다."""

from collections.abc import Callable
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import station_batch_size


def write_station_batches(
    db: duckdb.DuckDBPyConnection,
    output: Path,
    stations: list[str],
    query: str,
    parameters: Callable[[str, str], list],
) -> None:
    """SQL과 동일한 문자열 순서로 정렬한 고유 번호의 양 끝을 바인딩한다."""
    size = station_batch_size()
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
    finally:
        if writer is not None:
            writer.close()
