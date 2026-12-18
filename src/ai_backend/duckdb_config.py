"""Resource settings for the pipeline's DuckDB connections."""

import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory

from ai_backend.scratch import scratch_root


def duckdb_memory_limit() -> str:
    return os.environ.get("MODUTA_DUCKDB_MEMORY_LIMIT", "").strip() or "2GB"


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip() or str(default)
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{name} 값은 1 이상의 정수여야 합니다.")
    return int(value)


def station_batch_size() -> int:
    return _positive_int("MODUTA_STATION_BATCH_SIZE", 100)


def monthly_config(temp_directory=None) -> dict:
    """월별 입력 확인과 생성에 동일한 연결별 메모리 한도를 사용한다."""
    config = {
        "memory_limit": duckdb_memory_limit(),
        "threads": _positive_int("MODUTA_DUCKDB_THREADS", 2),
        "preserve_insertion_order": False,
    }
    if temp_directory is not None:
        config["temp_directory"] = str(temp_directory)
    return config


@contextmanager
def monthly_input_connection():
    """입력 확인 연결마다 별도 임시 폴더를 만들고 연결을 닫은 뒤 정리한다."""
    import duckdb

    with (
        TemporaryDirectory(prefix="moduta-input-", dir=scratch_root()) as scratch,
        duckdb.connect(config=monthly_config(scratch)) as db,
    ):
        yield db
