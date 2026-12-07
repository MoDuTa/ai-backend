"""Resource settings for the pipeline's DuckDB connections."""

import os


def duckdb_memory_limit() -> str:
    return os.environ.get("MODUTA_DUCKDB_MEMORY_LIMIT", "").strip() or "2GB"
