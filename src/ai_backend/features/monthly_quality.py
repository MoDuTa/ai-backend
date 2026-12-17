"""Validate monthly parquet keys and summarize the coverage usable for training."""

import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.training.daejeon_policy import LONG_TARGETS

KEYS = ("station_no", "prediction_at_kst")


def quote_column(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def check_keys(
    db: duckdb.DuckDBPyConnection, path: Path, start: date, end: date
) -> None:
    rows = db.execute(
        """
        SELECT station_no, prediction_at_kst FROM read_parquet(?)
        WHERE station_no IS NULL OR trim(station_no::VARCHAR) = ''
           OR prediction_at_kst IS NULL OR prediction_at_kst < ? OR prediction_at_kst >= ?
           OR date_trunc('minute', prediction_at_kst) != prediction_at_kst
           OR minute(prediction_at_kst) % 10 != 0
        LIMIT 1
        """,
        [str(path), start, end],
    ).fetchall()
    if rows:
        raise ValueError(
            f"{path.name}: 대상 월 10분 구간에서 유효하지 않은 키 {rows[0]}"
        )
    rows = db.execute(
        """
        SELECT station_no, prediction_at_kst FROM read_parquet(?)
        GROUP BY station_no, prediction_at_kst HAVING count(*) > 1 LIMIT 1
        """,
        [str(path)],
    ).fetchall()
    if rows:
        raise ValueError(f"{path.name}: 중복 대여소·시각 키 {rows[0]}")


def inspect_quality(
    db: duckdb.DuckDBPyConnection, features: Path, targets: Path, start: date, end: date
) -> dict:
    check_keys(db, features, start, end)
    check_keys(db, targets, start, end)
    feature_columns = [key for key in pq.read_schema(features).names if key not in KEYS]
    observed = ", ".join(f"count({quote_column(key)})" for key in feature_columns)
    projection = f", {observed}" if observed else ""
    [(rows, stations, feature_days, *valid)] = db.execute(
        f"""
        SELECT count(*), count(DISTINCT station_no), list(DISTINCT prediction_at_kst::DATE)
               {projection}
        FROM read_parquet(?)
        """,
        [str(features)],
    ).fetchall()
    target_columns = tuple(GROUP_OUTPUT_COLUMNS["rentals"])
    schema = set(pq.read_schema(targets).names)
    extended = bool(schema.intersection(LONG_TARGETS))
    if extended:
        if not schema.issuperset(LONG_TARGETS):
            raise ValueError("60~120분 대여·반납 정답이 모두 필요합니다.")
        target_columns += LONG_TARGETS
    totals = ", ".join(f"count({quote_column(key)})" for key in target_columns)
    if extended:
        complete = " AND ".join(f"{quote_column(key)} IS NOT NULL" for key in target_columns)
        totals += f", countif({complete})"
    any_valid = " OR ".join(
        f"{quote_column(key)} IS NOT NULL" for key in target_columns
    )
    [(matched, target_days, *valid_targets)] = db.execute(
        f"""
        SELECT count(*), list(DISTINCT t.prediction_at_kst::DATE) FILTER (WHERE {any_valid}),
               {totals}
        FROM read_parquet(?) AS f JOIN read_parquet(?) AS t USING (station_no, prediction_at_kst)
        """,
        [str(features), str(targets)],
    ).fetchall()
    common = valid_targets.pop() if extended else None
    if not rows or not any(valid_targets):
        raise ValueError("대여소·시각에 연결할 수 있는 유효한 학습 정답이 없습니다.")
    days = {start + timedelta(days=offset) for offset in range((end - start).days)}
    return {
        "key_check": "passed",
        "feature_rows": rows,
        "stations": stations,
        "target_rows": pq.read_metadata(targets).num_rows,
        "matched_target_rows": matched,
        **({"complete_120m_rows": common} if extended else {}),
        "missing_feature_days": sorted(
            day.isoformat() for day in days - set(feature_days)
        ),
        "missing_target_days": sorted(
            day.isoformat() for day in days - set(target_days or [])
        ),
        "feature_missing": {
            key: {"count": rows - count, "pct": 100 * (rows - count) / rows}
            for key, count in zip(feature_columns, valid, strict=True)
        },
        "target_coverage": {
            key: {"count": count, "pct": 100 * count / rows}
            for key, count in zip(target_columns, valid_targets, strict=True)
        },
    }


def read_report(path: Path, *, preserve_io: bool = False) -> dict:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        if preserve_io:
            raise
        return {}
    except ValueError:
        return {}
    return report if isinstance(report, dict) else {}


def read_quality(path: Path, *, preserve_io: bool = False) -> dict | None:
    report = read_report(path, preserve_io=preserve_io)
    if report.get("key_check") != "passed":
        return None
    if not (
        all(
            isinstance(report.get(key), int)
            for key in ("stations", "matched_target_rows")
        )
        and all(
            isinstance(report.get(key), list)
            for key in ("missing_feature_days", "missing_target_days")
        )
        and isinstance(report.get("dataset_id"), str)
    ):
        return None
    for key in ("target_coverage", "feature_missing"):
        rows = report.get(key)
        if not isinstance(rows, dict) or not all(
            isinstance(row, dict)
            and isinstance(row.get("pct"), (int, float))
            and isinstance(row.get("count"), int)
            for row in rows.values()
        ):
            return None
    return report
