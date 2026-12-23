"""Validate monthly parquet keys and summarize the coverage usable for training."""

import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import station_batch_size
from ai_backend.storage.filesystem import CheckedFile
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

KEYS = ("station_no", "prediction_at_kst")


def quote_column(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def check_keys(
    db: duckdb.DuckDBPyConnection, path: Path, start: date, end: date
) -> list[tuple[str, str]]:
    """키를 검사하고 동일 대여소가 갈라지지 않는 범위를 반환한다."""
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
    stations = db.execute(
        "SELECT DISTINCT station_no FROM read_parquet(?) ORDER BY 1", [str(path)]
    ).fetchall()
    ranges = []
    size = station_batch_size()
    for i in range(0, len(stations), size):
        group = stations[i : i + size]
        low, high = group[0][0], group[-1][0]
        duplicate = db.execute(
            """
            SELECT station_no, prediction_at_kst FROM read_parquet(?)
            WHERE station_no BETWEEN ? AND ?
            GROUP BY station_no, prediction_at_kst HAVING count(*) > 1 LIMIT 1
            """,
            [str(path), low, high],
        ).fetchone()
        if duplicate:
            raise ValueError(f"{path.name}: 중복 대여소·시각 키 {duplicate}")
        ranges.append((low, high))
    return ranges


def inspect_quality(
    db: duckdb.DuckDBPyConnection,
    features: Path,
    targets: Path,
    start: date,
    end: date,
    *,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> dict:
    ranges = check_keys(db, features, start, end)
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
    days = {start + timedelta(days=offset) for offset in range((end - start).days)}
    return {
        "key_check": "passed",
        "feature_rows": rows,
        "stations": stations,
        "missing_feature_days": sorted(day.isoformat() for day in days - set(feature_days)),
        "feature_missing": {
            key: {"count": rows - count, "pct": 100 * (rows - count) / rows}
            for key, count in zip(feature_columns, valid, strict=True)
        },
        **target_quality(db, features, targets, start, end, horizon, rows, ranges),
    }


def target_quality(db, features, targets, start, end, horizon, rows, ranges=None, *, estimate_marker=None):
    if ranges is None:
        ranges = check_keys(db, features, start, end)
    check_keys(db, targets, start, end)
    extended = horizon.max_minutes == 120
    target_columns = horizon.target_columns
    actual = {key for key in pq.read_schema(targets).names if key.startswith("target_")}
    if actual != set(target_columns):
        raise ValueError("최대 예측 시간과 정답 열 구성이 일치하지 않습니다.")
    totals = ", ".join(f"count({quote_column(key)})" for key in target_columns)
    if extended:
        complete = " AND ".join(f"{quote_column(key)} IS NOT NULL" for key in target_columns)
        totals += f", count(*) FILTER (WHERE {complete})"
    windows = {}
    if estimate_marker:
        for lo, hi in horizon.intervals:
            key = f"{lo}_{hi}"
            windows[key] = 0
            marker = f"t.{estimate_marker}_{key}"
            test = f"{marker} > 0" if estimate_marker == "estimated_slots" else f"{marker} IS NOT NULL"
            totals += f", count(*) FILTER (WHERE {test})"
    any_valid = " OR ".join(
        f"{quote_column(key)} IS NOT NULL" for key in target_columns
    )
    # 추정 0건을 포함하면 정답도 한 달에 천만 행이 넘을 수 있다.
    # 서로 겹치지 않는 피처 범위별로 검사하고 유효 날짜는 합집합으로 구한다.
    matched = 0
    target_days = set()
    valid_targets = [0] * (len(target_columns) + int(extended))
    for low, high in ranges:
        [(count, dates, *counts)] = db.execute(
            f"""
            SELECT count(*), list(DISTINCT t.prediction_at_kst::DATE) FILTER (WHERE {any_valid}),
                   {totals}
            FROM read_parquet(?) AS f JOIN read_parquet(?) AS t USING (station_no, prediction_at_kst)
            WHERE f.station_no BETWEEN ? AND ?
            """,
            [str(features), str(targets), low, high],
        ).fetchall()
        matched += count
        target_days.update(dates or [])
        for index, key in enumerate(windows, len(valid_targets)):
            windows[key] += counts[index]
        for index, value in enumerate(counts[:len(valid_targets)]):
            valid_targets[index] += value
    common = valid_targets.pop() if extended else None
    if not rows or not any(valid_targets):
        raise ValueError("대여소·시각에 연결할 수 있는 유효한 학습 정답이 없습니다.")
    days = {start + timedelta(days=offset) for offset in range((end - start).days)}
    return {
        **({"estimated_target_windows": windows} if windows else {}),
        "target_rows": pq.read_metadata(targets).num_rows,
        "matched_target_rows": matched,
        **({"complete_120m_rows": common} if extended else {}),
        "missing_target_days": sorted(
            day.isoformat() for day in days - target_days
        ),
        "target_coverage": {
            key: {"count": count, "pct": 100 * count / rows}
            for key, count in zip(target_columns, valid_targets, strict=True)
        },
    }


def feature_coverage(db, path, schema):
    """행 누락과 개별 값 누락을 구별한다. 묶음 건수는 값이 하나라도 있는 행이다."""
    from ai_backend.features.unified import digest

    groups = {k: v for k, v in schema["groups"].items() if k != "stations"}
    columns = [name for names in groups.values() for name in names]
    counts = [f"count({quote_column(name)})" for name in columns]
    for names in groups.values():
        condition = " OR ".join(f"{quote_column(n)} IS NOT NULL" for n in names)
        counts.append(f"count(*) FILTER (WHERE {condition})")
    days = db.execute(
        f"SELECT prediction_at_kst::DATE, count(*), {', '.join(counts)} "
        "FROM read_parquet(?) GROUP BY 1 ORDER BY 1", [str(path)]
    ).fetchall()
    def summarize(i):
        return {
            "valid": sum(row[i] for row in days),
            "missing_days": [row[0].isoformat() for row in days if not row[i]],
            "partial_days": [row[0].isoformat() for row in days if 0 < row[i] < row[1]],
        }
    return {
        "schema_id": digest(schema),
        "column_coverage": {n: summarize(i) for i, n in enumerate(columns, 2)},
        "group_coverage": {k: summarize(i) for i, k in enumerate(groups, 2 + len(columns))},
    }


def read_report_strict(path: Path | CheckedFile) -> dict:
    """유효한 빈 객체와 읽기·파싱 실패를 구분해야 하는 호출에 사용한다."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError("명세는 JSON 객체여야 합니다.")
    return report


def read_report(path: Path | CheckedFile, *, preserve_io: bool = False) -> dict:
    try:
        return read_report_strict(path)
    except OSError:
        if preserve_io:
            raise
        return {}
    except (ValueError, TypeError):
        return {}


def read_quality(path: Path, *, preserve_io: bool = False) -> dict | None:
    return validated_quality(read_report(path, preserve_io=preserve_io))


def validated_quality(report: dict) -> dict | None:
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
