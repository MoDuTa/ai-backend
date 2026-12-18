"""Validate and join monthly data for Model C regressors."""

import json
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from shutil import copyfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features.data_versions import file_versions
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.scratch import check_space
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    LEGACY_ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

KEYS = ("station_no", "prediction_at_kst")
TARGETS = DEFAULT_HORIZON.targets
CATEGORICAL_NUMBERS = ("weekday", "month_of_year", "season", "precipitation_type")
BATCH_ROWS = 65536
TARGET_BASIS_LABELS = {
    RECORDED_TARGET_BASIS: "기록된 10분 집계만 사용",
    CONFIRMED_TARGET_BASIS: "운영·수집이 확인된 구간 사용",
    LEGACY_ESTIMATED_TARGET_BASIS: "기록된 집계 + 확인·추정 0건 포함 (v1, 재생성 필요)",
    ESTIMATED_TARGET_BASIS: "기록된 집계 + 확인·추정 0건 포함 (v2, 기간 경계 적용)",
}


def parse_months(values: object) -> tuple[str, ...]:
    if not isinstance(values, list) or any(
        not isinstance(month, str) or not MONTH_PATTERN.fullmatch(month)
        for month in values
    ):
        raise ValueError("모델의 월 정보가 YYYY-MM 배열 형식이어야 합니다.")
    return tuple(sorted(set(values)))


def month_end(month: str) -> date:
    return (date.fromisoformat(f"{month}-01") + timedelta(days=32)).replace(day=1)


def period_cutoffs(months: tuple[str, ...]) -> dict[str, date]:
    """같은 용도로 연속 선택한 월들의 마지막 날 다음 자정을 반환한다."""
    ends = {}
    for month in sorted(months, reverse=True):
        following = month_end(month)
        ends[month] = ends.get(following.strftime("%Y-%m"), following)
    return ends


def validation_months(
    training: tuple[str, ...],
    start: str,
    end: str,
    available: set[str],
) -> tuple[str, ...]:
    if not training:
        raise ValueError("학습할 월을 선택하세요.")
    if any(not MONTH_PATTERN.fullmatch(month) for month in (*training, start, end)):
        raise ValueError("월은 YYYY-MM 형식이어야 합니다.")
    if start > end:
        raise ValueError("검증 종료 월은 시작 월 이후로 선택하세요.")
    if max(training) >= start:
        raise ValueError("학습 월은 검증 시작 월보다 앞서야 합니다.")
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = month_end(current).isoformat()[:7]
    if missing := {*training, *months} - available:
        raise ValueError(
            f"선택한 조합에 학습셋이 없는 월이 있습니다. {', '.join(sorted(missing))}"
        )
    return tuple(months)


def read_target_basis(manifest_path: Path) -> str | None:
    try:
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    basis = metadata.get("target_basis") if isinstance(metadata, dict) else None
    return basis if isinstance(basis, str) and basis in TARGET_BASIS_LABELS else None


def validate_target_basis(
    sources: dict[str, tuple[Path, Path]], months: tuple[str, ...]
) -> str:
    """학습·검증에 선택한 월이 같은 정답 기준으로 생성됐는지 확인합니다."""
    by_basis: dict[str, list[str]] = defaultdict(list)
    unknown = []
    for month in months:
        if basis := read_target_basis(sources[month][1].with_name("manifest.json")):
            by_basis[basis].append(month)
        else:
            unknown.append(month)
    if unknown:
        raise ValueError(
            f"manifest.json에서 정답 기준을 확인할 수 없는 월이 있습니다. {', '.join(unknown)}"
        )
    if len(by_basis) != 1:
        details = " / ".join(
            f"{TARGET_BASIS_LABELS[basis]} ({', '.join(group)})"
            for basis, group in by_basis.items()
        )
        raise ValueError(f"정답 기준이 다른 월은 함께 실행할 수 없습니다. {details}")
    if LEGACY_ESTIMATED_TARGET_BASIS in by_basis:
        raise ValueError("추정 0건 v1 학습셋은 기간 경계 검사를 위해 v2로 다시 생성하세요.")
    return next(iter(by_basis))


def feature_columns(paths: list[Path]) -> tuple[str, ...]:
    reference = None
    columns: tuple[str, ...] = ()
    for path in paths:
        schema = pq.read_schema(path)
        fields = {field.name: field.type for field in schema}
        if not set(KEYS).issubset(fields):
            raise ValueError(f"대여소·시각 키를 찾을 수 없습니다. {path.parent.name}")
        features = {
            name: dtype
            for name, dtype in fields.items()
            if name not in {"prediction_at_kst", "snapshot_month"}
        }
        if reference is None:
            reference = features
            columns = tuple(features)
        if features != reference:
            raise ValueError(
                f"선택한 월의 피처 열이나 자료형이 다릅니다. {path.parent.name}"
            )
        for name, dtype in features.items():
            if name in {"station_no", "holiday_name"}:
                continue
            if not (
                pa.types.is_integer(dtype)
                or pa.types.is_floating(dtype)
                or pa.types.is_boolean(dtype)
            ) or name.startswith("target_"):
                raise ValueError(f"학습에 사용할 수 없는 피처입니다. {name}")
    return columns


def snapshot_validation_sources(
    sources: dict[str, tuple[Path, Path]], months: tuple[str, ...], scratch: Path
) -> dict[str, tuple[Path, Path]]:
    """검증 지표 계산과 버전 기록에 공통으로 쓸 월별 입력을 로컬에 보관합니다."""
    check_space(
        scratch, sum(path.stat().st_size for month in months for path in sources[month])
    )
    snapshots = {}
    for month in months:
        source = sources[month]
        manifest = source[1].with_name("manifest.json")
        has_manifest = manifest.is_file()
        inputs = (*source, manifest) if has_manifest else source
        versions = file_versions(inputs)
        folder = scratch / month
        folder.mkdir()
        for path in inputs:
            copyfile(path, folder / path.name)
        if manifest.is_file() != has_manifest or file_versions(inputs) != versions:
            raise ValueError(
                f"검증 입력 복사 중 {month} 학습셋이 변경됐습니다. 다시 실행하세요."
            )
        snapshots[month] = (folder / source[0].name, folder / source[1].name)
    return snapshots


def stage_month(
    db: duckdb.DuckDBPyConnection,
    source: tuple[Path, Path],
    output: Path,
    month: str,
    cutoff: date,
    columns: tuple[str, ...],
    *,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> dict[str, int]:
    features, targets = source
    deadlines = horizon.target_end_minutes
    target_cols = tuple(deadlines)
    existing = set(pq.read_schema(targets).names)
    if not {*KEYS, *target_cols}.issubset(existing):
        raise ValueError(f"모델 C 정답 열을 찾을 수 없습니다. {month}")
    projection = ", ".join(f"f.{identifier(name)}" for name in columns)
    basis = read_target_basis(targets.with_name("manifest.json"))
    markers = {f"last_estimate_{lo}_{hi}" for lo, hi in horizon.intervals}
    guarded = basis == ESTIMATED_TARGET_BASIS
    if basis == LEGACY_ESTIMATED_TARGET_BASIS or (guarded and not markers <= existing):
        raise ValueError(f"{month} 추정 0건 기간 경계 검사용 정답을 다시 생성하세요.")
    if not guarded and markers & existing:
        raise ValueError(f"{month} 추정 0건 정답과 manifest.json의 기준이 다릅니다.")

    # 정답 구간은 [시작, 끝)이므로 끝이 다음 기간의 첫 시각과 같아도 유효하다.
    # 기간 마지막 날 23:20에는 0~30분만 남기고 30~60분부터는 NULL로 둔다.
    boundary = datetime.combine(cutoff, time.min)
    # 각 구간의 마지막 추정 칸이 참조한 4주 뒤 시각도 같은 분할 안에 있어야 한다.
    # 경계에 걸린 구간만 제외하고 같은 행의 다른 구간과 실측 0건은 보존한다.
    params = []
    expressions = []
    for name, minutes in deadlines.items():
        condition = "f.prediction_at_kst <= ?::TIMESTAMP"
        params.append(boundary - timedelta(minutes=minutes))
        if guarded:
            marker = "y.last_estimate_" + name.split("_", 2)[2]
            condition += f" AND ({marker} IS NULL OR {marker} < ?::TIMESTAMP)"
            params.append(boundary - timedelta(weeks=4))
        expressions.append(f"CASE WHEN {condition} THEN y.{name} END AS {name}")
    observations = ", ".join(expressions)
    has_label = " OR ".join(f"{name} IS NOT NULL" for name in target_cols)
    db.sql(
        f"""
        WITH masked AS (
            SELECT {projection}, f.prediction_at_kst, {observations}
            FROM read_parquet(?) f
            JOIN read_parquet(?) y USING (station_no, prediction_at_kst)
            WHERE f.prediction_at_kst >= ?::DATE AND f.prediction_at_kst < ?::DATE
        )
        SELECT * FROM masked WHERE {has_label}
        """,
        params=[
            *params,
            str(features),
            str(targets),
            f"{month}-01",
            month_end(month),
        ],
    ).write_parquet(str(output), compression="zstd")
    if db.execute(
        """SELECT 1 FROM read_parquet(?) GROUP BY station_no, prediction_at_kst
           HAVING count(*) > 1 LIMIT 1""",
        [str(output)],
    ).fetchall():
        raise ValueError(f"피처 또는 정답에 중복된 대여소·시각 키가 있습니다. {month}")
    counts = db.execute(
        "SELECT "
        + ", ".join(f"count({name})" for name in target_cols)
        + " FROM read_parquet(?)",
        [str(output)],
    ).fetchall()
    return dict(zip(horizon.targets, counts[0], strict=True))


def identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_encoding(
    db: duckdb.DuckDBPyConnection,
    files: list[str],
    columns: tuple[str, ...],
) -> dict[str, list[str]]:
    encoding = {}
    for key in ("station_no", "holiday_name"):
        if key not in columns:
            continue
        values = db.execute(
            f"SELECT DISTINCT {key}::VARCHAR AS label FROM read_parquet(?) "
            f"WHERE {key} IS NOT NULL ORDER BY label",
            [files],
        ).fetchall()
        encoding[key] = [row[0] for row in values]
    install_encoding(db, encoding)
    return encoding


def install_encoding(
    db: duckdb.DuckDBPyConnection, encoding: dict[str, list[str]]
) -> None:
    """Restore the same category codes used for training."""
    for key, labels in encoding.items():
        if key not in {"station_no", "holiday_name"}:
            raise ValueError(f"지원하지 않는 범주 코드 열입니다. {key}")
        db.execute(
            f"CREATE OR REPLACE TEMP TABLE code_{key}(label VARCHAR, code FLOAT)"
        )
        if labels:
            db.executemany(
                f"INSERT INTO code_{key} VALUES (?, ?)",
                list(zip(labels, range(len(labels)))),
            )


def encoded_sql(
    columns: tuple[str, ...], encoding: dict[str, list[str]]
) -> tuple[str, str]:
    fields, joins = [], []
    for name in columns:
        quoted = identifier(name)
        if name in encoding:
            joins.append(
                f"LEFT JOIN code_{name} ON x.{quoted}::VARCHAR=code_{name}.label"
            )
            fields.append(f"code_{name}.code AS {quoted}")
        else:
            fields.append(f"x.{quoted}::FLOAT AS {quoted}")
    return ", ".join(fields), " ".join(joins)
