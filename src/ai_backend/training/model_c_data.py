"""Validate and join monthly data for the four Model C regressors."""

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from shutil import copyfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features.data_versions import file_versions
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.scratch import check_space
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)

KEYS = ("station_no", "prediction_at_kst")
TARGETS = ("rental_0_30", "return_0_30", "rental_30_60", "return_30_60")
CATEGORICAL_NUMBERS = ("weekday", "month_of_year", "season", "precipitation_type")
BATCH_ROWS = 65536
TARGET_BASIS_LABELS = {
    RECORDED_TARGET_BASIS: "기록된 10분 집계만 사용",
    CONFIRMED_TARGET_BASIS: "운영·수집이 확인된 구간 사용",
    ESTIMATED_TARGET_BASIS: "기록된 집계 + 확인·추정 0건 포함 (v1)",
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
    region: str = SEOUL,
) -> dict[str, int]:
    features, targets = source
    target_cols = [f"target_{target}" for target in TARGETS]
    target_schema = pq.read_schema(targets)
    existing = set(target_schema.names)
    if not {*KEYS, *target_cols}.issubset(existing):
        raise ValueError(f"모델 C 정답 열을 찾을 수 없습니다. {month}")
    projection = ", ".join(f"f.{identifier(name)}" for name in columns)
    # 서울은 기존 60분 공통 표본을 유지한다. 타슈는 분할 마지막 23:30에도
    # 첫 30분 정답이 유효하므로 뒤 구간만 NULL로 가린 뒤 타깃별로 센다.
    if region == DAEJEON:
        for schema in (pq.read_schema(features), target_schema):
            dtype = schema.field("station_no").type
            if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                raise ValueError(f"타슈 대여소 번호는 ST로 시작하는 문자열이어야 합니다. {month}")
    horizon = 30 if region == DAEJEON else 60
    observations = ", ".join(
        f"CASE WHEN f.prediction_at_kst <= $5::DATE - INTERVAL '60 minutes' "
        f"THEN y.{name} END AS {name}"
        if region == DAEJEON and name.endswith("_30_60")
        else f"y.{name}"
        for name in target_cols
    )
    has_label = " OR ".join(f"{name} IS NOT NULL" for name in target_cols)
    db.sql(
        f"""
        SELECT * FROM (
            SELECT {projection}, f.prediction_at_kst, {observations}
            FROM read_parquet($1) f
            JOIN read_parquet($2) y USING (station_no, prediction_at_kst)
            WHERE f.prediction_at_kst >= $3::DATE AND f.prediction_at_kst < $4::DATE
              AND f.prediction_at_kst <= $5::DATE - INTERVAL '{horizon} minutes'
        ) WHERE {has_label}
        """,
        params=[str(features), str(targets), f"{month}-01", month_end(month), cutoff],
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
        + (", countif(NOT regexp_full_match(station_no, 'ST[0-9]+'))" if region == DAEJEON else "")
        + " FROM read_parquet(?)",
        [str(output)],
    ).fetchall()[0]
    if region == DAEJEON and counts[-1]:
        raise ValueError(f"타슈 대여소 번호 형식을 확인하세요. {month}")
    return dict(zip(TARGETS, counts[:len(TARGETS)], strict=True))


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
        db.execute(f"CREATE TEMP TABLE code_{key}(label VARCHAR, code FLOAT)")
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
