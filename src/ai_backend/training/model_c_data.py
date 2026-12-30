"""Validate and join monthly data for Model C regressors."""

import json
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from shutil import copyfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features import target_bundle
from ai_backend.features.data_versions import file_versions
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.scratch import check_space
from ai_backend.training import daejeon_policy
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    LEGACY_ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.tuning_control import StopCheck

KEYS = ("station_no", "prediction_at_kst")
TEXT_CATEGORIES = ("station_no", "model_station_id", "holiday_name")
TARGETS = DEFAULT_HORIZON.targets
CATEGORICAL_NUMBERS = ("weekday", "month_of_year", "season", "precipitation_type")
BATCH_ROWS = 65536
# 한 번에 변환할 float32 피처 배열의 목표 상한. 모델과 Arrow 버퍼는 별도다.
FEATURE_BATCH_BYTES = 16 * 1024 * 1024
TARGET_BASIS_LABELS = {
    **daejeon_policy.LABELS,
    RECORDED_TARGET_BASIS: "기록된 10분 집계만 사용",
    CONFIRMED_TARGET_BASIS: "운영·수집이 확인된 구간 사용",
    LEGACY_ESTIMATED_TARGET_BASIS: "기록된 집계 + 확인·추정 0건 포함 (v1, 재생성 필요)",
    ESTIMATED_TARGET_BASIS: "기록된 집계 + 확인·추정 0건 포함 (v2, 기간 경계 적용)",
}


def feature_batch_rows(width: int, row_limit: int = BATCH_ROWS) -> int:
    """열이 많을 때만 배치를 줄여 학습·검증 중 큰 배열의 동시 할당을 제한한다."""
    return max(1, min(row_limit, FEATURE_BATCH_BYTES // (4 * max(1, width))))


def parse_months(values: object) -> tuple[str, ...]:
    from ai_backend.features.dataset_catalog import MONTH_PATTERN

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
    from ai_backend.features.dataset_catalog import MONTH_PATTERN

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


def read_target_basis(manifest_path: Path, policy=None) -> str | None:
    try:
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return manifest_target_basis(target_bundle.choose(metadata, policy) if isinstance(metadata, dict) else metadata)


def manifest_target_basis(metadata: object) -> str | None:
    if not isinstance(metadata, dict):
        return None
    basis = metadata.get("target_basis")
    if not isinstance(basis, str) or basis not in TARGET_BASIS_LABELS:
        return None
    if "target_policy" in metadata or basis in daejeon_policy.LABELS:
        if basis not in daejeon_policy.BASES.values():
            return None
        expected = daejeon_policy.metadata(basis)
        # 2단계 생성본은 정책 ID와 기준에 v1이 내포되어 있다.
        if metadata.get("target_policy_version", "v1") != expected.pop("target_policy_version"):
            return None
        if any(metadata.get(k) != value for k, value in expected.items()):
            return None
        if basis in daejeon_policy.LABELS and isinstance(metadata.get("estimated_weight"), bool):
            return None
    return basis


def validate_target_basis(
    sources: dict[str, tuple[Path, Path]], months: tuple[str, ...], policy=None
) -> str:
    """학습·검증에 선택한 월이 같은 정답 기준으로 생성됐는지 확인합니다."""
    by_basis: dict[str, list[str]] = defaultdict(list)
    unknown = []
    for month in months:
        if basis := read_target_basis(sources[month][1].with_name("manifest.json"), policy):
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
        # 시각은 모델 입력에서 빠지지만 추론 시 시간 범위를 비교하는 데 필요하다.
        time_type = fields["prediction_at_kst"]
        if not pa.types.is_timestamp(time_type):
            raise ValueError(
                f"{path.parent.name} prediction_at_kst 자료형은 TIMESTAMP여야 합니다. "
                f"현재 자료형은 {time_type}입니다."
            )
        # 월별 생성기의 KST 자정 경계가 DuckDB 세션 시간대에 따라 바뀌지 않게 한다.
        if time_type.tz is not None:
            raise ValueError(
                f"{path.parent.name} prediction_at_kst를 KST로 변환한 뒤 "
                "시간대 정보가 없는 TIMESTAMP로 저장하세요."
            )
        features = {
            name: dtype
            for name, dtype in fields.items()
            if name not in {"prediction_at_kst", "snapshot_month"}
        }
        # 대전의 원본 번호는 정답·실측 연결에만 쓰고 장소를 나타내는 범주 하나만 학습한다.
        if "model_station_id" in features:
            del features["station_no"]
        if reference is None:
            reference = features
            columns = tuple(features)
        if features != reference:
            raise ValueError(
                f"선택한 월의 피처 열이나 자료형이 다릅니다. {path.parent.name}"
            )
        for name, dtype in features.items():
            if name in TEXT_CATEGORIES:
                continue
            if not (
                pa.types.is_integer(dtype)
                or pa.types.is_floating(dtype)
                or pa.types.is_boolean(dtype)
            ) or name.startswith(
                ("target_", "last_estimate_", "estimated_slots_", "weight_0_30", "weight_30_60", "weight_60_120")
            ):
                raise ValueError(f"학습에 사용할 수 없는 피처입니다. {name}")
    return columns


def snapshot_validation_sources(
    sources: dict[str, tuple[Path, Path]], months: tuple[str, ...], scratch: Path,
    *, check_stop: StopCheck | None = None,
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
            if check_stop:
                check_stop(force=True)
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
    region: str = SEOUL,
    policy: str | None = None,
    keep_weight_markers: bool = False,
) -> dict[str, int]:
    features, targets = source
    target_cols = horizon.target_columns
    target_schema = pq.read_schema(targets)
    existing = set(target_schema.names)
    if not {*KEYS, *target_cols}.issubset(existing):
        raise ValueError(f"모델 C 정답 열을 찾을 수 없습니다. {month}")
    projection = ", ".join(f"f.{identifier(name)}" for name in columns)
    if "model_station_id" in columns:
        projection = "f.station_no, " + projection
    # 구간 종료가 선택 기간을 넘어갈 때 해당 구간의 정답과 가중치만 함께 가린다.
    if region == DAEJEON:
        for schema in (pq.read_schema(features), target_schema):
            dtype = schema.field("station_no").type
            if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                raise ValueError(f"타슈 대여소 번호는 ST로 시작하는 문자열이어야 합니다. {month}")
    windows = {f"{lo}_{hi}": (hi-lo)//10 for lo, hi in horizon.intervals}
    basis = read_target_basis(targets.with_name("manifest.json"), policy)
    markers = {
        f"{kind}_{half}"
        for half in windows
        for kind in ("estimated_slots", "weight")
    }
    dynamic = targets.name == target_bundle.ESTIMATED and region == DAEJEON
    if dynamic:
        if policy not in ("B", "C") or markers & existing != {f"estimated_slots_{w}" for w in windows}:
            raise ValueError(f"{month} 대전 추정 정답 열 또는 정책이 다릅니다.")
    elif basis in daejeon_policy.LABELS:
        if not markers <= existing:
            raise ValueError(f"{month} 대전 추정 칸 수·가중치가 없습니다.")
    elif markers & existing:
        raise ValueError(f"{month} 대전 정답 정책과 가중치 열이 일치하지 않습니다.")
    values = [*target_cols, *sorted(markers if dynamic else markers & existing)]
    seoul_markers = {f"last_estimate_{lo}_{hi}" for lo, hi in horizon.intervals}
    guarded = basis == ESTIMATED_TARGET_BASIS
    if basis == LEGACY_ESTIMATED_TARGET_BASIS or (guarded and not seoul_markers <= existing):
        raise ValueError(f"{month} 추정 0건 기간 경계 검사용 정답을 다시 생성하세요.")
    if not guarded and seoul_markers & existing:
        raise ValueError(f"{month} 추정 0건 정답과 manifest.json의 기준이 다릅니다.")

    # 정답 구간은 [시작, 끝)이므로 끝이 다음 기간의 첫 시각과 같아도 유효하다.
    # 기간 마지막 날 23:20에는 0~30분만 남기고 30~60분부터는 NULL로 둔다.
    boundary = datetime.combine(cutoff, time.min)
    # 각 구간의 마지막 추정 칸이 참조한 4주 뒤 시각도 같은 분할 안에 있어야 한다.
    # 경계에 걸린 구간만 제외하고 같은 행의 다른 구간과 실측 0건은 보존한다.
    params = []
    expressions = []
    for name in values:
        minutes = int(name.rsplit("_", 1)[1])
        condition = "f.prediction_at_kst <= ?::TIMESTAMP"
        params.append(boundary - timedelta(minutes=minutes))
        if guarded:
            marker = "y.last_estimate_" + name.split("_", 2)[2]
            condition += f" AND ({marker} IS NULL OR {marker} < ?::TIMESTAMP)"
            params.append(boundary - timedelta(weeks=4))
        value = f"y.{name}"
        if dynamic and name.startswith("weight_"):
            slots = "y.estimated_slots_" + name.removeprefix("weight_")
            factor = daejeon_policy.WEIGHT if policy == "C" else 1.0
            value = f"(CASE WHEN {slots} > 0 THEN {factor} WHEN {slots} = 0 THEN 1 END)::FLOAT"
        expressions.append(f"CASE WHEN {condition} THEN {value} END AS {name}")
    if guarded and (horizon.max_minutes == 120 or keep_weight_markers):
        # 120분 경계 근거와 가중 학습에만 표식을 남긴다. 가려진 구간은 제외한다.
        for lo, hi in horizon.intervals:
            marker = f"last_estimate_{lo}_{hi}"
            expressions.append(
                f"CASE WHEN f.prediction_at_kst <= ?::TIMESTAMP "
                f"AND y.{marker} < ?::TIMESTAMP THEN y.{marker} END AS {marker}"
            )
            params.extend(
                (boundary - timedelta(minutes=hi), boundary - timedelta(weeks=4))
            )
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
    if basis in daejeon_policy.LABELS:
        factor = daejeon_policy.WEIGHT if basis == daejeon_policy.WEIGHTED else 1.0
        # 결측은 두 방향과 표본 정보가 모두 NULL이어야 한다. 임의의 가중치 혼입을 막는다.
        checks = [
            f"""((target_rental_{half} IS NULL AND target_return_{half} IS NULL
                  AND estimated_slots_{half} IS NULL AND weight_{half} IS NULL)
              OR (target_rental_{half} >= 0 AND target_return_{half} >= 0
                  AND estimated_slots_{half} BETWEEN 0 AND {windows[half]} AND estimated_slots_{half}=floor(estimated_slots_{half})
                  AND weight_{half} = if(estimated_slots_{half}>0,{factor},1.0))) IS NOT TRUE"""
            for half in windows
        ]
        if db.execute(
            "SELECT 1 FROM read_parquet(?) WHERE " + " OR ".join(checks) + " LIMIT 1",
            [str(output)],
        ).fetchall():
            raise ValueError(
                f"{month} 대전 추정 칸 수 또는 구간별 학습 가중치가 잘못됐습니다."
            )
    counts = db.execute(
        "SELECT "
        + ", ".join(f"count({name})" for name in target_cols)
        + (", countif(NOT regexp_full_match(station_no, 'ST[0-9]+'))" if region == DAEJEON else "")
        + " FROM read_parquet(?)",
        [str(output)],
    ).fetchall()[0]
    if region == DAEJEON and counts[-1]:
        raise ValueError(f"타슈 대여소 번호 형식을 확인하세요. {month}")
    return dict(zip(horizon.targets, counts[:horizon.model_count], strict=True))


def identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_encoding(
    db: duckdb.DuckDBPyConnection,
    files: list[str],
    columns: tuple[str, ...],
) -> dict[str, list[str]]:
    encoding = {}
    for key in TEXT_CATEGORIES:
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
        if key not in TEXT_CATEGORIES:
            raise ValueError(f"지원하지 않는 범주 코드 열입니다. {key}")
        db.execute(
            f"CREATE OR REPLACE TEMP TABLE code_{key}(label VARCHAR, code FLOAT)"
        )
        if labels:
            # 학습 때 확정한 목록 순서를 그대로 사용해 타깃 워커마다 한 번에 등록한다.
            db.execute(
                f"INSERT INTO code_{key} "
                "SELECT label, ordinal - 1 FROM unnest(?::VARCHAR[]) "
                "WITH ORDINALITY AS labels(label, ordinal)",
                [labels],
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
