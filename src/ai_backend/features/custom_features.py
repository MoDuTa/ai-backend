"""Shared, versioned regional recipes created from catalog tables."""

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import duckdb

from ai_backend.duckdb_config import monthly_input_connection
from ai_backend.features.monthly_quality import quote_column
from ai_backend.features.regions import (
    REGION_ID,
    SEOUL,
    region_root,
    resolve_regional_input,
)
from ai_backend.preprocessing.output_lock import output_lock

CUSTOM_KEY = re.compile(r"custom_[a-f0-9]{16}")
from ai_backend.features.sharing_policy import NOTICE, restricted, restricted_file

SCOPES = {"station": ("station_no",), "grid": ("nx", "ny"), "common": ()}


def source_format(path: Path | PurePosixPath) -> str | None:
    if path.suffix.lower() == ".parquet":
        return "parquet"
    if path.name.lower().endswith((".csv", ".csv.gz")):
        return "csv"
    return None


@dataclass(frozen=True)
class CustomFeature:
    label: str
    files: tuple[str, ...]
    scope: str
    keys: tuple[str, ...]
    available_column: str
    values: tuple[str, ...]
    max_age_minutes: int
    region: str = SEOUL
    rl_external: bool = False

    def __post_init__(self) -> None:
        if type(self.rl_external) is not bool:
            raise ValueError("강화학습 외부 자료 여부를 확인하세요.")
        if not isinstance(self.region, str) or not REGION_ID.fullmatch(self.region):
            raise ValueError("피처 정의의 지역 ID 형식을 확인하세요.")
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or len(self.label) > 80
        ):
            raise ValueError("피처 묶음 이름을 1~80자로 입력하세요.")
        if self.scope not in SCOPES or len(self.keys) != len(SCOPES[self.scope]):
            raise ValueError("연결 기준에 맞춰 키 열을 지정하세요.")
        if not all(
            isinstance(name, str) and name and "\x00" not in name
            for name in self.columns
        ):
            raise ValueError("키·시각·수치 열을 선택하세요.")
        if not self.values or len({name.casefold() for name in self.columns}) != len(
            self.columns
        ):
            raise ValueError("키·시각·수치 열은 각각 다른 열로 지정하세요.")
        if (
            type(self.max_age_minutes) is not int
            or not 1 <= self.max_age_minutes <= 2_147_483_647
        ):
            raise ValueError("최대 유지 시간을 분 단위 양의 정수로 입력하세요.")
        if self.rl_external and self.max_age_minutes < 2:
            raise ValueError("강화학습 외부 자료는 최소 2분 유지해야 합니다.")
        if not self.files or not all(isinstance(name, str) for name in self.files):
            raise ValueError("사용할 파일을 선택하세요.")
        if any(restricted_file(PurePosixPath(name)) for name in self.files) or any(
            restricted(name) for name in (self.label, *self.columns)
        ):
            raise ValueError(NOTICE)
        formats = {source_format(PurePosixPath(name)) for name in self.files}
        if (
            len(formats) != 1
            or None in formats
            or len(set(self.files)) != len(self.files)
        ):
            raise ValueError(
                "UTF-8 CSV·CSV.GZ 또는 Parquet 중 같은 형식의 파일을 선택하세요."
            )

    @property
    def columns(self) -> tuple[str, ...]:
        return (*self.keys, self.available_column, *self.values)

    @property
    def content(self) -> str:
        # 기존 등록 파일의 해시와 출력 열 이름은 그대로 유지한다.
        data = asdict(self)
        if not self.rl_external:
            del data["rl_external"]
        return (
            json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n"
        )

    @property
    def key(self) -> str:
        return "custom_" + sha256(self.content.encode("utf-8")).hexdigest()[:16]

    @property
    def output_columns(self) -> tuple[str, ...]:
        names = (
            re.sub(r"[^\w]+", "_", column).strip("_")[:36] for column in self.values
        )
        return tuple(
            f"{self.key}_{i}_{name or 'value'}" for i, name in enumerate(names, 1)
        )

    def definition(self, root: Path) -> Path:
        return (
            region_root(root, self.region)
            / "config/custom_features"
            / f"{self.key}.json"
        )

    def source_paths(self, root: Path, *, allow_missing=False) -> tuple[Path, ...]:
        paths = []
        for name in self.files:
            relative = PurePosixPath(name)
            if relative.is_absolute() or any(
                part.startswith(".") or any(c in part for c in "\\:*?[]")
                for part in relative.parts
            ):
                raise ValueError(
                    f"선택한 지역에 속한 원본·정제 경로를 사용하세요. {name}"
                )
            try:
                path = resolve_regional_input(root, relative, self.region)
            except FileNotFoundError:
                if allow_missing:
                    continue
                raise
            if restricted_file(path.resolve().relative_to(root.resolve())):
                raise ValueError(NOTICE)
            paths.append(path)
        if len(set(paths)) != len(paths):
            raise ValueError(
                "이동 경로를 확인한 뒤 같은 피처 파일은 한 번만 지정하세요."
            )
        return tuple(paths)


def load_custom_features(
    root: Path | None,
    keys: tuple[str, ...] | None = None,
    *,
    region: str = SEOUL, strict_io: bool = False,
) -> dict[str, CustomFeature]:
    if root is None:
        return {}
    directory = region_root(root, region) / "config/custom_features"
    def definitions():
        if not strict_io:
            return sorted(directory.glob("custom_*.json"))
        try:
            return sorted(p for p in directory.iterdir() if CUSTOM_KEY.fullmatch(p.stem) and p.suffix == ".json")
        except FileNotFoundError:
            return []

    paths = (
        definitions()
        if keys is None
        else (
            directory / f"{key}.json"
            for key in sorted(set(keys))
            if CUSTOM_KEY.fullmatch(key)
        )
    )
    recipes = {}
    for path in paths:
        try:
            if not path.resolve().is_relative_to(root.resolve()):
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for name in ("files", "keys", "values"):
                if not isinstance(data[name], list):
                    raise TypeError(f"'{name}'은 배열이어야 합니다.")
                data[name] = tuple(data[name])
            recipe = CustomFeature(**data)
            if recipe.region != region or path.stem != recipe.key:
                raise ValueError("지역 또는 피처 ID가 정의와 다릅니다.")
            recipes[recipe.key] = recipe
        except OSError:
            if strict_io:
                raise
        except (KeyError, TypeError, ValueError) as exc:
            if strict_io:
                raise ValueError(
                    f"사용자 피처 정의 파일을 읽을 수 없습니다. {path.name}"
                ) from exc
    return recipes


def custom_labels(root: Path | None, *, region: str = SEOUL) -> dict[str, str]:
    return {
        key: recipe.label
        for key, recipe in load_custom_features(root, region=region).items()
    }


def source_reader(path: Path) -> str:
    if source_format(path) == "parquet":
        return "read_parquet(?, union_by_name=true)"
    return "read_csv(?, header=true, all_varchar=true, union_by_name=true)"


def shared_columns(paths: tuple[Path, ...]) -> tuple[str, ...]:
    if not paths:
        return ()
    with monthly_input_connection() as db:
        schemas = [
            tuple(
                row[0]
                for row in db.execute(
                    f"DESCRIBE SELECT * FROM {source_reader(path)}", [[str(path)]]
                ).fetchall()
            )
            for path in paths
        ]
    return tuple(
        name for name in schemas[0] if all(name in other for other in schemas[1:])
    )


def table_sql(recipe: CustomFeature, paths: tuple[Path, ...]) -> str:
    # Offset이 있는 시각은 KST로 변환하고 날짜·현지시각은 KST로 해석합니다.
    clock = f"trim({quote_column(recipe.available_column)}::VARCHAR)"
    fields = [
        f"""CASE WHEN regexp_matches({clock}, '[ T][0-9]{{2}}:[0-9]{{2}}.*([Zz]|[+-][0-9]{{2}}(:?[0-9]{{2}})?)$')
                 THEN timezone('Asia/Seoul', try_cast({clock} AS TIMESTAMPTZ))
                 ELSE try_cast({clock} AS TIMESTAMP) END AS available_at"""
    ]
    for raw, key in zip(recipe.keys, SCOPES[recipe.scope], strict=True):
        column = quote_column(raw)
        if key == "station_no":
            station = f"nullif(ltrim(trim({column}::VARCHAR), '0'), '')"
            fields.append(
                f"CASE WHEN regexp_full_match({station}, '[0-9]+') THEN {station} END AS {key}"
            )
        else:
            integer = f"try_cast({column} AS INTEGER)"
            fields.append(
                f"CASE WHEN try_cast({column} AS DOUBLE)={integer} THEN {integer} END AS {key}"
            )
    for raw, output in zip(recipe.values, recipe.output_columns, strict=True):
        value = f"try_cast({quote_column(raw)} AS DOUBLE)"
        fields.append(
            f"CASE WHEN isfinite({value}) THEN {value} END AS {quote_column(output)}"
        )
    return f"SELECT {', '.join(fields)} FROM {source_reader(paths[0])}"


def valid_keys(recipe: CustomFeature) -> str:
    return " AND ".join(
        (
            "isfinite(available_at)",
            *(f"{key} IS NOT NULL" for key in SCOPES[recipe.scope]),
        )
    )


def max_age(recipe: CustomFeature) -> str:
    return f"INTERVAL '{recipe.max_age_minutes}' MINUTE"


def has_values(
    db: duckdb.DuckDBPyConnection,
    recipe: CustomFeature,
    paths: tuple[Path, ...],
    period: tuple[date, date] | None = None,
) -> bool:
    values = " OR ".join(
        f"{quote_column(name)} IS NOT NULL" for name in recipe.output_columns
    )
    filters = [valid_keys(recipe), f"({values})"]
    params = [[str(path) for path in paths]]
    if period:
        filters.append(
            f"available_at >= ?::TIMESTAMP - {max_age(recipe)} AND available_at < ?"
        )
        params.extend(period)
    return bool(
        db.execute(
            f"SELECT 1 FROM ({table_sql(recipe, paths)}) WHERE {' AND '.join(filters)} LIMIT 1",
            params,
        ).fetchall()
    )


def register_custom_feature(root: Path, recipe: CustomFeature) -> str:
    paths = recipe.source_paths(root)
    check_schema(recipe, paths)
    with monthly_input_connection() as db:
        if not has_values(db, recipe, paths):
            raise ValueError("유효한 키·시각과 수치 값이 있는 행을 찾지 못했습니다.")
    target = recipe.definition(root)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("피처 카탈로그 위치가 공유 Drive 밖을 가리킵니다.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(target.parent / ".registration.lock"):
        if target.exists():
            if target.read_text(encoding="utf-8") != recipe.content:
                raise FileExistsError(f"같은 ID에 다른 정의가 있습니다. {recipe.key}")
            return recipe.key
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as stream:
            pending = Path(stream.name)
            stream.write(recipe.content)
        try:
            pending.rename(target)
        finally:
            pending.unlink(missing_ok=True)
    return recipe.key


def check_schema(recipe: CustomFeature, paths: tuple[Path, ...]) -> None:
    if missing := set(recipe.columns) - set(shared_columns(paths)):
        raise ValueError(
            f"{recipe.label} · 공통으로 없는 열입니다. {', '.join(sorted(missing))}"
        )


def stage_custom_feature(
    db: duckdb.DuckDBPyConnection,
    recipe: CustomFeature,
    paths: tuple[Path, ...],
    start: date,
    end: date,
) -> tuple[str, tuple[str, ...]]:
    check_schema(recipe, paths)
    alias = recipe.key
    age = max_age(recipe)
    db.execute(
        f"""
        CREATE TEMP TABLE {alias} AS
        SELECT * FROM ({table_sql(recipe, paths)})
        WHERE {valid_keys(recipe)} AND available_at >= ?::TIMESTAMP - {age} AND available_at < ?
        """,
        [[str(path) for path in paths], start, end],
    )
    keys = ", ".join((*SCOPES[recipe.scope], "available_at"))
    if db.execute(
        f"SELECT {keys} FROM {alias} GROUP BY {keys} HAVING count(*) > 1 LIMIT 1"
    ).fetchall():
        raise ValueError(
            f"{recipe.label} · 같은 키·사용 가능 시각의 행이 중복됩니다. 원본을 집계하세요."
        )
    matches = "".join(f" AND s.{key}={alias}.{key}" for key in SCOPES[recipe.scope])
    # 정책과 무관한 외부 입력은 학습셋을 만들 때부터 두 관측 모드의 이른 마감에 맞춘다.
    cutoff = "t.prediction_at_kst"
    if recipe.rl_external:
        cutoff += " - INTERVAL '2 minutes'"
    join = f"ASOF LEFT JOIN {alias} ON {cutoff} >= {alias}.available_at{matches}"
    columns = tuple(
        f"CASE WHEN {alias}.available_at >= t.prediction_at_kst - {age} "
        f"THEN {alias}.{quote_column(name)} END AS {quote_column(name)}"
        for name in recipe.output_columns
    )
    return join, columns
