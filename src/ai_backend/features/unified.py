"""월별 공통 학습셋의 불변 출력 계약. 사용자 묶음 ID에는 정의 해시가 포함된다."""

import json
from hashlib import sha256

from ai_backend.features.profile_versions import PRESSURE_FALLBACK, WEATHER_POLICY
from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    DAEJEON_PROFILE_BASIS,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
)

PREFIX = "features-unified"
TYPES = {
    "station_no": "VARCHAR",
    "model_station_id": "VARCHAR",
    "prediction_at_kst": "TIMESTAMP",
    "snapshot_month": "VARCHAR",
    "nx": "INTEGER",
    "ny": "INTEGER",
    "weekday": "UTINYINT",
    "slot_10min": "UTINYINT",
    "month_of_year": "UTINYINT",
    "season": "UTINYINT",
    "precipitation_type": "UTINYINT",
    "is_weekend": "BOOLEAN",
    "is_holiday": "BOOLEAN",
    "is_substitute_holiday": "BOOLEAN",
    "holiday_name": "VARCHAR",
}


def groups_for(region, custom):
    if region == DAEJEON:
        return tuple(DAEJEON_LABELS)
    return (*FEATURE_LABELS, *sorted(custom))


def schema_for(region, custom, identity, policy, estimated, minutes):
    from ai_backend.features.monthly_inputs import DAEJEON_WEATHER_VERSION

    columns = {"stations": list(GROUP_OUTPUT_COLUMNS["stations"])}
    if identity:
        columns["stations"].append("model_station_id")
    for key in groups_for(region, custom):
        columns[key] = list(
            custom[key].output_columns if key in custom else GROUP_OUTPUT_COLUMNS[key]
        )
    return {
        "version": 2,
        "calculation": (
            [DAEJEON_PROFILE_BASIS, DAEJEON_WEATHER_VERSION, "v1"]
            if region == DAEJEON
            else [WEATHER_POLICY, PRESSURE_FALLBACK, "estimated_zero_v2"]
        ),
        "region": region,
        "identity": bool(identity),
        "max_minutes": minutes,
        "groups": columns,
        "fields": [
            [name, TYPES.get(name, "DOUBLE")]
            for names in columns.values()
            for name in names
        ],
    }


def digest(schema):
    return sha256(
        json.dumps(schema, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def profile_name(schema, revision):
    if type(revision) is not int or not 1 <= revision <= 999999:
        raise ValueError("공통 학습셋 판본은 1~999999 정수로 입력하세요.")
    return f"{PREFIX}{schema['version']}-{digest(schema)[:20]}-r{revision}"


def project(query, schema, selected):
    if not schema:
        return query
    present = {
        name for key in ("stations", *selected) for name in schema["groups"][key]
    }
    fields = []
    for name, dtype in schema["fields"]:
        quoted = '"' + name.replace('"', '""') + '"'
        value = quoted if name in present else "NULL"
        if dtype == "DOUBLE" and name in present:
            value = f"CASE WHEN isfinite({value}::DOUBLE) THEN {value} END"
        fields.append(f"{value}::{dtype} AS {quoted}")
    return f"SELECT {', '.join(fields)} FROM ({query}) AS source"


def validate_manifest(info, profile):
    from ai_backend.features.target_bundle import manifest_schema

    schema = manifest_schema(info)
    if schema is None and not (profile or "").startswith(PREFIX):
        return
    if schema is None or (
        schema.get("version") not in (1, 2)
        or profile_name(schema, info.get("revision")) != profile
        or digest(schema) != info.get("schema_id")
        or schema.get("region") != info.get("region")
        or (schema.get("version") == 1 and schema.get("policy")
        != (
            info.get("target_policy")
            if info.get("region") == DAEJEON
            else "estimated"
            if info.get("include_estimated_zeros")
            else "standard"
        ))
        or schema.get("max_minutes") != info.get("max_minutes")
        or schema.get("identity") != bool(info.get("station_identity"))
        or not isinstance(schema.get("groups"), dict)
        or list(schema["groups"])[1:] != info.get("feature_groups")
        or not isinstance(info.get("missing_optional_groups"), list)
        or not isinstance(info.get("custom_features"), dict)
        or not isinstance(info.get("feature_groups"), list)
        or not all(isinstance(k, str) for k in info["feature_groups"])
        or not all(isinstance(k, str) for k in info["missing_optional_groups"])
        or not set(info["missing_optional_groups"]).issubset(info["feature_groups"])
        or not info.get("dataset_id")
        or not info.get("quality_sha256")
        or (schema.get("version") == 2 and not isinstance(info.get("feature_id"), str))
    ):
        raise ValueError("공통 학습셋 스키마 또는 판본이 다릅니다. 다시 검사하세요.")

    from ai_backend.features.custom_features import CustomFeature

    recipes = info["custom_features"]
    if set(recipes) != {k for k in info["feature_groups"] if k.startswith("custom_")}:
        raise ValueError("공통 학습셋의 사용자 피처 목록이 다릅니다.")
    for key, raw in recipes.items():
        try:
            values = dict(raw)
            outputs = values.pop("output_columns")
            recipe = CustomFeature(**values)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("저장된 사용자 피처 정의를 확인하세요.") from exc
        if (
            recipe.key != key
            or recipe.region != info["region"]
            or list(recipe.output_columns) != outputs
            or schema["groups"][key] != outputs
        ):
            raise ValueError("공통 학습셋 사용자 피처 정의 또는 출력 열이 다릅니다.")


def quality_backup(folder, manifest_bytes, next_hash, *, local):
    """중단된 보완 작업의 명세와 새 품질표가 모두 일치해야 이전 품질표를 찾는다."""
    from ai_backend.storage.filesystem import FileStore

    key = sha256(manifest_bytes + next_hash.encode("ascii")).hexdigest()
    # 로컬 복구는 공유 사본을 교체하지 않는다. 파일명만 줄이고 내용은 전체 해시로 검사한다.
    prefix = ".append" if local else ".share"
    return FileStore(folder.parent).checked(folder / f"{prefix}-{key[:20]}.bak")


class _QualityChanged(ValueError):
    """명세와 일치하는 품질표를 찾지 못했다."""


def _quality_bytes(folder, info):
    from ai_backend.features.target_bundle import ESTIMATED, is_bundle

    payload = (folder / "quality.json").read_bytes()
    current = sha256(payload).hexdigest()
    if current == info["quality_sha256"]:
        return payload
    # Drive 게시 도중 명세가 아직 기록본이면 해당 명세의 품질표만 읽는다.
    if is_bundle(info) and not info["target_files"][ESTIMATED]["ready"]:
        original = (folder / "manifest.json").read_bytes()
        if json.loads(original) == info:
            backup = quality_backup(folder, original, current, local=False)
            try:
                previous = backup.read_bytes()
            except FileNotFoundError:
                pass  # 명세 교체와 동시에 게시자가 백업을 정리할 수 있다.
            else:
                if sha256(previous).hexdigest() == info["quality_sha256"]:
                    return previous
    raise _QualityChanged("품질표 해시가 명세와 다릅니다.")


def read_coverage(folder, info):
    """게시·재사용 검사는 호출자가 고정한 명세와 일치하는 품질표만 허용한다."""
    return read_coverage_snapshot(folder, info, refresh=False)[1]


def read_coverage_snapshot(folder, info, *, refresh=True):
    """조회 중 추정 정답 게시가 끝났을 때만 명세와 품질표를 한 번 함께 갱신한다."""
    from ai_backend.features.monthly_quality import read_report_strict
    from ai_backend.features.target_bundle import check_bundle, is_estimate_append

    validate_manifest(info, folder.parent.name)
    try:
        try:
            payload = _quality_bytes(folder, info)
        except _QualityChanged:
            if not refresh:
                raise
            latest = read_report_strict(folder / "manifest.json")
            if not is_estimate_append(info, latest):
                raise
            validate_manifest(latest, folder.parent.name)
            info = latest
            payload = _quality_bytes(folder, info)
        quality = json.loads(payload)
        rows = info["feature_rows"]
        if (
            info["month"] != folder.name
            or quality["key_check"] != "passed"
            or quality["schema_id"] != info["schema_id"]
            or quality["dataset_id"] != info["dataset_id"]
            or quality["feature_rows"] != rows
            or quality["target_rows"] != info["target_rows"]
            or type(rows) is not int
            or rows <= 0
        ):
            raise ValueError("월·해시·행 수를 확인하세요.")
        groups = info["feature_groups"]
        columns = [n for k in groups for n in info["unified_schema"]["groups"][k]]
        for field, names in (("group_coverage", groups), ("column_coverage", columns)):
            if set(quality[field]) != set(names):
                raise ValueError("피처 집계 목록이 다릅니다.")
            for name in names:
                item = quality[field][name]
                if (
                    type(item["valid"]) is not int
                    or not 0 <= item["valid"] <= rows
                    or not all(
                        isinstance(item[d], list)
                        and all(
                            isinstance(day, str) and day.startswith(folder.name + "-")
                            for day in item[d]
                        )
                        for d in ("missing_days", "partial_days")
                    )
                ):
                    raise ValueError(f"{name}의 집계 또는 결측일을 확인하세요.")
        check_bundle(info, quality)
        return info, quality
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"{folder.name} 공통 학습셋 품질표 판본 오류 · {exc}") from exc


def validate_fields(path, schema):
    """실제 열의 이름, 순서, 물리 자료형까지 생성 당시 계약과 대조한다."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    types = {
        "VARCHAR": pa.string(),
        "TIMESTAMP": pa.timestamp("us"),
        "INTEGER": pa.int32(),
        "UTINYINT": pa.uint8(),
        "DOUBLE": pa.float64(),
        "BOOLEAN": pa.bool_(),
    }
    expected = pa.schema([(name, types[dtype]) for name, dtype in schema["fields"]])
    if not pq.read_schema(path).equals(expected):
        raise ValueError(
            f"{path.parent.name} 공통 학습셋의 피처 열 순서 또는 자료형이 다릅니다."
        )


def reuse_previous(
    destination, schema, revision, sources, missing, catalog, local_only, check_inputs, estimate_sources,
    *, shared=False,
):
    """직전 판본과 모든 입력이 같은 월만 새 폴더에 복사한다. 원본과 링크하지 않는다."""
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ai_backend.features import target_bundle
    from ai_backend.features.data_versions import checksum, dataset_checksum
    from ai_backend.preprocessing.publication import commit_directory
    from ai_backend.storage.filesystem import FileStore

    if revision <= 1:
        return None
    root = destination.parent.parent
    store = FileStore(root)
    previous = root / profile_name(schema, revision - 1) / destination.name
    path = store.checked(previous / "manifest.json")
    if not path.is_file():
        return None
    try:
        info = json.loads(path.read_bytes())
        if not isinstance(info, dict):
            return None
        read_coverage(previous, info)
    except (ValueError, TypeError):
        return None
    if (
        info.get("month") != destination.name
        or info.get("source_versions") != sources
        or info.get("missing_optional_groups") != missing
        or info.get("regional_catalog_sha256") != catalog
        or info["target_files"][target_bundle.ESTIMATED].get("sources", []) != estimate_sources
        or info.get("local_only") is not local_only
    ):
        return None
    if shared:
        from ai_backend.features.sharing_policy import check_dataset

        check_dataset(previous, info)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".publish-") as tmp:
        ready = Path(tmp)
        for name in ("features.parquet", *target_bundle.names(info), "quality.json"):
            source = store.checked(previous / name)
            if not source.is_file():
                return None
            shutil.copyfile(source, ready / name)
        if (
            dataset_checksum((ready / "features.parquet", ready / target_bundle.RECORDED))
            != info["dataset_id"]
            or checksum(ready / "quality.json") != info["quality_sha256"]
        ):
            return None
        target_bundle.check_bundle(info, json.loads((ready / "quality.json").read_bytes()), ready)
        validate_fields(ready / "features.parquet", schema)
        info.update(revision=revision, reused_revision=revision - 1)
        (ready / "manifest.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        check_inputs()
        commit_directory(ready, destination)
    return info["feature_rows"], info["target_rows"]
