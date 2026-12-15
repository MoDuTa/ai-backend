"""공유 경계에서 검사하는 로컬 전용 지형 자료 식별자."""

import re
from pathlib import PurePath

import pyarrow.parquet as pq

NOTICE = (
    "DEM 원본과 고도 파생 자료는 로컬 전용입니다. 이름과 설명만 공유할 수 있습니다."
)
PRIVATE = re.compile(
    r"공개dem|(?:^|[^a-z])(?:dem|elevation|altitude)(?:$|[^a-z])|고도|표고",
    re.IGNORECASE,
)


def restricted(value: str) -> bool:
    return bool(PRIVATE.search(value))


def restricted_file(path: PurePath) -> bool:
    return restricted(path.as_posix()) or path.suffix.lower() in {
        ".img",
        ".dem",
        ".dt0",
        ".dt1",
        ".dt2",
    }


def check_dataset(folder, manifest):
    if (
        manifest.get("local_only")
        or restricted(folder.parent.name)
        or any(restricted(key) for key in manifest.get("feature_groups", ()))
        or any(restricted_file(PurePath(path)) for path in manifest.get("source_files", ()))
        or any(
            restricted_file(PurePath(entry.get("path", "")))
            for entry in manifest.get("source_versions", ())
        )
        or any(
            any(restricted(name) for name in recipe.get("values", ()))
            or any(restricted_file(PurePath(path)) for path in recipe.get("files", ()))
            for recipe in manifest.get("custom_features", {}).values()
        )
    ):
        raise ValueError(NOTICE)
    for name in ("features.parquet", "targets.parquet"):
        schema = pq.read_schema(folder / name)
        metadata = schema.metadata or {}
        if metadata.get(b"local_only", b"").lower() in (b"true", b"1"):
            raise ValueError(NOTICE)
        if any(restricted(column) for column in schema.names) or any(
            restricted(key.decode(errors="replace")) for key in schema.metadata or {}
        ):
            raise ValueError(NOTICE)
