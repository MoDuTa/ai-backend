"""공유 경계에서 검사하는 로컬 전용 지형 자료 식별자."""

import json
import re
from pathlib import Path, PurePath

import pyarrow.parquet as pq

NOTICE = (
    "국내 DEM 원본과 고도 파생 자료는 로컬 전용입니다. 이름과 설명만 공유할 수 있습니다."
)
PRIVATE = re.compile(
    r"공개dem|(?:^|[^a-z])(?:dem|elevation|altitude)(?:$|[^a-z])|고도|표고",
    re.IGNORECASE,
)


# 공개 NASA 자료에 한해 정제본 경로와 전용 출력 열만 허용한다.
# 국내 DEM과 NASA 피처가 같은 조합에 있으면 국내 DEM 제한을 유지한다.
SRTM_TABLES = {
    "processed/bike/seoul/station_elevation/srtm/station_elevation.parquet",
    "regions/seoul/processed/bike/station_elevation/srtm/station_elevation.parquet",
    "regions/daejeon/processed/bike/station_elevation/srtm/station_elevation.parquet",
}
SRTM_REPORTS = {PurePath(table).with_name("manifest.json").as_posix() for table in SRTM_TABLES}


# 공개 표까지 내려가는 경로만 허용한다. 그 안의 파일은 계속 개별 검사한다.
SRTM_DIRECTORIES = {
    parent.as_posix() for table in SRTM_TABLES for parent in PurePath(table).parents
}


def restricted_directory(path: PurePath) -> bool:
    return path.as_posix() not in SRTM_DIRECTORIES and restricted_file(path)


def srtm_local_only(paths: tuple[Path, ...]) -> bool:
    """공개 제품의 경로 예외보다 입력에 명시된 공유 제한을 우선합니다."""
    for path in paths:
        if path.name == "manifest.json":
            report = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(report, dict) or report.get("local_only"):
                return True
        elif path.suffix.lower() == ".parquet":
            metadata = pq.read_schema(path).metadata or {}
            if metadata.get(b"local_only", b"").lower() in (b"true", b"1"):
                return True
    return False


def restricted(value: str) -> bool:
    if value in ("srtm_elevation", "srtm_elevation_m"):
        return False
    if value.startswith("features-"):
        value = "-".join(key for key in value.split("-") if key != "srtm_elevation")
    return bool(PRIVATE.search(value))


def restricted_file(path: PurePath) -> bool:
    if path.as_posix() in SRTM_TABLES | SRTM_REPORTS:
        return False
    return restricted(path.as_posix()) or path.suffix.lower() in {
        ".img",
        ".dem",
        ".dt0",
        ".dt1",
        ".dt2",
    }


def dataset_local_only(folder: Path, manifest: dict) -> bool:
    """게시 검사와 학습·검증 결과의 공유 범위에 같은 기준을 적용한다."""
    if (
        manifest.get("local_only")
        or restricted(folder.parent.name)
        or any(restricted(key) for key in manifest.get("feature_groups", ()))
        or any(
            restricted_file(PurePath(path)) for path in manifest.get("source_files", ())
        )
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
        return True
    from ai_backend.features import target_bundle
    targets = target_bundle.names(manifest)
    if target_bundle.is_bundle(manifest):
        if any(restricted_file(PurePath(item["path"])) for name in targets
               for item in manifest["target_files"][name]["sources"]):
            return True
        # 검증용 사본에는 선택한 정답만 있다.
        targets = tuple(n for n in targets if (folder / n).is_file())
        if not targets:
            raise ValueError("공통 정답 파일이 없습니다.")
    for name in ("features.parquet", *targets):
        schema = pq.read_schema(folder / name)
        metadata = schema.metadata or {}
        if metadata.get(b"local_only", b"").lower() in (b"true", b"1"):
            return True
        if any(restricted(column) for column in schema.names) or any(
            restricted(key.decode(errors="replace")) for key in schema.metadata or {}
        ):
            return True
    return False


def input_local_only(folder: Path, *, original_folder: Path | None = None) -> bool:
    """원본 월 또는 검증용 사본에서 확인한다. 출처가 없는 옛 자료는 로컬 평가만 허용한다."""
    # 사본에는 원래 상위 폴더명이 없다. 파일 내용은 실제 평가에 쓰는 사본에서만 읽는다.
    if original_folder is not None and restricted(original_folder.parent.name):
        return True
    try:
        manifest = json.loads((folder / "manifest.json").read_bytes())
    except (FileNotFoundError, ValueError):
        return True
    return not isinstance(manifest, dict) or dataset_local_only(folder, manifest)


def check_dataset(folder: Path, manifest: dict) -> None:
    if dataset_local_only(folder, manifest):
        raise ValueError(NOTICE)


def run_local_only(manifest: dict) -> bool:
    """기존 모델도 피처와 원본 Study의 공유 제한을 확인한다."""
    origin = manifest.get("tuning_origin")
    return bool(
        manifest.get("local_only")
        or (isinstance(origin, dict) and origin.get("local_only"))
        or restricted(manifest.get("profile", ""))
        or any(restricted(c) for c in manifest.get("feature_columns", ()))
    )
