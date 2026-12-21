"""지역별 표시 목록. 공유 파일에는 설명과 상대 경로 등 등록 정보만 저장한다."""

import argparse
import json
import tomllib
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from ai_backend.core.paths import RegionPaths
from ai_backend.features.custom_features import CustomFeature, load_custom_features
from ai_backend.features.regions import DAEJEON, SEOUL, is_regional_source
from ai_backend.features.registry import (
    CATALOG_METADATA,
    CATALOG_SOURCES,
    DAEJEON_SOURCES,
    FEATURE_SOURCES,
    GROUP_OUTPUT_COLUMNS,
    Source,
)
from ai_backend.features.sharing_policy import (
    NOTICE,
    SRTM_REPORTS,
    SRTM_TABLES,
    restricted,
    restricted_file,
)
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.storage.inputs import comparable_key

DEM = {
    "name": "대여소 고도 (로컬 전용)",
    "description": "국토지리정보원 DEM에서 추출한 대여소 고도입니다. 원본과 파생값은 로컬에서만 처리합니다.",
}


def catalog_path(root, region):
    paths = RegionPaths(root, region)
    area = paths.area
    path = paths.config / "catalog.json"
    if not path.resolve().is_relative_to(area.resolve()):
        raise ValueError("지역 설정 폴더의 연결 경로를 확인하세요.")
    return path


def allowed_path(path, region):
    # 팀 공용 공휴일 및 이전 전국 자료의 지역별 경로도 지원한다.
    parts = path.parts
    if parts[:3] in {("raw", "calendar", "holiday"), ("common", "calendar", "holiday")}:
        return True
    if parts[:3] == ("raw", "bike", "nationwide"):
        return parts[3:5] == ("daily_usage", region) or (
            parts[3:4] == ("station",) and parts[5:6] == (region,)
        )
    return is_regional_source(path, region)


def safe_pattern(value, region):
    p = PurePosixPath(value)
    if (
        not value
        or any(c in value for c in "\\:\x00")
        or p.is_absolute()
        or any(part.startswith(".") for part in p.parts)
        or not allowed_path(p, region)
        or restricted_file(p)
    ):
        raise ValueError(
            "Drive의 선택 지역에 속한 공유용 상대 경로만 사용할 수 있습니다."
        )
    if "{" in value.replace("{year}", "").replace(
        "{month}", ""
    ) or "}" in value.replace("{year}", "").replace("{month}", ""):
        raise ValueError("경로에는 {year}, {month}만 사용할 수 있습니다.")
    return value


def strings(value):
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
        raise ValueError("카탈로그 문자열 목록을 확인하세요.")
    return tuple(value)


@dataclass
class Catalog:
    sources: dict
    groups: dict
    dem: dict
    digest: str | None
    metadata_patterns: tuple[str, ...] = ()
    region: str = SEOUL

    def labels(self):
        # 로컬 빌더가 제공하는 열과 입력 계약이 같을 때만 선택 화면에 적용한다.
        sources = DAEJEON_SOURCES if self.region == DAEJEON else FEATURE_SOURCES
        return {
            k: group["label"]
            for k, group in self.groups.items()
            if tuple(group["columns"]) == GROUP_OUTPUT_COLUMNS.get(k)
            and tuple(group["sources"]) == sources.get(k)
        }


def read_catalog(root, region):
    defaults = dict(CATALOG_SOURCES.get(region, {}))
    empty = Catalog(defaults, {}, {}, None, tuple(CATALOG_METADATA.get(region, ())), region)
    if root is None:
        return empty
    path = catalog_path(root, region)
    if not path.exists():
        return empty
    return parse_catalog(path.read_bytes(), region, defaults)


@dataclass(frozen=True)
class CatalogDefinitions:
    """한 번의 화면 조회에서 목록·피처 이름·사용자 정의가 같은 설정을 사용한다."""

    catalog: Catalog
    recipes: dict[str, CustomFeature]

    def labels(self) -> dict[str, str]:
        return self.catalog.labels() | {
            key: recipe.label for key, recipe in self.recipes.items()
        }


def read_definitions(root: Path | None, region: str) -> CatalogDefinitions:
    return CatalogDefinitions(
        read_catalog(root, region), load_custom_features(root, region=region)
    )


def restricted_label(key: str, label: str) -> bool:
    # NASA SRTM 등록 항목의 표시명에 쓰인 '고도'만 허용한다.
    if key in {
        "seoul_srtm_raw", "station_srtm", "daejeon_srtm_raw",
        "daejeon_station_srtm", "srtm_elevation",
    } and "SRTM" in label:
        label = label.replace("고도", "")
    return restricted(label)


def parse_catalog(raw, region, defaults):
    try:
        data = json.loads(raw)
        if data["version"] != 1 or data["region"] != region:
            raise ValueError("카탈로그의 버전과 지역을 확인하세요.")
        dem = data.get("dem", {})
        if dem and (
            set(dem) != {"name", "description"}
            or not all(isinstance(v, str) and v.strip() for v in dem.values())
        ):
            raise ValueError("DEM 항목에는 이름과 설명만 지정할 수 있습니다.")
        for key, spec in data["sources"].items():
            patterns = strings(spec["patterns"])
            if not patterns or spec["kind"] not in ("원본", "정제"):
                raise ValueError("자료 유형과 파일 패턴을 확인하세요.")
            for pattern in patterns:
                safe_pattern(pattern, region)
            if restricted(key) or restricted_label(key, spec["name"]):
                raise ValueError(NOTICE)
            if not all(
                isinstance(spec[k], str) and spec[k].strip()
                for k in ("name", "description")
            ):
                raise ValueError("자료 이름과 설명을 확인하세요.")
            old = defaults.get(key)
            if old is None:
                old = Source(
                    spec["name"], spec["kind"], patterns[0], spec["description"]
                )
            defaults[key] = replace(
                old,
                name=spec["name"],
                kind=spec["kind"],
                description=spec["description"],
                pattern=patterns[0],
                additional_patterns=patterns[1:],
                coverage=old.coverage if old.pattern == patterns[0] else "",
            )
        groups = data["groups"]
        for key, group in groups.items():
            cols, deps = strings(group["columns"]), strings(group["sources"])
            if (
                not isinstance(group["label"], str)
                or not cols
                or not set(deps).issubset(defaults)
                or restricted_label(key, group["label"])
                or any(restricted(x) for x in (key, *cols))
            ):
                raise ValueError(
                    "피처 묶음의 이름·입력 자료·공유 가능한 열을 확인하세요."
                )
        metadata = tuple(
            safe_pattern(p, region) for p in strings(data.get("metadata_patterns", []))
        )
        metadata = tuple(dict.fromkeys((*CATALOG_METADATA.get(region, ()), *metadata)))
        return Catalog(defaults, groups, dem, sha256(raw).hexdigest(), metadata, region)
    except (AttributeError, KeyError, TypeError, UnicodeError) as exc:
        raise ValueError(f"{region} 공유 카탈로그 형식이 올바르지 않습니다.") from exc


def _v1_pattern(value: str, region: str) -> str:
    """공유 v1에는 공휴일과 공개 NASA 고도의 구버전 호환 키를 쓴다."""
    path = PurePosixPath(safe_pattern(value, region))
    if (
        path.parts[:3] == ("common", "calendar", "holiday")
        or path.as_posix() in SRTM_TABLES | SRTM_REPORTS
        or path.parts[:5] == ("regions", "seoul", "raw", "terrain", "srtm")
    ):
        return comparable_key(path.as_posix())
    return value


def seed(root: Path, region: str, config: Path):
    """공개 가능한 설정 필드만 투영한다. 표나 DEM 파일은 열지 않는다."""
    with config.open("rb") as stream:
        registry = tomllib.load(stream)
    sources = {}
    for key, spec in registry["sources"].items():
        paths = [spec["pattern"], *spec.get("additional_patterns", [])]
        if (
            restricted(key)
            or restricted_label(key, spec["name"])
            or any(restricted_file(PurePosixPath(p)) for p in paths)
        ):
            continue
        sources[key] = {k: spec[k] for k in ("name", "kind", "description")}
        sources[key]["patterns"] = [_v1_pattern(p, region) for p in paths]
    groups = {}
    for key, spec in registry.get("features", {}).items():
        if (
            restricted_label(key, spec["label"])
            or any(restricted(x) for x in (key, *spec["columns"]))
            or not set(spec["sources"]).issubset(sources)
        ):
            continue
        groups[key] = {k: spec[k] for k in ("label", "sources", "columns")}
    data = {
        "version": 1,
        "region": region,
        "dem": DEM,
        "sources": sources,
        "groups": groups,
    }
    data["metadata_patterns"] = [
        _v1_pattern(p, region) for p in registry.get("metadata_patterns", [])
    ]
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    parse_catalog(encoded, region, dict(CATALOG_SOURCES.get(region, {})))
    dest = catalog_path(root, region)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(dest.parent / ".catalog.lock"):
        if dest.exists():
            raise FileExistsError(f"기존 지역 카탈로그를 보존합니다: {dest}")
        with NamedTemporaryFile(dir=dest.parent, delete=False) as fh:
            pending = Path(fh.name)
        try:
            pending.write_bytes(encoded)
            pending.rename(dest)
        finally:
            pending.unlink(missing_ok=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--region", required=True)
    parser.add_argument("--source-config", required=True, type=Path)
    args = parser.parse_args()
    print(seed(args.drive_root, args.region, args.source_config))


if __name__ == "__main__":
    main()
