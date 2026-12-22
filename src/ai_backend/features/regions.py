"""Resolve regional catalog paths alongside Seoul's legacy Drive layout."""

import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from ai_backend.core import paths
from ai_backend.core.paths import DAEJEON, REGIONS, SEOUL, region_root
from ai_backend.storage.inputs import input_key

REGION_ID = paths.REGION_ID
REGION_LABELS = {
    SEOUL: "서울",
    "busan_gijang": "부산 기장",
    "changwon": "창원",
    DAEJEON: "대전",
    "geochang": "거창",
    "gongju": "공주",
    "gwangju": "광주",
    "gyeongju": "경주",
    "sejong": "세종",
    "suncheon": "순천",
    "yeosu": "여수",
}
NATIONWIDE = Path("raw/bike/nationwide")
NATIONWIDE_SNAPSHOT = re.compile(r"20\d\d-\d\d-\d\d")
ARTIFACT_DIRS = {"training_sets", "models", "tuning_studies"}
NON_DATA_DIRS = {"config", "evaluation", "evaluations", "metadata", *ARTIFACT_DIRS}


def training_region(value: object) -> str:
    """학습 산출물은 지원하는 두 지역에만 보관한다."""
    if not isinstance(value, str) or value not in (SEOUL, DAEJEON):
        raise ValueError("학습 산출물의 지역은 seoul 또는 daejeon이어야 합니다.")
    return value


def artifact_region(manifest: dict) -> str:
    """지역 필드가 없던 서울 모델과 region이 null인 과거 재검증 기록을 유지한다."""
    if not isinstance(manifest, dict):
        raise TypeError("산출물의 지역 정보를 확인할 수 없습니다.")
    value = manifest.get("region")
    return SEOUL if value is None else training_region(value)


def artifact_path(root: Path, *parts: str) -> Path:
    """설정한 루트 아래의 경로가 링크를 따라 다른 위치로 바뀌지 않게 한다."""
    path = root
    for part in parts:
        if not part or part in (".", "..") or any(c in part for c in "/\\:"):
            raise ValueError("산출물 폴더 이름을 확인하세요.")
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"산출물 경로가 다른 위치를 가리킵니다. {path}")
    return path


def regional_output(output: Path, region: str) -> Path:
    """로컬은 용도별 설정 폴더를 유지하고 그 아래에서 대전 결과를 분리한다."""
    if training_region(region) == SEOUL:
        return output
    return artifact_path(output, REGIONS.name, region)


def shared_artifact_dir(drive: Path, kind: str, region: str = SEOUL) -> Path:
    """Drive는 지역별 루트 아래에 학습셋, 모델, 완료한 튜닝 이력을 보관한다."""
    if kind not in ARTIFACT_DIRS:
        raise ValueError("학습 산출물 폴더 종류를 확인하세요.")
    layout = paths.RegionPaths(drive, training_region(region))
    selected = getattr(layout, kind)
    return artifact_path(drive, *selected.relative_to(drive).parts)


def evaluation_dir(models: Path, identity: str) -> Path:
    """지역이 결정된 모델 루트에서 해당 모델의 검증 결과 폴더를 찾는다."""
    return artifact_path(models, "evaluations", identity)


def platform_region_options() -> dict[str, str]:
    """로컬 학습셋과 저장한 재생 기록은 Drive 없이도 두 지역에서 조회한다."""
    return {key: REGION_LABELS[key] for key in (SEOUL, DAEJEON)}


def region_options(root: Path | None) -> dict[str, str]:
    """Drive 자료 조회가 가능한 지역만 반환한다. 서울은 기존 루트 구조를 지원한다."""
    options = {SEOUL: REGION_LABELS[SEOUL]}
    if root is not None:
        path = root / REGIONS / DAEJEON
        if (
            path.is_dir()
            and not path.is_symlink()
            and path.resolve().is_relative_to(root.resolve())
        ):
            options[DAEJEON] = REGION_LABELS[DAEJEON]
    return options


def catalog_roots(
    root: Path, region: str, unreadable: set[Path]
) -> Iterator[tuple[str | None, Path]]:
    """종류가 없는 경로는 등록 패턴이 일치할 때만 열어 볼 후보로 남긴다."""
    area = region_root(root, region)
    if region == SEOUL:
        yield "원본", root / "raw"
        yield "정제", root / "processed"
    # 전국 원본은 다른 지역의 하위 파일을 훑지 않고 해당 지역만 확인한다.
    yield "원본", root / NATIONWIDE / "daily_usage" / region
    station = root / NATIONWIDE / "station"
    try:
        if station.resolve() == root.resolve() / NATIONWIDE / "station":
            for snapshot in station.iterdir():
                if snapshot.name.startswith("."):
                    continue
                kind = "원본" if NATIONWIDE_SNAPSHOT.fullmatch(snapshot.name) else None
                yield kind, snapshot / region
    except FileNotFoundError:
        pass  # 전국 자료를 수집하지 않은 Drive도 지원한다.
    except OSError:
        unreadable.add(station)
    yield "원본", root / "common/calendar/holiday"
    if region != SEOUL:
        yield "원본", root / "raw/calendar/holiday"
    yield "원본", area


def is_seoul_legacy(parts: tuple[str, ...]) -> bool:
    if len(parts) < 2 or parts[0] not in {"raw", "processed"}:
        return False
    if parts[:3] == NATIONWIDE.parts:
        return parts[3:5] == ("daily_usage", SEOUL) or (
            len(parts) > 5 and parts[3] == "station" and parts[5] == SEOUL
        )
    return not set(parts[1:-1]).intersection(REGION_LABELS.keys() - {SEOUL})


def is_regional_source(relative: PurePosixPath, region: str) -> bool:
    parts = relative.parts
    if region == SEOUL and parts[:3] == ("common", "calendar", "holiday"):
        return True
    if parts[:2] == ("regions", region):
        return len(parts) > 2 and (len(parts) == 3 or parts[2] not in NON_DATA_DIRS)
    return region == SEOUL and is_seoul_legacy(parts)


def nationwide_destination(
    relative: PurePosixPath, region: str
) -> PurePosixPath | None:
    parts = relative.parts
    if parts[:3] != NATIONWIDE.parts:
        return None
    base = PurePosixPath("regions", region, "raw", "bike")
    if parts[3:5] == ("daily_usage", region):
        return base.joinpath("daily_usage", *parts[5:])
    if (
        len(parts) >= 6
        and parts[3] == "station"
        and NATIONWIDE_SNAPSHOT.fullmatch(parts[4])
        and parts[5] == region
    ):
        return base.joinpath("station", parts[4], *parts[6:])
    return None


def resolve_regional_input(root: Path, relative: PurePosixPath, region: str) -> Path:
    """예전 전국 자료 위치가 비어 있으면 같은 지역의 이동 경로를 사용합니다."""
    boundary = root.resolve()
    mapped = PurePosixPath(input_key(root, relative).as_posix()) if region == SEOUL else relative
    for candidate in dict.fromkeys((relative, mapped, nationwide_destination(relative, region))):
        if candidate is None:
            continue
        path = root / candidate
        resolved = path.resolve()
        if (
            not is_regional_source(candidate, region)
            or not resolved.is_relative_to(boundary)
            or not is_regional_source(
                PurePosixPath(*resolved.relative_to(boundary).parts), region
            )
        ):
            raise ValueError(
                f"선택한 지역에 속한 원본·정제 경로를 사용하세요. {candidate}"
            )
        if path.is_file():
            return path
    raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다. {relative}")
