"""Resolve regional catalog paths alongside Seoul's legacy Drive layout."""

import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

SEOUL = "seoul"
DAEJEON = "daejeon"


def regional_output(output: Path, region: str) -> Path:
    """서울 학습·검증의 features-* 검색에서 대전 결과를 분리한다."""
    return output / REGIONS / DAEJEON if region == DAEJEON else output


REGIONS = Path("regions")
REGION_ID = re.compile(r"[a-z][a-z0-9_]*")
REGION_LABELS = {
    SEOUL: "서울",
    "busan_gijang": "부산 기장",
    "changwon": "창원",
    "daejeon": "대전",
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
NON_DATA_DIRS = {"config", "training_sets", "models", "evaluation", "metadata"}


def region_root(root: Path, region: str) -> Path:
    if not REGION_ID.fullmatch(region):
        raise ValueError(f"지역 ID 형식이 올바르지 않습니다. {region}")
    scope = root / REGIONS / region
    if not scope.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"지역 폴더가 공유 Drive 밖을 가리킵니다. {region}")
    return scope


def region_options(root: Path | None) -> dict[str, str]:
    options = {SEOUL: REGION_LABELS[SEOUL]}
    if root is not None:
        for path in sorted((root / REGIONS).glob("*")):
            if (
                REGION_ID.fullmatch(path.name)
                and path.is_dir()
                and not path.is_symlink()
                and path.resolve().is_relative_to(root.resolve())
            ):
                options[path.name] = REGION_LABELS.get(path.name, path.name)
    return options


def catalog_roots(root: Path, region: str) -> Iterator[tuple[str, Path]]:
    area = region_root(root, region)
    if region == SEOUL:
        yield "원본", root / "raw"
        yield "정제", root / "processed"
        yield "원본", root / NATIONWIDE / "daily_usage" / SEOUL
        for snapshot in sorted((root / NATIONWIDE / "station").glob("20??-??-??")):
            yield "원본", snapshot / SEOUL
    if area.is_dir():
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
    for candidate in (relative, nationwide_destination(relative, region)):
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
