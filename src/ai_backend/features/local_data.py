"""기존 로컬 전용 산출물의 경로 검사와 공유 차단 정책."""

import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data"
LOCAL_NOTICE = "대여소 고도가 포함된 자료는 로컬 전용이며 Drive에 공유할 수 없습니다."


def local_profile(profile: str | None) -> bool:
    return "elevation" in (profile or "").split("-")


def local_path(path: Path, drive: Path | None = None) -> Path:
    """공유 루트 및 프로젝트 밖으로 연결된 링크에는 쓰지 않는다."""
    resolved = path.resolve()
    if (
        not resolved.is_relative_to(DATA)
        or (drive is not None and resolved.is_relative_to(drive.resolve()))
        or resolved.as_posix().startswith("//")
    ):
        raise ValueError("고도 자료는 프로젝트의 로컬 data/ 아래에서만 처리하세요.")
    return resolved


def source_name(path: Path, drive: Path) -> str:
    if path.is_relative_to(drive):
        return path.relative_to(drive).as_posix()
    return "local/" + local_path(path).relative_to(DATA).as_posix()


def check_training_paths(*paths: Path | None, drive: Path | None = None) -> None:
    for path in paths:
        if path is not None:
            local_path(path, drive)
    if scratch := os.environ.get("MODUTA_SCRATCH_DIR", "").strip():
        local_path(Path(scratch).expanduser(), drive)
