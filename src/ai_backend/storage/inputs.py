"""Translate registered source keys at the I/O boundary, keeping original IDs intact."""

from pathlib import Path

from ai_backend.core.paths import SEOUL, RegionPaths
from ai_backend.storage.filesystem import FileStore


def input_key(
    root: Path, key: str | Path, *, layout: RegionPaths | None = None
) -> Path:
    """Map a relative source or glob. Explicit regional and nationwide keys stay intact."""
    rel = Path(key)
    if rel.anchor or not rel.parts or ".." in rel.parts:
        raise ValueError("입력 경로는 Drive 기준 상대 경로여야 합니다.")
    kind, *parts = rel.parts
    if kind not in ("raw", "processed") or not parts:
        return rel
    paths = layout or RegionPaths(root)
    if kind == "raw" and parts[0] == "calendar":
        return paths.calendar.relative_to(root).joinpath(*parts[1:])
    if parts[:2] == ["bike", "nationwide"]:
        return rel
    base = paths.raw if kind == "raw" else paths.processed
    # 기존 raw 폴더에 전국 자료만 남은 경우에도 이전한 서울 자료를 찾는다.
    scoped = len(parts) > 1 and parts[1] == SEOUL
    if base == root / kind:
        old = base.joinpath(*parts[: 2 if scoped else 1])
        if old.exists() or not (paths.area / kind / parts[0]).is_dir():
            return rel
        base = paths.area / kind
    if scoped:
        del parts[1]
    return base.relative_to(root).joinpath(*parts)


def input_path(root: Path, key: str | Path) -> Path:
    return FileStore(root).child(input_key(root, key))


def comparable_key(key: str) -> str:
    """Return the legacy comparison key only for documented Seoul moves."""
    if key.startswith("common/calendar/holiday/"):
        return "raw/" + key.removeprefix("common/")
    if key.startswith("regions/seoul/"):
        parts = key.split("/", 4)
        if len(parts) == 5 and parts[2] in ("raw", "processed"):
            kind, group, rest = parts[2:]
            if group in {"bike", "transit", "population", "event"}:
                return f"{kind}/{group}/seoul/{rest}"
            if group in {"weather", "terrain"}:
                return f"{kind}/{group}/{rest}"
    return key


def comparable_sources(hashes: dict[str, str]) -> dict[str, str]:
    """Compare moved Seoul inputs without modifying the stored manifest."""
    if not isinstance(hashes, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in hashes.items()
    ):
        raise ValueError("입력 버전 목록을 확인하세요.")
    result = {}
    for key, digest in hashes.items():
        key = comparable_key(key)
        if key in result and result[key] != digest:
            raise ValueError("이전 경로와 새 경로의 입력 버전이 다릅니다.")
        result[key] = digest
    return result


def seoul_source_metadata(
    hashes: dict[str, str], *, parent: dict | None = None, reread: dict[str, str] | None = None
) -> dict:
    """월별 공유 명세의 비교 키와 실제로 읽은 위치를 분리한다."""
    parent = parent or {}
    versions = comparable_sources(hashes)
    locations = dict(parent.get("source_locations", {}))
    files = dict.fromkeys((*parent.get("source_files", ()), *hashes))
    for name in files:
        key = comparable_key(name)
        if key != name:
            locations[key] = name
    # 정답 확장 시 다시 읽은 입력만 현재 위치로 갱신한다. 복사한 피처의 출처는 유지한다.
    for name in reread or ():
        key = comparable_key(name)
        if key == name:
            locations.pop(key, None)
        else:
            locations[key] = name
    return {
        "source_files": list(dict.fromkeys(comparable_key(p) for p in files)),
        "source_versions": [
            {"path": key, "sha256": digest} for key, digest in versions.items()
        ],
        **({"source_locations": locations} if locations or "source_locations" in parent else {}),
    }
