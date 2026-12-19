"""서울 Q04 평가 키는 ID별로 한 번, 재채점 결과는 실행별로 독립 게시한다."""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ai_backend.core.paths import RegionPaths
from ai_backend.features.data_versions import checksum
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.features.sharing_policy import run_local_only
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.q04 import STATION, read_manifest, verify

SET_ID = re.compile(r"seoul-q04-[0-9a-f]{20}")
SCORE_ID = re.compile(r"q04-[0-9a-f]{12}")


def _inside(root: Path, path: Path):
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Q04 저장 경로 밖의 파일은 사용할 수 없습니다.")
    return path


def shared_root(drive: Path):
    if not drive.is_dir():
        raise FileNotFoundError("공유 Drive 경로를 확인하세요.")
    return FileStore(drive).checked(RegionPaths(drive).evaluation)


def _members(folder, meta):
    yield _inside(folder, folder / "manifest.json")
    for month in meta["months"]:
        for filename in ("manifest.json", "keys.parquet"):
            yield _inside(folder, folder / month / filename)


def _shareable(folder):
    meta = read_manifest(folder)
    # v1의 실측 정답과 기준선에 쓰는 입력만 허용한다.
    allowed = {STATION.as_posix(), *TARGET_EVIDENCE_FILES}
    allowed.update(
        key.replace("processed/bike/seoul/", "regions/seoul/processed/bike/")
        for key in tuple(allowed)
    )
    if (
        meta.get("local_only")
        or not meta["inputs"]
        or any(
            key not in allowed
            and not re.fullmatch(
                r"(?:processed/bike/seoul|regions/seoul/processed/bike)/(rental_10min|inventory)/[0-9]{4}-[0-9]{2}\.parquet",
                key,
            )
            for key in meta["inputs"]
        )
    ):
        raise ValueError("공유할 수 없는 Q04 입력입니다.")
    return meta


def _stage_set(source: Path, staged: Path, meta: dict, progress):
    for item in _members(source, meta):
        target = staged / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if item.suffix == ".parquet":
            progress(f"{item.parent.name} · Q04 평가 키 복사")
        copyfile(item, target)
    verify(staged)


def _copy_set(source: Path, root: Path, progress):
    """완성된 월별 파일만 복사한다. 기존 키와 scores 폴더는 덮어쓰지 않는다."""
    meta = _shareable(source)
    dest = _inside(root, root / source.name)
    if not dest.exists():
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".q04-") as temp:
            staged = Path(temp) / source.name
            _stage_set(source, staged, meta, progress)
            try:
                commit_directory(staged, dest)
            except OSError:
                if not dest.exists():
                    raise
    for item in _members(dest, meta):
        if not item.is_file():
            raise ValueError(f"기존 Q04 평가셋이 불완전합니다. {item.name}")
    verify(dest)
    return dest


def publish_set(folder: Path, drive: Path, *, progress=print):
    progress("로컬 Q04 평가셋 검증")
    verify(folder)
    return _copy_set(folder, shared_root(drive), progress)


def _repair_cache(folder: Path, source: Path, progress):
    """검증이 끝난 동일 ID의 평가 파일만 교체하고 로컬 scores는 그대로 둔다."""
    if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
        raise ValueError("Q04 로컬 캐시 경로를 확인하세요.")
    progress("Q04 로컬 평가셋 손상 · Drive 사본 검증 및 복구")
    with TemporaryDirectory(dir=folder.parent, prefix=".q04-repair-") as temp:
        # Drive 동기화가 덜 끝났거나 복사에 실패하면 로컬 파일을 건드리지 않는다.
        staged = Path(temp) / folder.name
        meta = _shareable(source)
        _stage_set(source, staged, meta, progress)
        targets = list(_members(folder, meta))
        for target in targets:
            if (
                target.parent.is_symlink()
                or target.parent.is_junction()
                or target.is_symlink()
                or (target.exists() and not target.is_file())
            ):
                raise ValueError(f"Q04 복구 경로를 확인하세요. {target.name}")
        # 같은 ID는 월별 체크섬도 같다. 중간에 멈춰도 다음 요청에서 재시도할 수 있다.
        for target in reversed(targets):
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / target.relative_to(folder)).replace(target)
    verify(folder)
    return folder


def cache_set(root: Path, set_id: str, drive: Path | None, *, progress=print):
    if not SET_ID.fullmatch(set_id):
        raise ValueError("올바르지 않은 Q04 평가셋 ID입니다.")
    folder = _inside(root, root / set_id)
    if folder.exists():
        try:
            verify(folder)
        except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError):
            if drive is None:
                raise
            shared = shared_root(drive)
            return _repair_cache(folder, _inside(shared, shared / set_id), progress)
        return folder
    if drive is None:
        raise ValueError("공유 Drive 연결이 필요합니다.")
    shared = shared_root(drive)
    return _copy_set(_inside(shared, shared / set_id), root, progress)


def _read_score(path, set_id, *, shared):
    report = json.loads(path.read_bytes())
    if (
        not SCORE_ID.fullmatch(path.stem)
        or report["evaluation_id"] != path.stem
        or report["set_id"] != set_id
        or not isinstance(report["created_at"], str)
        or any(
            not isinstance(report[k], dict) or not report[k]
            for k in ("models", "overall", "monthly")
        )
    ):
        raise ValueError("Q04 평가셋과 재채점 기록이 일치하지 않습니다.")
    if shared and (
        report.get("local_only") is not False
        or any(run_local_only(model) for model in report["models"].values())
    ):
        raise ValueError("로컬 전용 또는 공유 범위가 확인되지 않은 결과입니다.")
    return report


def publish_score(folder: Path, score_id: str, drive: Path, *, progress=print):
    if not SCORE_ID.fullmatch(score_id):
        raise ValueError("올바르지 않은 Q04 재채점 ID입니다.")
    source = _inside(folder, folder / "scores" / f"{score_id}.json")
    digest = checksum(source)
    _read_score(source, folder.name, shared=True)
    dest = publish_set(folder, drive, progress=progress)
    scores = _inside(dest, dest / "scores")
    scores.mkdir(exist_ok=True)
    path = _inside(scores, scores / source.name)
    if not path.exists():
        with TemporaryDirectory(dir=scores, prefix=".score-") as temp:
            staged = Path(temp) / source.name
            copyfile(source, staged)
            if checksum(staged) != digest:
                raise ValueError("복사 중 재채점 결과가 변경됐습니다.")
            # Windows rename은 기존 파일을 보호한다. POSIX에서는 링크 생성으로
            # 동시 게시 중에도 다른 실행 파일을 교체하지 않게 한다.
            try:
                if os.name == "nt":
                    staged.rename(path)
                else:
                    os.link(staged, path)
            except FileExistsError:
                pass
    if checksum(path) != digest:
        raise ValueError("같은 ID의 다른 재채점 결과가 있어 기존 파일을 보존했습니다.")
    return path


@dataclass
class Entry:
    meta: dict
    locations: set[str] = field(default_factory=set)
    reports: dict[str, dict] = field(default_factory=dict)
    published: set[str] = field(default_factory=set)


def catalog(root: Path, drive: Path | None):
    """목록에서는 작은 명세와 결과만 읽고 키 파일은 실제 사용 시 검증한다."""
    entries: dict[str, Entry] = {}
    warnings = []
    errors = (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError)
    for shared, label in ((False, "로컬"), (True, "Drive")):
        if shared and drive is None:
            continue
        try:
            base = shared_root(drive) if shared else root
            folders = sorted(base.glob("seoul-q04-*"))
        except errors as exc:
            warnings.append(f"{label} 목록 확인 실패 · {exc}")
            continue
        for folder in folders:
            if not SET_ID.fullmatch(folder.name):
                continue
            try:
                _inside(base, folder)
                _inside(folder, folder / "manifest.json")
                meta = _shareable(folder) if shared else read_manifest(folder)
                entry = entries.setdefault(folder.name, Entry(meta))
                entry.locations.add(label)
                paths = list(_inside(folder, folder / "scores").glob("q04-*.json"))
            except errors as exc:
                warnings.append(f"{label} · {folder.name} 확인 실패 · {exc}")
                continue
            for path in paths:
                try:
                    report = _read_score(
                        _inside(folder, path), folder.name, shared=shared
                    )
                    if entry.reports.setdefault(path.stem, report) != report:
                        raise ValueError("같은 ID의 다른 결과가 있습니다.")
                    if shared:
                        entry.published.add(path.stem)
                except errors as exc:
                    warnings.append(f"{label} · {path.name} 확인 실패 · {exc}")
    return entries, warnings
