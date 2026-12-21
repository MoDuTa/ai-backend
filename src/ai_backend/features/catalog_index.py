"""한 번의 폴더 탐색 결과에서 등록 파일과 나머지 자료를 분류한다."""

import glob
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path, PurePosixPath

from ai_backend.features.drive_catalog import allowed_path
from ai_backend.features.regions import (
    NATIONWIDE,
    NON_DATA_DIRS,
    catalog_roots,
    is_regional_source,
    region_root,
)
from ai_backend.features.sharing_policy import restricted_directory, restricted_file
from ai_backend.storage.filesystem import CheckedFile

SUPPORTED_SUFFIXES = {".zip", ".csv", ".parquet", ".xlsx", ".json", ".gz", ".xml"}


@dataclass
class FileIndex:
    files: dict[str, Path]
    boundary: Path
    discovered: dict[Path, str]
    unreadable_dirs: set[Path] = field(default_factory=set)
    incomplete: bool = False
    _pending_explicit: set[Path] = field(default_factory=set)
    _explicit: dict[str, Path] = field(default_factory=dict)

    @classmethod
    def scan(cls, root: Path, region: str) -> "FileIndex":
        index = cls(files={}, boundary=root.resolve(strict=True), discovered={})
        area = region_root(root, region)
        index._pending_explicit.add(area / "archive")
        for kind, base in catalog_roots(root, region, index.unreadable_dirs):
            if kind is None:
                if not restricted_directory(base.relative_to(root)):
                    index._pending_explicit.add(base)
                continue
            index._walk(root, region, area, kind, base)
        return index

    def _walk(self, root, region, area, kind, base):
        try:
            # Python 3.14의 is_dir()은 권한 오류도 False로 바꾼다.
            if not stat.S_ISDIR(base.stat().st_mode):
                return
        except (FileNotFoundError, NotADirectoryError):
            return  # 선택 자료가 없는 Drive는 정상적인 빈 목록이다.
        except OSError:
            self.unreadable_dirs.add(base)
            return
        pending = [base]
        while pending:
            folder = pending.pop()
            try:
                before = self._directory_stat(root, folder)
                children, files = self._scan_folder(folder, root, region, area)
                if not os.path.samestat(before, self._directory_stat(root, folder)):
                    raise ValueError("조회 도중 폴더가 교체됐습니다.")
            except (OSError, ValueError):
                # 일부 항목을 읽은 뒤 실패해도 파일과 하위 탐색 대기열을 함께 폐기한다.
                self.unreadable_dirs.add(folder)
                continue

            pending.extend(children)
            for rel, path in files:
                if kind is None:
                    self._explicit[rel.as_posix()] = path
                    continue
                self.files[rel.as_posix()] = path
                if path.name in {"manifest.json", "quality.json"}:
                    continue
                if is_regional_source(rel, region):
                    processed = rel.parts[:3] == ("regions", region, "processed")
                    self.discovered[path] = "정제" if processed else kind

    def _directory_stat(self, root: Path, folder: Path) -> os.stat_result:
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("탐색 대상이 일반 폴더가 아닙니다.")
        self.checked(root, folder)
        return info

    @staticmethod
    def _scan_folder(folder, root, region, area):
        # 폴더 하나의 결과만 임시 보관하고 열거 전후의 실제 경로와 파일 ID를 대조한다.
        children, files = [], []
        with os.scandir(folder) as entries:
            for item in entries:
                if item.name.startswith(".") or item.is_symlink() or item.is_junction():
                    continue
                path = Path(item.path)
                if path.parent != folder:
                    raise ValueError("다른 폴더의 항목이 반환됐습니다.")
                if item.is_dir(follow_symlinks=False):
                    if folder == area and (item.name == "archive" or item.name in NON_DATA_DIRS):
                        continue
                    if path != root / NATIONWIDE and not restricted_directory(path.relative_to(root)):
                        children.append(path)
                    continue
                if path.suffix.lower() not in SUPPORTED_SUFFIXES or not item.is_file(
                    follow_symlinks=False
                ):
                    continue
                rel = PurePosixPath(*path.relative_to(root).parts)
                if not restricted_file(rel) and allowed_path(rel, region):
                    files.append((rel, path))
        return children, files

    def checked(self, root: Path, path: Path) -> Path:
        if path.resolve(strict=True) != self.boundary / path.relative_to(root):
            raise ValueError("탐색 도중 등록 자료의 실제 경로가 변경됐습니다.")
        return path

    def checked_files(
        self, root: Path, paths: set[Path], snapshots: dict[Path, CheckedFile] | None = None
    ) -> Iterator[Path]:
        # 등록 자료의 수록 기간을 읽기 전에 탐색 당시와 같은 경로인지 확인한다.
        for path in paths:
            try:
                if snapshots is not None:
                    snapshots[path] = CheckedFile.capture(path, self.boundary / path.relative_to(root))
                else:
                    self.checked(root, path)
                yield path
            except (OSError, ValueError):
                self.incomplete = True
                self.discovered.pop(path, None)  # 미등록 자료로 다시 노출하지 않는다.

    def registered_files(self, root: Path, region: str, pattern: Path) -> Iterator[Path]:
        """등록된 전국 대여소·보관 경로는 한 번만 읽고 자동 탐색 결과와 분리한다."""
        parts = pattern.parts
        if parts[:3] == ("regions", region, "archive"):
            prefix = Path(*parts[:3])
        elif parts[:4] == (*NATIONWIDE.parts, "station") and parts[5:6] == (region,):
            prefix = Path(*parts[:6])
        else:
            return self.match(pattern)

        # 날짜별 폴더는 이미 탐색했다. 월별 폴더 등은 선택한 지역 아래만 조회한다.
        matches = {base for base in self._pending_explicit if base.relative_to(root).full_match(prefix)}
        if matches:
            area = region_root(root, region)
            self._pending_explicit.difference_update(matches)
            for base in matches:
                self._walk(root, region, area, None, base)
        return chain(self.match(pattern), self._match(self._explicit, pattern))

    def match(self, pattern: Path) -> Iterator[Path]:
        return self._match(self.files, pattern)

    @staticmethod
    def _match(files: dict[str, Path], pattern: Path) -> Iterator[Path]:
        # Path.glob과 같이 '*'는 한 단계, '**'만 하위 경로 전체를 허용한다.
        regex = glob.translate(pattern.as_posix(), recursive=True, seps="/")
        matches = re.compile(regex, re.IGNORECASE if os.name == "nt" else 0).match
        return (path for key, path in files.items() if matches(key))

    def unregistered(self, root: Path, known: set[Path]) -> Iterator[tuple[Path, str]]:
        # 등록 자료를 분류하는 동안 바뀌거나 사라진 파일도 그룹에 노출하지 않는다.
        for path, kind in self.discovered.items():
            if path in known:
                continue
            try:
                CheckedFile.capture(path, self.boundary / path.relative_to(root))
            except (OSError, ValueError):
                self.incomplete = True
                continue
            yield path, kind
