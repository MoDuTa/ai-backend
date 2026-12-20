"""한 번의 폴더 탐색 결과에서 등록 파일과 나머지 자료를 분류한다."""

import glob
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass, field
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
    _archive: dict[str, Path] | None = None

    @classmethod
    def scan(cls, root: Path, region: str) -> "FileIndex":
        index = cls(files={}, boundary=root.resolve(strict=True), discovered={})
        area = region_root(root, region)
        for kind, base in catalog_roots(root, region, index.unreadable_dirs):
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
                # 대기 중에 연결 폴더로 바뀌었으면 그 아래의 파일을 열거하지 않는다.
                if folder.resolve(strict=True) != self.boundary / folder.relative_to(root):
                    self.unreadable_dirs.add(folder)
                    continue
                self._scan_folder(folder, pending, root, region, area, kind)
            except OSError:
                # 한 폴더가 동기화 중이어도 다른 등록 자료는 계속 표시한다.
                self.unreadable_dirs.add(folder)

    def _scan_folder(self, folder, pending, root, region, area, kind):
        # 탐색 시에는 scandir가 제공한 파일 유형을 재사용한다.
        with os.scandir(folder) as entries:
            for item in entries:
                if item.name.startswith(".") or item.is_symlink() or item.is_junction():
                    continue
                path = folder / item.name
                if item.is_dir(follow_symlinks=False):
                    if folder == area and (item.name == "archive" or item.name in NON_DATA_DIRS):
                        continue
                    if path != root / NATIONWIDE and not restricted_directory(path.relative_to(root)):
                        pending.append(path)
                    continue
                if path.suffix.lower() not in SUPPORTED_SUFFIXES or not item.is_file(
                    follow_symlinks=False
                ):
                    continue
                rel = PurePosixPath(*path.relative_to(root).parts)
                if restricted_file(rel) or not allowed_path(rel, region):
                    continue
                if kind is None:
                    self._archive[rel.as_posix()] = path
                    continue
                self.files[rel.as_posix()] = path
                if item.name in {"manifest.json", "quality.json"}:
                    continue
                if is_regional_source(rel, region):
                    processed = rel.parts[:3] == ("regions", region, "processed")
                    self.discovered[path] = "정제" if processed else kind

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
        """기존에 명시한 보관 경로만 별도 조회하고 자동 탐색 결과에는 섞지 않는다."""
        if pattern.parts[:3] != ("regions", region, "archive"):
            return self.match(pattern)
        if self._archive is None:
            area = region_root(root, region)
            archive = area / "archive"
            self._archive = {}
            self._walk(root, region, area, None, archive)
        return self._match(self._archive, pattern)

    def match(self, pattern: Path) -> Iterator[Path]:
        return self._match(self.files, pattern)

    @staticmethod
    def _match(files: dict[str, Path], pattern: Path) -> Iterator[Path]:
        # Path.glob과 같이 '*'는 한 단계, '**'만 하위 경로 전체를 허용한다.
        regex = glob.translate(pattern.as_posix(), recursive=True, seps="/")
        matches = re.compile(regex, re.IGNORECASE if os.name == "nt" else 0).match
        return (path for key, path in files.items() if matches(key))

    def unregistered(self, known: set[Path]) -> Iterator[tuple[Path, str]]:
        return ((path, kind) for path, kind in self.discovered.items() if path not in known)
