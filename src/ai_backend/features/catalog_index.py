"""한 번의 폴더 탐색 결과에서 등록 파일과 나머지 자료를 분류한다."""

import glob
import os
import re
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
from ai_backend.features.sharing_policy import restricted_file

SUPPORTED_SUFFIXES = {".zip", ".csv", ".parquet", ".xlsx", ".json", ".gz", ".xml"}


@dataclass
class FileIndex:
    files: dict[str, Path]
    discovered: dict[Path, str]
    unreadable_dirs: set[Path] = field(default_factory=set)

    @classmethod
    def scan(cls, root: Path, region: str) -> "FileIndex":
        index = cls({}, {})
        area = region_root(root, region)
        boundary = root.resolve()
        for kind, base in catalog_roots(root, region, index.unreadable_dirs):
            try:
                if not base.is_dir() or base.resolve() != boundary / base.relative_to(root):
                    continue
            except OSError:
                index.unreadable_dirs.add(base)
                continue
            pending = [base]
            while pending:
                folder = pending.pop()
                try:
                    index._scan_folder(folder, pending, root, region, area, kind)
                except OSError:
                    # 한 폴더가 동기화 중이어도 다른 등록 자료는 계속 표시한다.
                    index.unreadable_dirs.add(folder)
        return index

    def _scan_folder(self, folder, pending, root, region, area, kind):
        # scandir가 제공한 파일 유형을 재사용한다. 파일별 resolve/stat은
        # 동기화 Drive에서 각각 별도 I/O가 될 수 있다.
        with os.scandir(folder) as entries:
            for item in entries:
                if item.name.startswith(".") or item.is_symlink() or item.is_junction():
                    continue
                path = folder / item.name
                if item.is_dir(follow_symlinks=False):
                    if folder == area and item.name in NON_DATA_DIRS:
                        continue
                    if path != root / NATIONWIDE:
                        pending.append(path)
                    continue
                if path.suffix.lower() not in SUPPORTED_SUFFIXES or not item.is_file(
                    follow_symlinks=False
                ):
                    continue
                rel = PurePosixPath(*path.relative_to(root).parts)
                if restricted_file(rel) or not allowed_path(rel, region):
                    continue
                self.files[rel.as_posix()] = path
                if item.name in {"manifest.json", "quality.json"}:
                    continue
                if is_regional_source(rel, region):
                    processed = rel.parts[:3] == ("regions", region, "processed")
                    self.discovered[path] = "정제" if processed else kind

    def match(self, pattern: Path) -> Iterator[Path]:
        # Path.glob과 같이 '*'는 한 단계, '**'만 하위 경로 전체를 허용한다.
        regex = glob.translate(pattern.as_posix(), recursive=True, seps="/")
        matches = re.compile(regex, re.IGNORECASE if os.name == "nt" else 0).match
        return (path for key, path in self.files.items() if matches(key))

    def unregistered(self, known: set[Path]) -> Iterator[tuple[Path, str]]:
        return ((path, kind) for path, kind in self.discovered.items() if path not in known)
