"""Path checks for local files and Drive for desktop (including Windows junctions)."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileStore:
    root: Path

    def checked(
        self, path: Path, message: str = "저장소 하위 연결 경로를 확인하세요."
    ) -> Path:
        """Allow a mounted root, never a redirected child or a parent traversal."""
        try:
            relative = path.absolute().relative_to(self.root.absolute())
        except ValueError as exc:
            raise ValueError(message) from exc
        if ".." in relative.parts or path.resolve() != self.root.resolve() / relative:
            raise ValueError(message)
        return path

    def child(self, relative: str | Path) -> Path:
        key = Path(relative)
        if key.anchor or not key.parts or ".." in key.parts:
            raise ValueError("저장소 기준 상대 경로를 사용하세요.")
        return self.checked(self.root / key)
