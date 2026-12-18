"""File operations shared by local workflow checkpoints."""

from collections.abc import Callable
from pathlib import Path
from time import sleep


def windows_access[T](action: Callable[[], T]) -> T:
    for attempt in range(5):
        try:
            return action()
        except PermissionError as exc:
            if attempt == 4 or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            sleep(0.05)


def direct_path(root: Path, path: Path) -> bool:
    """Check every component before following it, including Windows junctions."""
    if not path.is_relative_to(root):
        return False
    current = root
    for part in ("", *path.relative_to(root).parts):
        if part == "..":
            return False
        current /= part
        if current.is_symlink() or current.is_junction():
            return False
    return path.resolve().is_relative_to(root.resolve())
