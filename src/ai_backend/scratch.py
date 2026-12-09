"""Local workspace for intermediate datasets and learner inputs."""

import errno
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import gettempdir


def scratch_root() -> Path:
    configured = os.environ.get("MODUTA_SCRATCH_DIR", "").strip()
    root = Path(configured or gettempdir()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def check_space(folder: Path, required: int = 0) -> int:
    """Check only known bytes. Compressed inputs cannot predict a TSV's size."""
    free = disk_usage(folder).free
    if not free or free < required:
        raise OSError(
            errno.ENOSPC,
            f"임시 디스크 공간 부족 · 필요 {required:,} B · 여유 {free:,} B",
            str(folder),
        )
    return free


def scratch_status() -> str:
    try:
        folder = scratch_root()
        return f"{folder} · 여유 {check_space(folder) / 2**30:.1f} GiB"
    except OSError as exc:
        return f"임시 디스크 확인 실패 · {exc}"
