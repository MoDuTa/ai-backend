"""Content identities used by generated datasets and MLflow inputs."""

import subprocess
from hashlib import file_digest, sha256
from pathlib import Path


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dataset_checksum(paths: tuple[Path, Path]) -> str:
    return dataset_id_from_hashes(checksum(paths[0]), checksum(paths[1]))


def dataset_id_from_hashes(features: str, targets: str) -> str:
    return sha256(bytes.fromhex(features) + bytes.fromhex(targets)).hexdigest()


def file_versions(paths: tuple[Path, ...]) -> tuple:
    return tuple(
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        for stat in (path.stat() for path in paths)
    )


def code_version() -> dict:
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(changes)}
