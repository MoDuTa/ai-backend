"""Publish a complete monthly training dataset to the team's Drive."""

import json
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.dataset_catalog import MONTH_PATTERN, shared_training_dir
from ai_backend.features.local_data import LOCAL_NOTICE, local_profile

DATASET_FILES = ("features.parquet", "targets.parquet", "manifest.json")
QUALITY_FILE = "quality.json"


def publish_monthly_dataset(
    folder: Path, output_dir: Path, drive: Path, *, expected_id: str | None = None
) -> Path:
    """Keep the relative layout and protect any existing shared copy."""
    relative = folder.resolve().relative_to(output_dir.resolve())
    if not MONTH_PATTERN.fullmatch(folder.name) or not (
        len(relative.parts) == 1
        or (len(relative.parts) == 2 and relative.parts[0].startswith("features-"))
    ):
        raise ValueError(f"공유할 월별 학습셋 경로를 확인하세요. {folder}")
    if not drive.is_dir():
        raise FileNotFoundError(f"공유 Drive 폴더를 찾을 수 없습니다. {drive}")
    drive_root = drive.resolve()
    destination = (shared_training_dir(drive_root) / relative).resolve()
    if destination == drive_root or not destination.is_relative_to(drive_root):
        raise ValueError(f"학습셋 공유 경로가 Drive 범위를 벗어납니다. {destination}")
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("month") != folder.name:
        raise ValueError(f"학습셋 manifest의 월이 폴더와 다릅니다. {folder}")
    if (
        manifest.get("local_only")
        or "elevation" in manifest.get("feature_groups", [])
        or local_profile(folder.parent.name)
        or "elevation_m" in pq.read_schema(folder / "features.parquet").names
    ):
        raise ValueError(LOCAL_NOTICE)
    names = DATASET_FILES
    if manifest.get("quality_file") or (folder / QUALITY_FILE).is_file():
        names += (QUALITY_FILE,)
    hashes = {
        name: sha256(manifest_bytes).hexdigest()
        if name == "manifest.json"
        else checksum(folder / name)
        for name in names
    }
    dataset_id = dataset_id_from_hashes(
        hashes["features.parquet"], hashes["targets.parquet"]
    )
    recorded_id = manifest.get("dataset_id")
    if (recorded_id is not None and dataset_id != recorded_id) or (
        expected_id is not None and dataset_id != expected_id
    ):
        raise ValueError(f"학습셋 체크섬이 기록과 다릅니다. {folder}")
    if destination == folder.resolve():
        return destination

    def check_existing() -> None:
        if all(
            (destination / name).is_file() and checksum(destination / name) == digest
            for name, digest in hashes.items()
        ):
            return
        raise FileExistsError(
            f"공유 Drive에 같은 월·피처 조합의 다른 학습셋이 있습니다. {destination}"
        )

    if destination.exists():
        check_existing()
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".dataset-") as temporary:
        staged = Path(temporary)
        for name, digest in hashes.items():
            shutil.copyfile(folder / name, staged / name)
            if checksum(staged / name) != digest:
                raise ValueError(f"공유 중 학습셋 파일이 변경됐습니다. {folder / name}")
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            check_existing()
    return destination
