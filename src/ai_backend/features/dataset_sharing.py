"""Publish a complete monthly training dataset to the team's Drive."""

import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.dataset_catalog import MONTH_PATTERN, shared_training_dir
from ai_backend.features.sharing_policy import check_dataset
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.prediction_horizons import PredictionHorizon

DATASET_FILES = ("features.parquet", "targets.parquet", "manifest.json")
QUALITY_FILE = "quality.json"


def publish_monthly_dataset(
    folder: Path, output_dir: Path, drive: Path, *, expected_id: str | None = None
) -> Path:
    """Keep the relative layout and protect any existing shared copy."""
    relative = FileStore(output_dir).checked(folder).resolve().relative_to(output_dir.resolve())
    parts = relative.parts
    version = parts[0] if parts and parts[0].startswith("horizon-") else None
    if version:
        parts = parts[1:]
    if not MONTH_PATTERN.fullmatch(folder.name) or not (
        len(parts) == 1 or (len(parts) == 2 and parts[0].startswith("features-"))
    ):
        raise ValueError(f"공유할 월별 학습셋 경로를 확인하세요. {folder}")
    if not drive.is_dir():
        raise FileNotFoundError(f"공유 Drive 폴더를 찾을 수 없습니다. {drive}")
    drive_root = drive.resolve()
    destination = FileStore(drive_root).checked(
        shared_training_dir(drive_root) / relative,
        "학습셋 공유 경로가 Drive 범위를 벗어납니다.",
    )
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("month") != folder.name:
        raise ValueError(f"학습셋 manifest의 월이 폴더와 다릅니다. {folder}")
    minutes = manifest.get("max_minutes", 60)
    horizon = PredictionHorizon(minutes)
    if version != horizon.dataset_folder:
        raise ValueError("공유 경로와 학습셋의 예측 시간이 다릅니다.")
    if minutes == 120 and manifest.get("target_columns") != list(
        horizon.target_columns
    ):
        raise ValueError("120분 학습셋의 60~120분 정답 열을 확인하세요.")
    check_dataset(folder, manifest)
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
    local_temp = Path(tempfile.gettempdir()).resolve()
    if local_temp.is_relative_to(drive_root):
        raise ValueError("공유 전 검사에 사용할 로컬 임시 폴더가 필요합니다.")
    with TemporaryDirectory(dir=local_temp) as snapshot:
        pinned = Path(snapshot)
        for name, digest in hashes.items():
            shutil.copyfile(folder / name, pinned / name)
            if checksum(pinned / name) != digest:
                raise ValueError(f"공유 중 학습셋 파일이 변경됐습니다. {folder / name}")
        check_dataset(pinned, manifest)
        return _publish_snapshot(pinned, destination, check_existing)


def _publish_snapshot(pinned, destination, check_existing):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".dataset-") as temporary:
        staged = Path(temporary)
        for source in pinned.iterdir():
            shutil.copyfile(source, staged / source.name)
            if checksum(staged / source.name) != checksum(source):
                raise ValueError(f"공유 파일 체크섬 불일치 · {source.name}")
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            check_existing()
    return destination
