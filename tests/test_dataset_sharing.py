import os
import subprocess
from pathlib import Path

import pytest

from ai_backend.features.dataset_sharing import publish_monthly_dataset


@pytest.mark.parametrize(
    "linked_path",
    (
        "training_sets",
        "training_sets/features-base",
        "training_sets/features-base/2024-05",
        "regions/seoul/training_sets",
        "regions/seoul/training_sets/features-base/2024-05",
    ),
)
def test_publishing_rejects_a_destination_outside_drive(
    tmp_path: Path, linked_path: str
) -> None:
    drive = tmp_path / "drive"
    outside = tmp_path / "outside"
    outside.mkdir()
    link = drive / linked_path
    link.parent.mkdir(parents=True)
    if os.name == "nt":
        # Directory junctions exercise Windows path resolution without symlink privileges.
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/j", str(link), str(outside)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(outside, target_is_directory=True)

    output = tmp_path / "local"
    folder = output / "features-base" / "2024-05"
    folder.mkdir(parents=True)

    with pytest.raises(ValueError, match="학습셋 공유 경로가 Drive 범위를 벗어납니다"):
        publish_monthly_dataset(folder, output, drive)
    assert not list(outside.iterdir())
