import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.custom_features import CustomFeature
from ai_backend.features.dataset_sharing import publish_monthly_dataset


@pytest.mark.parametrize(
    "flag,column,file",
    [
        (True, "rides", "features"),
        (False, "elevation_m", "features"),
        (False, "custom_123_1_elevation_m", "targets"),
    ],
)
def test_private_dataset_never_staged_on_drive(tmp_path, flag, column, file):
    output = tmp_path / "local"
    folder = output / "2024-01"
    folder.mkdir(parents=True)
    drive = tmp_path / "drive"
    drive.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"month": folder.name, "local_only": flag})
    )
    for part in ("features", "targets"):
        pq.write_table(
            pa.table({column if part == file else "rides": [1]}),
            folder / f"{part}.parquet",
        )
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_monthly_dataset(folder, output, drive)
    assert list(drive.iterdir()) == []


def test_dem_source_cannot_be_registered_under_an_alias():
    with pytest.raises(ValueError, match="로컬 전용"):
        CustomFeature(
            "지형",
            ("regions/daejeon/processed/station_elevation/2024.parquet",),
            "station",
            ("station_no",),
            "available_at",
            ("value",),
            10,
            "daejeon",
        )
