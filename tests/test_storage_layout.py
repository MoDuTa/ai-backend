"""Legacy storage contracts shared by the UI, training and PC Worker."""

import pytest

from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.features.regions import regional_output, resolve_regional_input
from ai_backend.training.prediction_horizons import PredictionHorizon


@pytest.mark.parametrize(
    "minutes,part", [(30, "horizon-30m"), (60, ""), (120, "horizon-120m-v2")]
)
def test_existing_roots_with_partial_regional_data(tmp_path, minutes, part):
    drive = tmp_path / "drive"
    area = drive / "regions/seoul"
    (area / "config").mkdir(parents=True)
    (area / "raw/bike/daily_usage").mkdir(parents=True)
    horizon = PredictionHorizon(minutes)
    assert (
        horizon.dataset_root(shared_training_dir(drive))
        == drive / "training_sets" / part
    )
    assert horizon.model_root(drive) == drive / "models" / part
    daejeon = drive / "regions/daejeon"
    assert shared_training_dir(drive, "daejeon") == daejeon / "training_sets"
    local = tmp_path / "local"
    assert (
        regional_output(horizon.dataset_root(local), "daejeon")
        == local / part / "regions/daejeon"
    )


def test_relocated_nationwide_user_input(tmp_path):
    from pathlib import PurePosixPath

    old = PurePosixPath("raw/bike/nationwide/daily_usage/seoul/2024/05/common.csv")
    target = tmp_path / "regions/seoul/raw/bike/daily_usage/2024/05/common.csv"
    target.parent.mkdir(parents=True)
    target.touch()
    assert resolve_regional_input(tmp_path, old, "seoul") == target
    with pytest.raises(ValueError):
        resolve_regional_input(tmp_path, old, "daejeon")


def test_local_settings_respect_command_line_and_environment(tmp_path, monkeypatch):
    from ai_backend.core import settings

    monkeypatch.setenv("MODUTA_DRIVE_ROOT", "")
    monkeypatch.delenv("MODUTA_MLFLOW_DIR", raising=False)
    assert settings.drive_root() is None
    assert settings.tracking_dir().as_posix() == "data/mlflow"
    monkeypatch.setenv("MODUTA_DRIVE_ROOT", str(tmp_path / "공유"))
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    assert settings.drive_root() == tmp_path / "공유"
    assert settings.drive_root(tmp_path) == tmp_path
    assert settings.tracking_dir() == tmp_path / "tracking"


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_regional_storage_roots(tmp_path, region):
    from ai_backend.core.paths import RegionPaths

    area = tmp_path / "regions" / region
    (area / "processed").mkdir(parents=True)
    paths = RegionPaths(tmp_path, region)
    for name in (
        "raw",
        "processed",
        "models",
        "training_sets",
        "config",
        "evaluation",
        "tuning_studies",
    ):
        assert getattr(paths, name) == area / name
    assert shared_training_dir(tmp_path, region) == area / "training_sets"
    assert (
        PredictionHorizon(120).model_root(tmp_path, region)
        == area / "models/horizon-120m-v2"
    )
    assert not paths.training_sets.exists()


def test_existing_results_are_kept_during_input_migration(tmp_path):
    from ai_backend.core.paths import RegionPaths

    (tmp_path / "regions/seoul/processed").mkdir(parents=True)
    (tmp_path / "training_sets").mkdir()
    assert RegionPaths(tmp_path).training_sets == tmp_path / "training_sets"
    with pytest.raises(ValueError):
        RegionPaths(tmp_path, "../seoul")


def test_local_and_shared_files_use_the_same_boundary(tmp_path):
    from ai_backend.storage.filesystem import FileStore

    store = FileStore(tmp_path)
    assert store.child("2025-05/manifest.json") == tmp_path / "2025-05/manifest.json"
    for path in ("../escape", tmp_path.absolute(), "a/../other"):
        with pytest.raises(ValueError):
            store.child(path)


def test_remote_drive_api_resolves_seoul_per_artifact():
    from ai_backend.drive.training_requests import TrainingStore

    class Store:
        def _folders(self, parent, pattern):
            import re

            tree = {
                "drive": {"regions": "r", "models": "old"},
                "r": {"seoul": "s", "daejeon": "d"},
                "s": {"training_sets": "datasets", "models": "new"},
            }
            return {k: v for k, v in tree[parent].items() if re.fullmatch(pattern, k)}

        root = "drive"

    assert TrainingStore._shared_folder(Store(), "training_sets") == "datasets"
    assert TrainingStore._shared_folder(Store(), "models") == "old"
