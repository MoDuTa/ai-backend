"""Legacy storage contracts shared by the UI, training and PC Worker."""

import pytest

from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.features.regions import regional_output, resolve_regional_input
from ai_backend.training.prediction_horizons import PredictionHorizon


@pytest.mark.parametrize("minutes,part", [(30, "horizon-30m"), (60, ""), (120, "horizon-120m-v2")])
def test_existing_roots_with_partial_regional_data(tmp_path, minutes, part):
    drive = tmp_path / "drive"
    area = drive / "regions/seoul"
    (area / "config").mkdir(parents=True)
    (area / "raw/bike/daily_usage").mkdir(parents=True)
    horizon = PredictionHorizon(minutes)
    assert horizon.dataset_root(shared_training_dir(drive)) == drive / "training_sets" / part
    assert horizon.model_root(drive) == drive / "models" / part
    daejeon = drive / "regions/daejeon"
    assert shared_training_dir(drive, "daejeon") == daejeon / "training_sets"
    local = tmp_path / "local"
    assert regional_output(horizon.dataset_root(local), "daejeon") == local / part / "regions/daejeon"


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
