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


@pytest.mark.parametrize("invalid", ["duplicate", "shortcut"])
def test_remote_drive_api_resolves_seoul_per_artifact(invalid):
    from ai_backend.drive.auth import DriveError
    from ai_backend.drive.client import FOLDER
    from ai_backend.drive.training_requests import TrainingStore

    def folder(name, key):
        return {"name": name, "id": key, "mimeType": FOLDER}

    tree = {
        "drive": [folder("regions", "regions-id"), folder("models", "legacy-models")],
        "regions-id": [folder("seoul", "seoul-folder")],
        "seoul-folder": [folder("training_sets", "seoul-datasets"), folder("models", "new-models")],
    }
    calls = []

    class Store(TrainingStore):
        root = "drive"

        def _children(self, parent):
            calls.append(parent)
            yield from tree[parent]

    store = Store.__new__(Store)
    assert store._shared_folder("training_sets") == "seoul-datasets"
    assert calls == ["drive", "regions-id", "seoul-folder"]
    if invalid == "duplicate":
        tree["drive"].append(folder("regions", "second-regions"))
    else:
        tree["drive"][0]["mimeType"] = "application/vnd.google-apps.shortcut"
    calls.clear()
    assert store._shared_folder("models") == "legacy-models"
    assert calls == ["drive"]
    with pytest.raises(DriveError):
        store._shared_folder("training_sets")
    # 기존 경로 자체가 잘못된 경우 지역 폴더로 우회해서는 안 된다.
    tree["drive"] = [folder("regions", "regions-id"), folder("models", "legacy-models"),
                     folder("models", "duplicate-models")]
    with pytest.raises(DriveError):
        store._shared_folder("models")


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_monthly_data_unchanged_after_relocation(tmp_path, minutes, monkeypatch):
    import duckdb
    from test_monthly_feature_selection import write_fixture

    from ai_backend.features.build_monthly_dataset import build_monthly_dataset
    from ai_backend.features.dataset_catalog import list_datasets
    from ai_backend.features.dataset_sharing import publish_monthly_dataset
    from ai_backend.preprocessing.recent_usage import build_recent_usage

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    drive = tmp_path / "drive"

    write_fixture(drive)
    build_recent_usage(drive, "2024-05")
    horizon = PredictionHorizon(minutes)

    def build(name):
        root = tmp_path / name
        build_monthly_dataset(
            drive, root, "2024-05", ("holidays", "weather", "rental10"), horizon=horizon
        )
        return next(horizon.dataset_root(root).glob("features-*/2024-05"))

    before = build("before")
    area = drive / "regions/seoul"
    (area / "processed").mkdir(parents=True)
    (drive / "common").mkdir()
    (drive / "raw/calendar").rename(drive / "common/calendar")
    (drive / "processed/bike/seoul").rename(area / "processed/bike")
    (drive / "processed/weather").rename(area / "processed/weather")
    # Empty legacy parents and unrelated nationwide files can remain after a move.
    (drive / "raw/bike/nationwide").mkdir(parents=True)
    after = build("after")
    # 새로 만드는 경우와 별도로, 이전 전에 생성한 학습셋을 그대로 재개한다.
    import json

    from ai_backend.flows.training_pipeline import matching_sources
    from ai_backend.flows.workflow_state import WorkflowRequest

    request = WorkflowRequest(
        drive=str(drive), datasets=str(tmp_path / "before"), models="", tracking="",
        training=("2024-05",), start="2024-06", end="2024-06",
        features=("holidays", "weather", "rental10"), prepare_missing=False,
        max_minutes=minutes,
    )
    saved = before / "manifest.json"
    original = saved.read_bytes()
    record = json.loads(original)
    matching_sources(request, "2024-05", record)
    assert saved.read_bytes() == original and record == json.loads(original)
    record["source_versions"][0]["sha256"] = "changed"
    with pytest.raises(ValueError, match="입력 버전"):
        matching_sources(request, "2024-05", record)

    for name in ["features.parquet", "targets.parquet"]:

        def rows(folder, name=name):
            return duckdb.sql(
                "SELECT * FROM read_parquet(?) ORDER BY ALL",
                params=[str(folder / name)],
            ).fetchall()

        assert rows(before) == rows(after)
    entries = list_datasets(drive, tmp_path / "after", horizon=horizon)
    for label in ["공휴일", "10분 대여·반납 집계"]:
        assert next(entry for entry in entries if entry.name == label).files
    dest = publish_monthly_dataset(after, tmp_path / "after", drive)
    assert dest == area / "training_sets" / after.relative_to(tmp_path / "after")
    # 롤백 시 구버전은 경로 변환 없이 기존 키와 체크섬을 직접 비교한다.
    relocated = json.loads((after / "manifest.json").read_bytes())
    legacy = json.loads(original)
    assert relocated["source_files"] == legacy["source_files"]
    assert relocated["source_versions"] == legacy["source_versions"]
    locations = relocated["source_locations"]
    assert any(p.startswith("common/calendar/") for p in locations.values())
    assert any(p.startswith("regions/seoul/processed/bike/") for p in locations.values())
    matching_sources(request, "2024-05", relocated)
    (area / "processed/bike").rename(drive / "processed/bike/seoul")
    (area / "processed/weather").rename(drive / "processed/weather")
    (drive / "common/calendar").rename(drive / "raw/calendar")
    matching_sources(request, "2024-05", relocated)


def test_legacy_seoul_input_definition_follows_relocation(tmp_path):
    from pathlib import PurePosixPath

    target = tmp_path / "regions/seoul/processed/bike/user.csv"
    target.parent.mkdir(parents=True)
    target.touch()
    old = PurePosixPath("processed/bike/seoul/user.csv")
    assert resolve_regional_input(tmp_path, old, "seoul") == target
    with pytest.raises(ValueError):
        resolve_regional_input(tmp_path, old, "daejeon")


def test_migration_never_masks_a_different_checksum():
    from ai_backend.storage.inputs import comparable_sources

    old = "processed/bike/seoul/rental_10min/2024-05.parquet"
    new = "regions/seoul/processed/bike/rental_10min/2024-05.parquet"
    assert comparable_sources({new: "a"}) == {old: "a"}
    with pytest.raises(ValueError):
        comparable_sources({old: "a", new: "b"})


def test_seoul_calendar_custom_source_only_allows_common_holidays(tmp_path):
    from pathlib import PurePosixPath

    legacy = PurePosixPath("raw/calendar/holiday/year.csv")
    common = tmp_path / "common/calendar/holiday/year.csv"
    common.parent.mkdir(parents=True)
    common.touch()
    assert resolve_regional_input(tmp_path, legacy, "seoul") == common
    for key in ("common/calendar/private.csv", "common/other/year.csv"):
        with pytest.raises(ValueError):
            resolve_regional_input(tmp_path, PurePosixPath(key), "seoul")
    old = tmp_path / legacy
    old.parent.mkdir(parents=True)
    old.touch()
    assert resolve_regional_input(tmp_path, legacy, "seoul") == old
