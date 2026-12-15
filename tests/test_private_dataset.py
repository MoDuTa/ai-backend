import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_model_c_training import make_training_fixture

from ai_backend.features.custom_features import CustomFeature
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import publish_run
from ai_backend.training.study_sharing import publish_study
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tune_model_c import study_summary, tune_model_c
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space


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


@pytest.mark.parametrize(
    "source",
    [
        {"source_versions": [{"path": "raw/123.img"}]},
        {"source_files": ["raw/123.dt1"]},
        {"custom_features": {"test": {"files": ["raw/123.DT2"], "values": ["value"]}}},
        {"source_versions": [{"path": "raw/123.DT0"}]},
    ],
)
def test_private_input_extension_blocks_publication(tmp_path, source):
    folder = tmp_path / "local" / "2024-01"
    folder.mkdir(parents=True)
    drive = tmp_path / "drive"
    drive.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"month": folder.name, **source}))
    for part in ("features", "targets"):
        pq.write_table(pa.table({"value": [1]}), folder / f"{part}.parquet")
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_monthly_dataset(folder, folder.parent, drive)
    assert not list(drive.iterdir())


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


@pytest.mark.parametrize("month", ["2024-01", "2024-02", "2024-03"])
def test_private_training_validation_or_test_month_stays_local(
    tmp_path, monkeypatch, month
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    models = tmp_path / "models"
    tracking = tmp_path / "tracking"
    path = datasets / "features-base" / month / "manifest.json"
    manifest = json.loads(path.read_bytes())
    path.write_text(json.dumps({**manifest, "local_only": True}))
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    private_fit = month != "2024-03"
    saved = train_model_c(
        datasets,
        models,
        selection,
        rounds=1,
        tracking_dir=tracking,
        require_tracking=True,
        share_drive=drive if private_fit else None,
    )
    run = read_model_run(saved, "local")
    assert run.manifest["local_only"] is private_fit
    assert len(run.files) == 4
    if private_fit:
        with pytest.raises(ValueError, match="로컬 전용"):
            publish_run(saved, drive)
    result = evaluate_saved_model(
        run,
        datasets,
        "2024-03",
        "2024-03",
        evaluation_kind="independent_test",
        record_to=models,
        tracking_dir=tracking,
        share_drive=drive,
    )
    evaluation = models / "evaluations" / run.identity / result["evaluation_id"]
    assert json.loads((evaluation / "manifest.json").read_bytes())["local_only"]
    assert "로컬 전용" in result["record_warning"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_run(evaluation, drive)
    assert not list(drive.iterdir())


def test_legacy_evaluation_keeps_original_folder_restriction(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    sets, _ = make_training_fixture(tmp_path)
    datasets = sets / "features-base"
    models, tracking, drive = (
        tmp_path / "models",
        tmp_path / "tracking",
        tmp_path / "drive",
    )
    drive.mkdir()
    saved = train_model_c(
        datasets,
        models,
        Selection("legacy", ("2024-01",), "2024-02", "2024-02"),
        rounds=1,
        tracking_dir=tracking,
        require_tracking=True,
    )
    run = read_model_run(saved, "local")
    assert not run.manifest["local_only"]
    # legacy 학습셋은 프로필에 경로 정보가 없고 원본 폴더명만 제한 근거다.
    private = datasets.rename(sets / "dem")
    result = evaluate_saved_model(
        run,
        private,
        "2024-03",
        "2024-03",
        evaluation_kind="independent_test",
        record_to=models,
        tracking_dir=tracking,
        share_drive=drive,
    )
    evaluation = models / "evaluations" / run.identity / result["evaluation_id"]
    assert json.loads((evaluation / "manifest.json").read_bytes())["local_only"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_run(evaluation, drive)
    assert not list(drive.iterdir())


@pytest.mark.parametrize("source", ["normal", "path", "parquet", "validation_folder"])
def test_training_policy_checks_source_versions_and_target_metadata(tmp_path, source):
    datasets, _ = make_training_fixture(tmp_path)
    profile = "features-base"
    months = ("2024-01", "2024-02")
    paths = {
        month: (
            datasets / profile / month / "features.parquet",
            datasets / profile / month / "targets.parquet",
        )
        for month in months
    }
    if source == "path":
        path = paths["2024-01"][1].with_name("manifest.json")
        info = json.loads(path.read_bytes())
        info["source_versions"] = [{"path": "raw/123.img"}]
        path.write_text(json.dumps(info))
    elif source == "parquet":
        path = paths["2024-02"][1]
        table = pq.read_table(path).replace_schema_metadata({b"local_only": b"true"})
        pq.write_table(table, path)
    elif source == "validation_folder":
        dest = datasets / "dem" / "2024-02"
        dest.parent.mkdir()
        paths["2024-02"][0].parent.rename(dest)
        paths["2024-02"] = (dest / "features.parquet", dest / "targets.parquet")
    with prepare_model_c_data(
        datasets, profile, paths, ("2024-01",), ("2024-02",), threads=1
    ) as data:
        assert data.local_only == (source != "normal")


def test_private_study_and_refit_retain_restriction_after_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    path = datasets / "features-base" / "2024-02" / "manifest.json"
    original = path.read_bytes()
    path.write_text(json.dumps({**json.loads(original), "local_only": True}))
    drive = tmp_path / "drive"
    drive.mkdir()
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
    )
    options = {"storage_dir": tmp_path / "study", "study_name": "private"}
    study = tune_model_c(datasets, selection, space, n_trials=1, **options)
    assert study.user_attrs["local_only"]
    path.write_bytes(original)
    resumed = tune_model_c(
        datasets, selection, space, n_trials=2, resume=True, **options
    )
    report = study_summary(resumed)
    assert report["status"] == "COMPLETE" and report["local_only"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_study(drive, report)
    origin = trial_origin(report, report["ranking"][0]["trial"])
    saved = train_model_c(
        datasets,
        tmp_path / "models",
        selection,
        tracking_dir=tmp_path / "tracking",
        settings=origin["training_settings"],
        tuning_origin=origin,
        source_study=report,
        share_drive=drive,
        require_tracking=True,
    )
    assert read_model_run(saved, "local").manifest["local_only"]
    with pytest.raises(ValueError, match="로컬 전용"):
        publish_run(saved, drive)
    assert not list(drive.iterdir())
