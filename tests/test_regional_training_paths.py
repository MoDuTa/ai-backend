"""같은 이름으로 서울·대전 작업을 실행해도 지역별 저장과 조회가 분리된다."""

import json
import shutil
from pathlib import Path

import pytest

from ai_backend.features.dataset_catalog import output_profiles, shared_training_dir
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    evaluation_dir,
    is_regional_source,
    regional_output,
    shared_artifact_dir,
)
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_catalog import evaluation_reports, list_model_runs
from ai_backend.training.run_history import MODEL_IDENTITY_TAG, RUN_TAG, publish_run
from ai_backend.training.tuning_storage import load_local_study, open_tuning_study
from ai_backend.ui.model_validation import scan_validation_sources
from ai_backend.ui.tuning_studies import list_local_studies


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_months_use_only_matching_regions(tmp_path):
    drive = tmp_path / "drive"
    assert shared_training_dir(drive) == drive / "training_sets"
    root = shared_training_dir(drive, DAEJEON)
    assert root == drive / "regions/daejeon/training_sets"
    for month, fields in (
        ("2025-01", {}),
        ("2025-02", {"region": SEOUL}),
        ("2025-03", {"region": DAEJEON}),
        ("2025-04", {"region": "unknown"}),
    ):
        folder = root / "features-base" / month
        folder.mkdir(parents=True)
        write(folder / "manifest.json", {"month": month, **fields})
        for file in ("features.parquet", "targets.parquet"):
            (folder / file).touch()
    assert set(output_profiles(root, region=DAEJEON, shared=True)["features-base"]) == {
        "2025-03"
    }
    seoul = shared_training_dir(drive)
    shutil.copytree(root, seoul)
    assert set(output_profiles(seoul)["features-base"]) == {"2025-01", "2025-02"}
    _, _, roots, _ = scan_validation_sources(
        tmp_path / "models", tmp_path / "data", drive, region=DAEJEON
    )
    assert set(roots) == {str(tmp_path / "data/regions/daejeon"), str(root)}
    assert set(roots[str(root)][1]["features-base"]) == {"2025-03"}
    with pytest.raises(ValueError, match="지역"):
        regional_output(tmp_path, "unknown")
    with pytest.raises(ValueError, match="지역"):
        shared_artifact_dir(drive, "models", "../seoul")
    for name in ("training_sets", "models", "tuning_studies"):
        path = shared_artifact_dir(drive, name, DAEJEON) / "job/result.json"
        assert not is_regional_source(path.relative_to(drive), DAEJEON)


def bundle(folder: Path, region: str, *, identity=None, mae=1):
    folder.mkdir(parents=True)
    tags = {RUN_TAG: folder.name}
    manifest = {
        "run_id": folder.name,
        "algorithm": "lightgbm",
        "profile": "features-base",
        "feature_columns": ["station_no"],
        "validation_months": ["2025-07"],
    }
    if region != SEOUL:
        manifest["region"] = region
    if identity:
        tags.update(
            {
                "moduta.run_kind": "evaluation",
                "moduta.model_run_id": "run-same",
                MODEL_IDENTITY_TAG: identity,
            }
        )
        manifest["model_identity"] = identity
        manifest["evaluation_months"] = ["2026-01"]
        if region == SEOUL:
            manifest["region"] = None  # 과거 서울 재검증 형식
    else:
        manifest["models"] = {key: key + ".txt" for key in TARGETS}
        for name in manifest["models"].values():
            (folder / name).write_text("same model", encoding="utf-8")
    write(folder / "manifest.json", manifest)
    write(
        folder / "metrics.json",
        {"overall": {"rental_0_30": {"mae": mae, "samples": 10}}, "monthly": {}},
    )
    write(
        folder / "run.json",
        {
            "mlflow": {
                "params": {"algorithm": "lightgbm"},
                "tags": tags,
                "info": {"status": "FINISHED"},
            }
        },
    )


def test_same_run_and_evaluation_names_are_independent(tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    drive.mkdir()
    runs = {}
    for region, mae in ((SEOUL, 1), (DAEJEON, 3)):
        models = regional_output(local, region)
        folder = models / "run-same"
        bundle(folder, region)
        remote = shared_artifact_dir(drive, "models", region)
        assert publish_run(folder, drive) == remote / "lightgbm/run-same"
        [run], skipped = list_model_runs(local, drive, region=region)
        assert skipped == 0 and run.region == region and run.source == "공유 Drive"
        runs[region] = run
        evaluation = evaluation_dir(models, run.identity) / "eval-same"
        bundle(evaluation, region, identity=run.identity, mae=mae)
        assert (
            publish_run(evaluation, drive)
            == remote / "evaluations" / run.identity / "eval-same"
        )
    assert runs[SEOUL].identity != runs[DAEJEON].identity
    for region, mae in ((SEOUL, 1), (DAEJEON, 3)):
        run = runs[region]
        for root, shared in ((local, None), (tmp_path / "empty", drive)):
            [(_, report)] = evaluation_reports(run, root, shared).values()
            assert report["overall"]["rental_0_30"]["mae"] == mae

    # 다른 지역으로 파일을 수동 복사해도 목록과 검증 보고서에 섞이지 않는다.
    wrong = local / "run-wrong"
    shutil.copytree(regional_output(local, DAEJEON) / "run-same", wrong)
    [only], skipped = list_model_runs(local, None)
    assert only.region == SEOUL and skipped == 1
    foreign = evaluation_dir(local, only.identity) / "eval-same" / "manifest.json"
    write(foreign, {**json.loads(foreign.read_bytes()), "region": DAEJEON})
    assert not evaluation_reports(only, local, None)
    # 폴더와 manifest가 일치해도 다른 지역에서 복사해 온 지표는 사용하지 않는다.
    foreign_metrics = evaluation_dir(
        regional_output(local, DAEJEON), runs[DAEJEON].identity
    ) / "eval-same" / "metrics.json"
    write(foreign_metrics, {**json.loads(foreign_metrics.read_bytes()), "region": SEOUL})
    assert not evaluation_reports(runs[DAEJEON], local, None)


def test_model_rejects_inconsistent_region_metadata(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    folder = tmp_path / "run-same"
    bundle(folder, DAEJEON)
    record = json.loads((folder / "run.json").read_bytes())
    record["mlflow"]["params"]["region"] = SEOUL
    write(folder / "run.json", record)
    with pytest.raises(ValueError, match="지역"):
        publish_run(folder, drive)
    assert not list(drive.iterdir())
    record["mlflow"]["params"]["region"] = DAEJEON
    write(folder / "run.json", record)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    write(folder / "manifest.json", {**manifest, "tuning_origin": {"region": SEOUL}})
    with pytest.raises(ValueError, match="지역"):
        publish_run(folder, drive)
    assert not list(drive.rglob("run-same"))


def test_region_directory_cannot_redirect_to_seoul(tmp_path):
    import os
    import subprocess

    drive = tmp_path / "drive"
    other = tmp_path / "other"
    other.mkdir()
    link = drive / "regions/daejeon"
    link.parent.mkdir(parents=True)
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/j", str(link), str(other)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(other, target_is_directory=True)
    for kind in ("models", "tuning_studies", "training_sets"):
        with pytest.raises(ValueError, match="다른 위치"):
            shared_artifact_dir(drive, kind, DAEJEON)
    assert not list(other.iterdir())


def test_same_study_name_is_separate_on_disk(tmp_path):
    base = {"sampler": "random", "seed": 123, "n_trials": 1}
    for region in (SEOUL, DAEJEON):
        with open_tuning_study(tmp_path, "demo", False, dict(base, region=region)):
            pass
    for region in (SEOUL, DAEJEON):
        assert list_local_studies(tmp_path, region=region) == ["demo"]
        loaded = load_local_study(tmp_path, "demo", region=region)
        assert loaded.user_attrs["region"] == region
    with open_tuning_study(tmp_path, "demo", True, dict(base, region=DAEJEON)) as study:
        assert study.user_attrs["region"] == DAEJEON
    other = tmp_path / "other"
    shutil.copytree(tmp_path / "demo", regional_output(other, DAEJEON) / "demo")
    with pytest.raises(ValueError, match="지역"):
        load_local_study(other, "demo", region=DAEJEON)
    with (
        pytest.raises(ValueError, match="지역"),
        open_tuning_study(other, "demo", True, dict(base, region=DAEJEON)),
    ):
        pytest.fail("다른 지역의 Study가 재개됐습니다.")
