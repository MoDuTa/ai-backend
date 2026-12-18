"""타깃 저장 중단·손상 및 최종 실행 게시 경계를 검증한다."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from test_model_c_training import make_training_fixture

from ai_backend.training.model_artifacts import ModelArtifacts
from ai_backend.training.model_catalog import list_model_runs
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON
from ai_backend.training.train_model_c import Selection, train_model_c

RUN_ID = "run-20261217-112233-abcdef01"


def test_interrupted_run_remains_private_and_retry_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    models = tmp_path / "한글 모델"
    drive = tmp_path / "drive"
    drive.mkdir()
    args = (
        datasets,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
    )
    options = {"tracking_dir": tmp_path / "tracking", "run_id": RUN_ID, "rounds": 1}

    def interrupt(event):
        if event.stage == "fit" and event.fitted == 2:
            raise RuntimeError("두 모델 후 중단")

    with pytest.raises(RuntimeError, match="두 모델 후 중단"):
        train_model_c(*args, **options, share_drive=drive, progress=interrupt)

    assert list_model_runs(models, drive) == ([], 0)
    assert not list(drive.iterdir())
    (marker,) = (models / ".partial").glob("*/progress.json")
    before = marker.read_bytes()
    progress = json.loads(before)
    assert progress["manifest"]["run_id"] == RUN_ID
    assert tuple(progress["completed"]) == DEFAULT_HORIZON.targets[:2]
    for entry in progress["completed"].values():
        content = (marker.parent / "bundle" / entry["filename"]).read_bytes()
        assert len(content) == entry["size_bytes"] > 0
        assert sha256(content).hexdigest() == entry["sha256"]

    # 동일 ID 재시도에도 이전 파일을 덮어쓰거나 손상된 파일을 섞지 않는다.
    first = next((marker.parent / "bundle").glob("*.txt"))
    first.write_bytes(b"old")
    saved = train_model_c(*args, **options)
    assert first.read_bytes() == b"old"
    assert marker.read_bytes() == before
    assert list((models / ".partial").iterdir()) == [marker.parent]
    assert saved == models / RUN_ID
    assert not (saved / "progress.json").exists()
    manifest = json.loads((saved / "manifest.json").read_text(encoding="utf-8"))
    assert tuple(manifest["models"]) == DEFAULT_HORIZON.targets
    for target, filename in manifest["models"].items():
        assert (
            sha256((saved / filename).read_bytes()).hexdigest()
            == manifest["model_sha256"][target]
        )


def test_corruption_before_publication_blocks_sharing(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    models = tmp_path / "models"
    drive = tmp_path / "drive"
    drive.mkdir()

    def corrupt(event):
        if event.stage == "save":
            path = next((models / ".partial").glob("*/bundle/*.txt"))
            original = path.read_bytes()
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])

    with pytest.raises(ValueError, match="모델 파일이 변경"):
        train_model_c(
            datasets,
            models,
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            tracking_dir=tmp_path / "tracking",
            share_drive=drive,
            rounds=1,
            progress=corrupt,
        )
    assert list_model_runs(models, drive) == ([], 0)
    assert not list(drive.iterdir())


def test_failed_write_never_marks_target_complete(tmp_path, monkeypatch):
    artifacts = ModelArtifacts(
        tmp_path, {"run_id": RUN_ID, "algorithm": "lightgbm"}, DEFAULT_HORIZON
    )

    class Model:
        def model_to_string(self):
            return "test model"

    first, second = DEFAULT_HORIZON.targets[:2]
    artifacts.save(first, Model())
    marker = artifacts.folder / "progress.json"
    before = marker.read_bytes()
    replace = Path.replace

    def fail_marker(path, destination):
        if destination == marker:
            raise OSError("기록 실패")
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", fail_marker)
    with pytest.raises(OSError, match="기록 실패"):
        artifacts.save(second, Model())
    assert marker.read_bytes() == before
    assert tuple(artifacts.completed) == (first,)
    assert not (artifacts.folder / "progress.tmp").exists()
    with pytest.raises(ValueError, match="저장하지 않은"):
        artifacts.verified_manifest()


def test_resume_only_intact_matching_targets(tmp_path, monkeypatch):
    from ai_backend.training import model_artifacts as mod

    info = {
        "run_id": RUN_ID,
        "algorithm": "lightgbm",
        "datasets": [{"sha256": "abc"}],
        "local_only": True,
    }

    def attempt(**changes):
        return ModelArtifacts(tmp_path, {**info, **changes}, DEFAULT_HORIZON)

    old = attempt()
    first, second = old.targets[:2]
    for target in (first, second):
        with old.stage(target) as path:
            path.write_bytes(b"good")
    (old.bundle / f"{second}.txt").write_bytes(b"oops")

    class Model:
        def model_to_string(self):
            return "good"

    monkeypatch.setattr(mod, "read_model", lambda *args: Model())
    for changed in (
        {"local_only": False},
        {"datasets": []},
        {"training_settings": {"rounds": 1}},
        {"region": "daejeon"},
    ):
        new = attempt(**changed)
        new.resume(1)
        assert not new.completed
    retry = attempt(run_id="next")
    retry.resume(1)
    assert list(retry.completed) == [first]
    assert (retry.bundle / f"{first}.txt").read_bytes() == b"good"


def test_six_model_resume_skips_legacy_eight_target_marker(tmp_path, monkeypatch):
    from ai_backend.training import model_artifacts as mod
    from ai_backend.training.prediction_horizons import PredictionHorizon

    info = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    horizon = PredictionHorizon(120)
    old = ModelArtifacts(tmp_path, info, horizon)
    with old.stage("rental_0_30") as path:
        path.write_bytes(b"model")
    marker = old.folder / "progress.json"
    data = json.loads(marker.read_bytes())
    data["targets"] = [
        *horizon.targets[:4],
        "rental_60_90",
        "return_60_90",
        "rental_90_120",
        "return_90_120",
    ]
    marker.write_text(json.dumps(data), encoding="utf8")
    monkeypatch.setattr(
        mod, "read_model", lambda *a: pytest.fail("이전 구간 모델 복원")
    )
    new = ModelArtifacts(tmp_path, info, horizon)
    new.resume(1)
    assert not new.completed


def test_resume_continues_after_enumerated_marker_disappears(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    old = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    target = old.targets[0]
    with old.stage(target) as path:
        path.write_bytes(b"valid")
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    missing = old.folder.parent / "removed" / "progress.json"
    existing = old.folder / "progress.json"
    model = Mock()
    model.model_to_string.return_value = "valid"
    monkeypatch.setattr(mod, "read_model", lambda *args: model)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "glob", lambda *_: iter([missing, existing]))
        current.resume(1)
    assert list(current.completed) == [target]
    assert (current.bundle / f"{target}.txt").read_bytes() == b"valid"


def test_cleanup_requires_local_publish_and_matching_owner(
    tmp_path, monkeypatch, caplog
):
    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}

    def attempt(**values):
        obj = ModelArtifacts(tmp_path, {**spec, **values}, DEFAULT_HORIZON)
        for target in obj.targets:
            with obj.stage(target) as path:
                path.write_bytes(b"model")
        return obj

    foreign = attempt(run_id="other")
    changed = attempt(datasets=["different"])
    owned = attempt()
    blocked = attempt()
    linked = attempt()
    unknown = attempt()
    (unknown.folder / "keep").touch()
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    monkeypatch.setattr(mod, "read_model", lambda *args: object())
    current.resume(1, boundary=lambda: None)
    final = tmp_path / RUN_ID
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("publish failed")

        patch.setattr(Path, "rename", fail)
        with pytest.raises(OSError):
            current.publish(final)
    current.cleanup_previous()
    assert owned.folder.exists()
    current.publish(final)
    unlink = Path.unlink
    junction = Path.is_junction

    def guarded(path, *args, **kwargs):
        if blocked.folder in path.parents:
            raise PermissionError("busy")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", guarded)
    monkeypatch.setattr(
        Path, "is_junction", lambda path: path == linked.bundle or junction(path)
    )
    current.cleanup_previous()
    assert "정리 실패" in caplog.text
    assert final.is_dir() and not owned.folder.exists()
    assert all(
        obj.folder.exists() for obj in (foreign, changed, blocked, linked, unknown)
    )
