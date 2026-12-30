"""타깃 저장 중단·손상 및 최종 실행 게시 경계를 검증한다."""

import json
import os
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
    assert progress["manifest"]["training_order_version"] == "month-station-time-v1"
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


def test_verify_metrics_before_tracking_upload(tmp_path, monkeypatch):
    from ai_backend.training.run_history import TrackedRun

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    write = Path.write_text

    def corrupt(path, content, *args, **kwargs):
        if path.name == "metrics.json" and path.parent.name == "bundle":
            content = "{}"
        return write(path, content, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", corrupt)
    monkeypatch.setattr(
        TrackedRun, "finish", lambda *args: pytest.fail("uploaded invalid metrics")
    )
    with pytest.raises(ValueError, match="모델 저장 결과가 다릅니다"):
        train_model_c(
            datasets,
            tmp_path / "models",
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            tracking_dir=tmp_path / "tracking",
            run_id=RUN_ID,
            rounds=1,
            require_tracking=True,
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
        {"training_features": []},
        {"training_features": ["month"]},
        {"feature_columns": ["station_no", "season"]},
        {"region": "daejeon"},
    ):
        new = attempt(**changed)
        new.resume(1)
        assert not new.completed
    retry = attempt(run_id="next")
    retry.resume(1)
    assert list(retry.completed) == [first]
    assert (retry.bundle / f"{first}.txt").read_bytes() == b"good"


def test_lightgbm_resume_only_combines_targets_with_matching_order(tmp_path, monkeypatch):
    from ai_backend.training import model_artifacts as mod

    base = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    current = {**base, "training_order_version": "month-station-time-v1"}
    other = {**base, "training_order_version": "different-order"}
    # 각각 유효한 체크섬과 학습 식별자를 가진 세 시도에서 서로 다른 타깃을 저장한다.
    targets = DEFAULT_HORIZON.targets[:3]
    for manifest, target in zip((base, other, current), targets, strict=True):
        previous = ModelArtifacts(tmp_path, manifest, DEFAULT_HORIZON)
        with previous.stage(target) as path:
            path.write_bytes(b"model")

    def read_matching_model(path, target, manifest, threads):
        assert target == targets[2]
        return object()

    monkeypatch.setattr(mod, "read_model", read_matching_model)
    retry = ModelArtifacts(tmp_path, current, DEFAULT_HORIZON)
    retry.resume(threads=1)
    assert list(retry.completed) == [targets[2]]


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


def test_resume_continues_after_enumerated_marker_disappears(
    tmp_path, monkeypatch, caplog
):
    from unittest.mock import Mock

    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    old = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    target = old.targets[0]
    with old.stage(target) as path:
        path.write_bytes(b"valid")
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    root = old.folder.parent
    removed_dir = root / "removed"
    removed_dir.mkdir()
    missing = removed_dir / "progress.json"
    missing.write_text("{}", encoding="utf-8")
    model = Mock()
    model.model_to_string.return_value = "valid"
    monkeypatch.setattr(mod, "read_model", lambda *args: model)
    iterdir = Path.iterdir
    is_file = Path.is_file
    disappeared = False

    def enumerated(path):
        if path == root:
            return iter([removed_dir, old.folder, current.folder])
        return iterdir(path)

    def vanish_after_is_file(path):
        nonlocal disappeared
        result = is_file(path)
        if path == missing and result and not disappeared:
            disappeared = True
            missing.unlink()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", enumerated)
        patch.setattr(Path, "is_file", vanish_after_is_file)
        current.resume(1)
    assert disappeared
    assert "복구 후보 접근 실패" in caplog.text
    assert list(current.completed) == [target]
    assert (current.bundle / f"{target}.txt").read_bytes() == b"valid"


@pytest.mark.parametrize("stage", ["direct_path", "is_file", "stat", "resolve"])
def test_resume_skips_inaccessible_candidate_and_preserves_others(
    tmp_path, monkeypatch, caplog, stage
):
    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    valid = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    blocked = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    foreign = ModelArtifacts(tmp_path, {**spec, "run_id": "other-run"}, DEFAULT_HORIZON)
    target = valid.targets[0]
    for obj, payload in ((valid, b"valid"), (blocked, b"blocked"), (foreign, b"other")):
        with obj.stage(target) as path:
            path.write_bytes(payload)
    os.utime(valid.folder / "progress.json", (1_700_000_000, 1_700_000_000))
    os.utime(blocked.folder / "progress.json", (1_700_000_100, 1_700_000_100))
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    root = valid.folder.parent
    blocked_marker = blocked.folder / "progress.json"
    monkeypatch.setattr(mod, "read_model", lambda *args: object())
    iterdir = Path.iterdir

    enumerated = False

    def ordered(path):
        nonlocal enumerated
        if path == root:
            yield from (blocked.folder, foreign.folder, valid.folder, current.folder)
            enumerated = True
        else:
            yield from iterdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", ordered)
        if stage == "direct_path":
            original = mod.direct_path

            def deny(base, path):
                if path == blocked_marker:
                    raise PermissionError("blocked direct_path")
                return original(base, path)

            patch.setattr(mod, "direct_path", deny)
        else:
            original = getattr(Path, stage)

            def deny_path(path, *args, **kwargs):
                if path == blocked_marker and (stage != "resolve" or enumerated):
                    raise PermissionError(f"blocked {stage}")
                return original(path, *args, **kwargs)

            patch.setattr(Path, stage, deny_path)
        current.resume(1, boundary=lambda: None)

    assert "복구 후보 접근 실패" in caplog.text
    if stage == "resolve":
        assert enumerated and "blocked resolve" in caplog.text
    assert list(current.completed) == [target]
    assert (current.bundle / f"{target}.txt").read_bytes() == b"valid"
    assert blocked.folder.exists() and blocked_marker.is_file()
    assert foreign.folder.exists()

    for remaining in current.targets[1:]:
        with current.stage(remaining) as path:
            path.write_bytes(b"new")
    current.publish(tmp_path / RUN_ID)
    current.cleanup_previous()
    assert blocked.folder.exists() and blocked_marker.is_file()
    assert foreign.folder.exists()
    assert not valid.folder.exists()


def test_resume_propagates_root_and_current_stage_errors(tmp_path, monkeypatch):
    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    old = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    target = old.targets[0]
    with old.stage(target) as path:
        path.write_bytes(b"valid")
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    root = old.folder.parent
    iterdir = Path.iterdir

    def deny_root(path):
        if path == root:
            raise PermissionError("root inaccessible")
        return iterdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", deny_root)
        with pytest.raises(PermissionError, match="root inaccessible"):
            current.resume(1)

    monkeypatch.setattr(mod, "read_model", lambda *args: object())
    replace = Path.replace
    current_marker = current.folder / "progress.json"

    def fail_stage(path, destination):
        if destination == current_marker:
            raise PermissionError("current checkpoint write failed")
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_stage)
        with pytest.raises(PermissionError, match="current checkpoint write failed"):
            current.resume(1)


@pytest.mark.parametrize("failure_mode", ["open", "read", "checksum"])
def test_resume_isolates_source_copy_oserror_and_propagates_dest_error(
    tmp_path, monkeypatch, caplog, failure_mode
):
    from ai_backend.training import model_artifacts as mod

    spec = {"run_id": RUN_ID, "algorithm": "lightgbm"}
    valid = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    blocked = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    target = valid.targets[0]
    for obj, payload in ((valid, b"valid"), (blocked, b"blocked")):
        with obj.stage(target) as path:
            path.write_bytes(payload)
    # resume()은 st_mtime_ns 내림차순으로 후보를 선택하므로 blocked가 항상 먼저 선택되게 고정한다.
    os.utime(valid.folder / "progress.json", (1_700_000_000, 1_700_000_000))
    os.utime(blocked.folder / "progress.json", (1_700_000_100, 1_700_000_100))
    current = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    blocked_file = blocked.bundle / f"{target}.txt"
    original_open = Path.open
    read_model_called = False

    def fake_read_model(path, *args):
        nonlocal read_model_called
        if path == blocked_file:
            read_model_called = True
            if failure_mode == "checksum":
                blocked_file.write_bytes(b"mutated")
        return object()

    class FailingReader:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *_args):
            raise OSError("source read failed")

    def failing_source_open(path, mode="r", *args, **kwargs):
        if path == blocked_file and mode == "rb" and read_model_called:
            if failure_mode == "open":
                raise PermissionError("source open blocked")
            if failure_mode == "read":
                return FailingReader()
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(mod, "read_model", fake_read_model)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", failing_source_open)
        current.resume(1, boundary=lambda: None)

    assert read_model_called
    assert "복구 파일 접근 실패" in caplog.text
    assert list(current.completed) == [target]
    assert (current.bundle / f"{target}.txt").read_bytes() == b"valid"
    assert {item.name for item in current.folder.iterdir()} == {
        "bundle",
        "progress.json",
    }

    for remaining in current.targets[1:]:
        with current.stage(remaining) as path:
            path.write_bytes(b"new")
    current.publish(tmp_path / RUN_ID)
    current.cleanup_previous()
    assert blocked.folder.exists()
    assert not valid.folder.exists()

    # 현재 실행의 임시 출력 파일 쓰기 오류는 무시하지 않고 전파한다.
    next_run = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)
    with next_run.stage(target) as path:
        path.write_bytes(b"good")
    failing_dest = ModelArtifacts(tmp_path, spec, DEFAULT_HORIZON)

    def fail_dest_open(path, mode="r", *args, **kwargs):
        if mode == "wb" and failing_dest.folder in path.parents:
            raise PermissionError("dest write failed")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_dest_open)
        with pytest.raises(PermissionError, match="dest write failed"):
            failing_dest.resume(1, boundary=lambda: None)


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

    def unknown_files():
        return {p: p.read_bytes() for p in unknown.folder.rglob("*") if p.is_file()}

    before = unknown_files()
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
    assert unknown_files() == before
    assert final.is_dir() and not owned.folder.exists()
    assert all(
        obj.folder.exists() for obj in (foreign, changed, blocked, linked, unknown)
    )
