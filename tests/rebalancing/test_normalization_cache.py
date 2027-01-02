"""학습 전체 기간의 설정 대조와 공유 통계 오염 방지."""

import json
import os
import subprocess
from dataclasses import replace
from datetime import date

import pytest

from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
from ai_backend.rebalancing.normalization_cache import _digest
from ai_backend.ui.rl_runs import RunRequest


def request():
    return RunRequest("one", "E", date(2025, 1, 1), date(2025, 1, 3), 42, 100)


def test_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = request()
    cache = req.statistics_cache(tmp_path, None)
    for kwargs in (
        {"seed": 43},
        {"policy": "F"},
        {"region": "daejeon"},
        {"selected_days": (req.first, req.last)},
        {"dispatch": DispatchSettings("R01", "R3")},
        {"purpose": "main"},
        {"budget": 0},
    ):
        assert (
            replace(req, **kwargs).statistics_cache(tmp_path, None).selection
            != cache.selection
        )
    copy = replace(
        req,
        steps=999,
        run_id="two",
        device="cuda",
        precompute_only=True,
        share_statistics=True,
    )
    assert copy.statistics_cache(tmp_path, None).selection == cache.selection
    assert (
        replace(copy, model_id="model-" + "a" * 64)
        .statistics_cache(tmp_path, None)
        .drive
        is None
    )
    with pytest.raises(ValueError, match="체크포인트"):
        replace(copy, completed=1)


@pytest.fixture
def model():
    pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import MileageModel
    from ai_backend.rebalancing.observations import SlotLayout

    model = MileageModel(SlotLayout(("1",), ("c",)))
    model.valid_count.fill_(3)
    return model


def _link_directory(link, target):
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/j", str(link), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


def test_linked_drive_root_allows_cache_sharing(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    mount = tmp_path / "mount"
    _link_directory(mount, drive)
    cache = replace(request(), share_statistics=True).statistics_cache(mount, None)
    spec = {"torch": "2.16"}
    cache.prepare(model, spec, lambda: model.mean.fill_(2))
    assert len(list(drive.rglob("*.json"))) == 1

    model.mean.zero_()
    reader = replace(cache, local=tmp_path / "second", publish=False)
    assert "Drive" in reader.candidates()
    reader.prepare(model, spec, lambda: pytest.fail("공유 통계 재계산"))
    assert model.mean[0] == 2


def test_link_below_drive_root_still_blocks_sharing(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    drive, outside = tmp_path / "drive", tmp_path / "outside"
    drive.mkdir()
    outside.mkdir()
    _link_directory(drive / "experiments", outside)
    log = []
    cache = replace(request(), share_statistics=True).statistics_cache(
        drive, lambda **row: log.append(row["normalization"])
    )
    assert "경로 확인 필요" in cache.candidates()
    cache.prepare(model, {"torch": "2.16"}, lambda: None)
    assert "Drive 저장 실패" in log[-1]
    assert not list(outside.iterdir())


def test_cache_integrity_and_compatibility(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    req = request()
    log = []
    cache = req.statistics_cache(
        tmp_path, lambda **row: log.append(row["normalization"])
    )
    spec = {"torch": "2.16+cpu", "inputs": {"days": {"a": "sha"}}, "code_sha256": "v1"}
    hits = []

    def calculate():
        hits.append(True)
        model.mean.fill_(2)

    cache.prepare(model, spec, calculate)
    assert len(hits) == 1 and not cache.drive.exists()
    model.mean.zero_()
    cache.prepare(
        model, dict(spec, torch="2.16+cu130", run_id="x", ppo={"epochs": 1}), calculate
    )
    assert len(hits) == 1 and model.mean[0] == 2
    [path] = cache.local.rglob("*.json")
    for key, bad in (
        ("mean", []),
        ("scale", [0] * model.width),
        ("reward_scale", -1),
        ("valid_count", [0] * model.width),
    ):
        record = json.loads(path.read_bytes())
        record["stats"][key] = bad
        del record["sha256"]
        record["sha256"] = _digest(record)
        path.write_text(json.dumps(record))
        cache.prepare(model, spec, calculate)
    assert len(hits) == 5
    path.write_text("{")
    assert "없음" in cache.candidates()
    cache.prepare(model, spec, calculate)
    assert len(hits) == 6
    cache.prepare(model, dict(spec, inputs={"days": {"a": "other"}}), calculate)
    cache.prepare(model, dict(spec, code_sha256="v2"), calculate)
    assert len(hits) == 8
    assert "로컬" in cache.candidates()


def test_invalid_drive_does_not_overwrite_or_stop_training(
    tmp_path, monkeypatch, model
):
    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    messages = []
    cache = replace(request(), share_statistics=True).statistics_cache(
        drive, lambda **row: messages.append(row["normalization"])
    )
    spec = {"torch": "2.16"}
    cache.prepare(model, spec, lambda: None)
    [shared] = cache.drive.rglob("*.json")
    assert set(json.loads(shared.read_bytes())) == {
        "schema",
        "identity",
        "selection",
        "sha256",
        "stats",
    }
    shared.write_text("invalid")
    other = replace(cache, local=tmp_path / "second")
    calculated = []
    other.prepare(model, spec, lambda: calculated.append(True))
    assert calculated == [True]
    assert shared.read_text() == "invalid"
    assert "Drive 저장 실패" in messages[-1] and "로컬 저장" in messages[-1]


def test_aborted_calibration_saves_nothing(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    cache = replace(request(), share_statistics=True).statistics_cache(tmp_path, None)

    def stop():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        cache.prepare(model, {"torch": "2.16"}, stop)
    assert not cache.local.exists() and not cache.drive.exists()


@pytest.mark.parametrize("source", ["local", "drive"])
def test_stopped_precompute_preserves_cache_hit(tmp_path, monkeypatch, model, source):
    from ai_backend.rebalancing import normalization_cache
    from ai_backend.ui.rl_worker import TrainingPaused

    monkeypatch.chdir(tmp_path)
    cache = replace(request(), precompute_only=True).statistics_cache(tmp_path, None)
    spec = {"torch": "2.16"}
    root = getattr(cache, source)
    replace(cache, local=root, drive=None).prepare(model, spec, lambda: None)
    [existing] = root.rglob("*.json")
    original = existing.read_bytes()
    restored = False
    restore = normalization_cache._restore

    def on_restore(*args):
        nonlocal restored
        restore(*args)
        restored = True

    def check_stop():
        if restored:
            raise TrainingPaused

    monkeypatch.setattr(normalization_cache, "_restore", on_restore)
    with pytest.raises(TrainingPaused):
        replace(cache, publish=True, check_stop=check_stop).prepare(
            model, spec, lambda: pytest.fail("기존 통계 재계산")
        )
    assert list(tmp_path.rglob("*.json")) == [existing]
    assert existing.read_bytes() == original


def test_stop_after_local_save_skips_drive(tmp_path, monkeypatch, model):
    from ai_backend.ui.rl_worker import TrainingPaused

    monkeypatch.chdir(tmp_path)
    cache = replace(
        request(), precompute_only=True, share_statistics=True
    ).statistics_cache(tmp_path, None)

    def check_stop():
        if list(cache.local.rglob("*.json")):
            raise TrainingPaused

    with pytest.raises(TrainingPaused):
        replace(cache, check_stop=check_stop).prepare(
            model, {"torch": "2.16"}, lambda: None
        )
    assert "로컬" in cache.candidates()
    assert not cache.drive.exists()


@pytest.mark.parametrize(
    ("key", "bad"), [("valid_count", True), ("mean", False), ("scale", True)]
)
def test_mixed_boolean_stats_are_not_numbers(model, key, bad):
    from ai_backend.rebalancing.normalization_cache import _restore

    stats = {k: v.tolist() for k, v in model.normalization_buffers().items()}
    stats[key][0] = bad
    with pytest.raises(ValueError):
        _restore(model, stats)


def test_invalid_coverage_does_not_mutate_statistics():
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import MileageModel
    from ai_backend.rebalancing.normalization_cache import _restore
    from ai_backend.rebalancing.observations import SlotLayout

    model = MileageModel(SlotLayout(("1",), ("c",)), state_width=24)
    buffers = model.normalization_buffers()
    original = {k: v.clone() for k, v in buffers.items()}
    stats = {k: v.tolist() for k, v in buffers.items()}
    stats["valid_count"][0] = 3
    stats["reward_scale"] = 123.0
    with pytest.raises(ValueError, match="필수 통계"):
        _restore(model, stats, tashu=True)
    assert all(torch.equal(v, original[k]) for k, v in buffers.items())
