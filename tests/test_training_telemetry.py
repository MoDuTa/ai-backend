from types import SimpleNamespace

import psutil
import pytest

from ai_backend.training import training_telemetry as telemetry
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.ui.model_diagnostics import telemetry_rows


def test_stage_peaks_and_restoration(tmp_path, monkeypatch):
    horizon = PredictionHorizon(120)
    count = iter(range(1000))
    monkeypatch.setattr(telemetry, "monotonic", lambda: next(count))
    values = iter([(10, 120), (40, 80)])
    monkeypatch.setattr(telemetry, "_sample", lambda folder: next(values, (None, None)))
    monkeypatch.setattr(telemetry.TrainingTelemetry, "_watch", lambda self: None)
    with telemetry.TrainingTelemetry(tmp_path) as recorder:
        for name in (*horizon.targets, "score", "verify"):
            recorder.stage(name)
        record = recorder.finish()
    assert not recorder.thread.is_alive()
    assert record["stages"][0] == {
        "stage": "prepare",
        "seconds": 1,
        "peak_rss_bytes": 40,
        "min_free_bytes": 80,
        "samples": 2,
    }
    item = SimpleNamespace(horizon=horizon, manifest={})
    assert telemetry_rows(item) == []
    item.manifest.update(training_telemetry=record, resumed_targets=["rental_0_30"])
    rows = telemetry_rows(item)
    assert len(rows) == 9 and rows[1]["단계"] == "0~30분 대여 (복원)"
    assert rows[1]["관측 최대 RSS"] == "미측정"
    record["stages"][-1]["seconds"] = float("nan")
    assert telemetry_rows(item) == []


def test_resume_measures_actual_target_reads_instead_of_skip(tmp_path, monkeypatch):
    from ai_backend.training import model_artifacts
    from ai_backend.training.train_model_c import _fit_targets

    horizon = PredictionHorizon(30)
    info = {"algorithm": "lightgbm", "run_id": "retry"}
    clock = 0
    for key in horizon.targets:
        old = model_artifacts.ModelArtifacts(tmp_path, info, horizon)
        with old.stage(key) as path:
            path.write_bytes(b"model")
    retry = model_artifacts.ModelArtifacts(tmp_path, info, horizon)
    times = dict(zip(horizon.targets, (4, 7), strict=True))

    def read_model(path, target, manifest, threads):
        nonlocal clock
        clock += times[target]
        return object()

    monkeypatch.setattr(model_artifacts, "read_model", read_model)
    monkeypatch.setattr(telemetry, "monotonic", lambda: clock)
    monkeypatch.setattr(telemetry, "_sample", lambda _: (clock, 200 - clock))
    monkeypatch.setattr(telemetry.TrainingTelemetry, "_watch", lambda self: None)
    with telemetry.TrainingTelemetry(tmp_path) as recorder:
        clock += 2
        retry.resume(1, telemetry=recorder)
        restored = _fit_targets(
            SimpleNamespace(horizon=horizon, check_stop=None), algorithm="lightgbm", settings=None,
            report=lambda _: None, sink=retry, telemetry=recorder,
        )
        recorder.stage("score")
        recorder.stage("verify")
        stages = recorder.finish(horizon.targets)["stages"]
    assert restored == list(horizon.targets)
    assert [row["stage"] for row in stages] == ["prepare", *horizon.targets, "score", "verify"]
    assert [row["seconds"] for row in stages] == [2, 4, 7, 0, 0]
    assert max(row["peak_rss_bytes"] for row in stages[1:3]) == 13
    assert min(row["min_free_bytes"] for row in stages[1:3]) == 187


def test_inaccessible_resources_do_not_mask_training_error(tmp_path, monkeypatch):
    def denied():
        raise psutil.AccessDenied()

    monkeypatch.setattr(telemetry.psutil, "Process", denied)
    with (
        pytest.raises(RuntimeError, match="학습 중단"),
        telemetry.TrainingTelemetry(tmp_path / "missing") as recorder,
    ):
        assert recorder.rows[0]["peak_rss_bytes"] is None
        assert recorder.rows[0]["min_free_bytes"] is None
        raise RuntimeError("학습 중단")
    assert not recorder.thread.is_alive()


def test_sample_includes_workers(tmp_path, monkeypatch):
    class Worker:
        def __init__(self, value):
            self.value = value

        def memory_info(self):
            return SimpleNamespace(rss=self.value)

        def children(self, *, recursive):
            assert recursive
            return [Worker(20), Worker(30)]

    monkeypatch.setattr(telemetry.psutil, "Process", lambda: Worker(10))
    assert telemetry._sample(tmp_path)[0] == 60
