"""A08/14 · 실행 계측은 지역별 로컬에만 저장하며 재개 판본을 변경하지 않는다."""

import json
from dataclasses import replace
from datetime import date
from threading import Event
from time import perf_counter, sleep

import pytest
from test_independent_training import fixture_inputs

from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.regions import get_region
from ai_backend.rebalancing.training_diagnostics import TrainingDiagnostics
from ai_backend.ui import rl_training
from ai_backend.ui.rl_runs import RunRequest, read_latest


def reports(region):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in get_region(region).directory("preflight").glob("*.timings.json")
    ]


@pytest.mark.parametrize("policy", ["E", "F", "E0-A"])
def test_capture_failure_only_when_independent(monkeypatch, tmp_path, policy):
    monkeypatch.chdir(tmp_path)

    def fail(*args, capacities, roster, conflict):
        assert (capacities, roster, conflict) == (None, None, "I00")
        raise ValueError("민감한 경로·원자료 예외")

    monkeypatch.setattr(rl_training, "_train", fail)
    day = date(2025, 1, 1)
    request = RunRequest(
        "trial", policy, day, day, 0, 144, experiment=Experiment(lead_minutes=2)
    )
    with pytest.raises(ValueError, match="민감한"):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())
    data = reports("seoul")
    if policy != "E0-A":
        assert not data
    else:
        [record] = data
        assert record["status"] == "failed" and record["error_type"] == "ValueError"
        assert "민감한" not in str(record)


def test_truck_timing_does_not_estimate_mileage_comparison(tmp_path, monkeypatch):
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

    monkeypatch.chdir(tmp_path)
    day = date(2025, 1, 1)
    req = RunRequest("truck", "T", day, day, 1, 144, experiment=TRUCK_EXPERIMENT)
    with TrainingDiagnostics(req) as clock:
        clock.baseline_day(1, 1.0)
        clock.baseline_day(2, 2.0)
        for _ in range(144):
            with clock.measure("collect"):
                pass
    [record] = reports("seoul")
    assert record["version"] == "truck-timings-v1"
    assert record["evaluation_estimate"] is None


@pytest.mark.parametrize("region,extra", [("seoul", 84), ("daejeon", 56)])
def test_partial_day_not_counted_as_full_estimate(tmp_path, monkeypatch, region, extra):
    monkeypatch.chdir(tmp_path)
    day = date(2025, 1, 1)
    req = RunRequest(
        "trial",
        "E0-A",
        day,
        day,
        0,
        288,
        region=region,
        experiment=Experiment(lead_minutes=2),
    )
    with TrainingDiagnostics(replace(req, completed=1)) as clock:
        clock.baseline_day(1, 1.0)
        clock.baseline_day(2, 2.0)
        for _ in range(143):
            with clock.measure("collect"):
                pass
        clock.publish()
        assert reports(region)[0]["evaluation_estimate"] is None
        for _ in range(144):
            with clock.measure("collect"), clock.measure("observation"):
                pass
    [row] = reports(region)
    assert row["collected_step"] == 288
    assert row["evaluation_estimate"]["baseline_policy_days"] == 42
    assert row["evaluation_estimate"]["extra_policy_days"] == extra
    assert row["day_seconds"]["collection_day"]["repeated"] is None
    assert row["parallel_rollout_steps_per_second"] is None
    assert (
        row["phases"]["collect"]["exclusive_seconds"]
        < row["phases"]["collect"]["wall_seconds"]
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_parallel_rollout_is_not_a_single_day_estimate(tmp_path, monkeypatch, region):
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from ai_backend.rebalancing import mileage_training

    class Environment:
        episode_steps = 144
        day = 0
        step = 0
        current = None

        def reset(self):
            self.day += 1
            self.step = 0

        def simulate_step(self, action, *, training):
            if self.day == 1 and self.step == 0:
                sleep(0.005)
            self.step += 1
            return self.day, self.step

        def after_step(self, city, result):
            pass

        def close(self):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mileage_training, "_sample", lambda *args: (0,))
    monkeypatch.setattr(
        mileage_training,
        "_finish_step",
        lambda env, model, city, sample, result: result,
    )
    request = RunRequest(
        "parallel",
        "E0-A",
        date(2025, 1, 2),
        date(2025, 1, 3),
        0,
        288,
        region=region,
        experiment=Experiment(lead_minutes=2),
        parallel_envs=2,
    )
    with TrainingDiagnostics(request) as clock, ThreadPoolExecutor(2) as executor:
        clock.baseline_day(1, 1.0)
        clock.baseline_day(2, 2.0)
        with clock.measure("parallel_rollout"):
            samples = mileage_training._parallel_rollout(
                Environment(), None, None, 288, executor, clock.measure
            )
        assert samples == [(day, step) for day in range(2) for step in range(1, 145)]
    [row] = reports(region)
    assert row["collected_step"] == 288
    assert row["phases"]["parallel_collect"]["calls"] == 288
    elapsed = row["phases"]["parallel_rollout"]["wall_seconds"]
    assert row["parallel_rollout_steps_per_second"] == pytest.approx(288 / elapsed)
    assert "collection_day" not in row["day_seconds"]
    assert row["evaluation_estimate"] is None


@pytest.mark.parametrize("completed", [0, 144])
def test_optional_sampler_failure_keeps_training(tmp_path, monkeypatch, completed):
    from ai_backend.rebalancing import training_diagnostics as diagnostics

    monkeypatch.chdir(tmp_path)
    day = date(2025, 1, 1)
    request = RunRequest(
        "trial", "E0-A", day, day, 0, 288, experiment=Experiment(lead_minutes=2)
    )

    def no_disk(path):
        raise OSError("disk unavailable")

    def no_thread(self):
        raise RuntimeError("thread unavailable")

    def train(
        drive,
        req,
        report,
        stop,
        store,
        timing,
        check_precompute=None,
        *,
        capacities,
        roster,
        conflict,
    ):
        assert (capacities, roster, conflict) == (None, None, "I00")
        assert check_precompute is None
        with timing.measure("collect"):
            pass

    monkeypatch.setattr(diagnostics, "disk_usage", no_disk)
    monkeypatch.setattr(diagnostics.Thread, "start", no_thread)
    monkeypatch.setattr(rl_training, "_train", train)
    rl_training.train_region(
        tmp_path, replace(request, completed=completed), lambda **kw: None, Event()
    )
    [row] = reports("seoul")
    assert row["status"] == "completed" and row["sampling_incomplete"]
    assert row["collected_step"] == completed + 1
    assert row["sample_interval_seconds"] is None
    assert row["temp_free_start_bytes"] is None and row["temp_free_min_bytes"] is None
    assert row["peak_sampled_process_rss_bytes"] > 0


def test_missing_cuda_counter_preserves_other_diagnostics(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    day = date(2025, 1, 1)
    request = RunRequest(
        "trial", "E0-A", day, day, 0, 144, experiment=Experiment(lead_minutes=2)
    )

    def unavailable(device):
        raise RuntimeError("counter unavailable")

    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda d: None, max_memory_allocated=unavailable
    )
    torch = SimpleNamespace(cuda=cuda, get_num_threads=lambda: 2, __version__="mock")
    with TrainingDiagnostics(request) as clock:
        clock.hardware(torch, "cuda", "mock")
    [row] = reports("seoul")
    assert row["vram_unavailable"] and row["status"] == "completed"
    assert row["peak_torch_allocated_bytes"] is None


def test_cpu_train_resume_records_distinct_attempts(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "daejeon")
    stop = Event()
    rl_training.train_region(
        tmp_path, req, lambda **kw: None, stop, queued_at=perf_counter() - 1
    )
    [row] = reports(req.region)
    assert not reports("seoul")
    assert row["status"] == "completed" and row["local_only"]
    assert row["queue_wait_seconds"] >= 1
    assert row["device"] == "cpu" and row["torch_threads"] == 2
    assert row["peak_sampled_process_rss_bytes"] > 0
    assert row["peak_torch_allocated_bytes"] is None
    assert row["temp_free_start_bytes"] >= row["temp_free_min_bytes"]
    assert row["day_cache_bytes"] == 0
    assert row["target_step"] == row["saved_step"] == row["collected_step"] == 8
    for stage in (
        "read_files",
        "prepare_day",
        "observation",
        "dispatch",
        "citizen_and_vehicle_events",
        "ppo_update",
        "checkpoint_save",
        "calibrate",
        "baseline_registration",
    ):
        assert row["phases"][stage]["wall_seconds"] > 0
    assert row["phases"]["collect"]["calls"] == 8
    saved = read_latest(get_region(req.region).run_path(req.run_id), region=req.region)
    assert row["code_sha256"] == saved.spec["code_sha256"]
    rl_training.train_region(
        tmp_path, saved.request(12, device="cpu"), lambda **kw: None, stop
    )
    original, resumed = sorted(reports(req.region), key=lambda r: r["from_step"])
    assert original == row
    assert resumed["phases"]["checkpoint_restore"]["calls"] == 1
    assert resumed["phases"]["collect"]["calls"] == 4
    assert resumed["saved_step"] == 12 and resumed["from_step"] == 8
