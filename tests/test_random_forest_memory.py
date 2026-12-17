"""Exercise the disk-backed input and the isolated Random Forest measurement CLI."""

import errno
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_model_c_training import make_training_fixture

from ai_backend import scratch
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.training import target_data
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_preparation import prepare_model_c_data


def test_matrix_uses_only_observed_labels_and_checks_disk_space(tmp_path, monkeypatch):
    datasets, _ = make_training_fixture(tmp_path)
    folder = tmp_path / "임시"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(folder))
    monkeypatch.setattr(target_data, "BATCH_ROWS", 17)
    with prepare_model_c_data(
        datasets,
        "features-base",
        output_profiles(datasets)["features-base"],
        ("2024-01",),
        ("2024-02",),
        threads=1,
    ) as data:
        target = "rental_30_60"
        count = data.training_rows[target]
        required = count * (4 * len(data.columns) + 8)
        with monkeypatch.context() as patch:
            patch.setattr(
                scratch, "disk_usage", lambda _: SimpleNamespace(free=required - 1)
            )
            with (
                pytest.raises(OSError) as caught,
                data.training_matrix(target, label_dtype=np.float64),
            ):
                pytest.fail("디스크 여유가 부족하지만 학습을 시작했습니다.")
            assert caught.value.errno == errno.ENOSPC
        with data.training_matrix(target, label_dtype=np.float64) as (x, y):
            assert isinstance(x, np.memmap) and x.dtype == np.float32
            assert isinstance(y, np.memmap) and y.dtype == np.float64
            assert x.shape == (250, len(data.columns))
            assert x.nbytes + y.nbytes == required
            assert np.isfinite(y).all()
        del x, y
        for difference in (-1, 1):
            bad = replace(data, training_rows={target: count + difference})
            with (
                pytest.raises(ValueError, match="학습 행 수"),
                bad.training_matrix(target),
            ):
                pytest.fail("다른 행 수가 허용되었습니다.")
    assert not list(folder.iterdir())


def test_benchmark_round_trip_is_isolated(tmp_path, monkeypatch, capsys):
    datasets, _ = make_training_fixture(tmp_path)
    folder = tmp_path / "scratch"
    drive = tmp_path / "shared"
    drive.mkdir()
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(folder))
    monkeypatch.setenv("MODUTA_DRIVE_ROOT", str(drive))
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "user-mlflow"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--dataset-dir",
            str(datasets),
            "--profile",
            "features-base",
            "--train-months",
            "2024-01",
            "--validation-month",
            "2024-02",
            "--rounds",
            "2",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["settings"]["rounds"] == 2
    assert (
        report["training_rows"]
        == report["validation_rows"]
        == dict(zip(TARGETS, [301, 301, 250, 300], strict=True))
    )
    assert report["initial_rss_bytes"] > 0 and report["model_bytes"] > 0
    parent = report["sampled_peak_rss_bytes"]["fit"]
    worker = report["sampled_worker_peak_rss_bytes"]["fit"]
    combined = report["sampled_combined_peak_rss_bytes"]["fit"]
    assert parent > 0 and worker > 0
    assert max(parent, worker) <= combined <= parent + worker
    for stage, total in report["sampled_combined_peak_rss_bytes"].items():
        own = report["sampled_peak_rss_bytes"][stage]
        children = report["sampled_worker_peak_rss_bytes"].get(stage, 0)
        assert max(own, children) <= total <= own + children
    assert not list(folder.iterdir())
    assert not list(drive.iterdir())
    assert not (tmp_path / "user-mlflow").exists()


def test_benchmark_joins_sampler_after_training_failure(tmp_path, monkeypatch):
    from threading import Thread
    from unittest.mock import Mock

    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    )
    benchmark = runpy.run_path(str(script))["benchmark"].__wrapped__
    threads = []

    def sampler(**kwargs):
        thread = Thread(**kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setitem(benchmark.__globals__, "Thread", sampler)
    monkeypatch.setitem(benchmark.__globals__, "scratch_root", lambda: tmp_path)
    monkeypatch.setitem(
        benchmark.__globals__, "train_model_c", Mock(side_effect=RuntimeError("stop"))
    )
    with pytest.raises(RuntimeError, match="stop"):
        benchmark(tmp_path, None, {})
    assert len(threads) == 1 and not threads[0].is_alive()
