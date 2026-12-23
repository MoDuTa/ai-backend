"""Exercise the disk-backed input and the isolated Random Forest measurement CLI."""

import errno
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_model_c_training import make_training_fixture

from ai_backend import scratch
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.training import evaluate_model_c, target_data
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


@pytest.mark.parametrize(
    ("observed", "undefined"),
    [([1], {"r2"}), ([2, 2], {"r2"}), ([0, 0], {"r2", "wape"}), ([0, 2], set())],
)
def test_benchmark_handles_undefined_flow_scores(observed, undefined):
    from ai_backend.training.flow_errors import FlowErrors

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    verify = runpy.run_path(str(script))["_verify_scores"]
    errors = FlowErrors()
    errors.add_pairs(np.array(observed), np.zeros(len(observed)), len(observed))
    row = errors.report()
    assert {key for key, value in row.items() if value is None} == undefined
    saved = {"target": row}
    verify(saved, saved, ("target",))
    for key in ("r2", "wape", "bias", "mae", "mse", "rmse", "candidate_samples"):
        changed = {**row, key: 0.0 if row[key] is None else None}
        with pytest.raises(ValueError, match="검증"):
            verify(saved, {"target": changed}, ("target",))
    missing_mae = {"target": {**row, "mae": None}}
    with pytest.raises(ValueError, match="mae"):
        verify(missing_mae, missing_mae, ("target",))


@pytest.fixture
def benchmark_report():
    from copy import deepcopy

    report = {
        "comparison_context": {
            "region": "seoul",
            "profile": "base",
            "target_basis": "recorded",
            "datasets": {"2024-02": "version"},
            "scoring_version": "v2",
        },
        "overall": {
            "rental_0_30": {"samples": 2, "mae": 1.0},
            "rental_0_60": {"samples": 0, "mae": None},
            "inventory_60": {"samples": 1, "mae": 1.0},
        },
        "inventory_comparison": {"overall": {"candidate_samples": 2}},
        "pooled_flows": {"samples": 2, "candidate_samples": 3, "mae": 1.0},
    }
    report["monthly"] = {"2024-02": deepcopy(report["overall"])}
    return report


def test_benchmark_rejects_changed_inputs_and_non_target_scores(benchmark_report):
    from copy import deepcopy

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    verify = runpy.run_path(str(script))["_verify_revalidation"]
    report = benchmark_report
    targets = ("rental_0_30",)
    checked = deepcopy(report)
    checked["monthly"]["2024-02"]["rental_0_30"]["mae"] = 2
    with pytest.raises(ValueError, match="rental_0_30"):
        verify(report, checked, targets)
    checked = deepcopy(report)
    verify(report, checked, targets)
    checked["pooled_flows"]["candidate_samples"] += 1
    with pytest.raises(ValueError, match="pooled_flows"):
        verify(report, checked, targets)
    checked = deepcopy(report)
    del checked["overall"]["inventory_60"]["mae"]
    with pytest.raises(ValueError, match="지표 구성"):
        verify(report, checked, targets)
    for section, key, field, value in (
        ("comparison_context", "datasets", "2024-02", "other"),
        ("overall", "rental_0_60", "samples", 1),
        ("overall", "inventory_60", "mae", 2.0),
        ("inventory_comparison", "overall", "candidate_samples", 3),
    ):
        checked = deepcopy(report)
        checked[section][key][field] = value
        with pytest.raises(ValueError, match="재검증|검증 표본"):
            verify(report, checked, targets)


@pytest.mark.parametrize("key", ["inventory_comparison", "inventory_comparison_120"])
def test_benchmark_checks_nested_inventory_scores(key, benchmark_report):
    from copy import deepcopy

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    revalidate = runpy.run_path(str(script))["_verify_revalidation"]

    def verify(comparison):
        revalidate(benchmark_report, {**benchmark_report, key: comparison}, ("rental_0_30",))

    saved = benchmark_report[key] = {
        "overall": {
            "samples": 10**11,
            "historical": {"mae": 1.0},
            "improvement_pct": {"historical": None},
            "observation_coverage_pct": 50.0,
        },
        "monthly": {"2024-02": {"model_c": {"bias": -1.0}}},
        "periods": {"morning": {"persistence": {"rmse": 2.0}}},
    }
    restored = deepcopy(saved)
    restored["overall"]["historical"]["mae"] += 1e-12
    verify(restored)
    for path, value in (
        ("overall.samples", 10**11 + 1),
        ("overall.historical.mae", 1.1),
        ("overall.improvement_pct.historical", 0.0),
        ("overall.observation_coverage_pct", 51.0),
        ("monthly.2024-02.model_c.bias", 1.0),
        ("periods.morning.persistence.rmse", 3.0),
    ):
        restored = deepcopy(saved)
        *parents, field = path.split(".")
        row = restored
        for parent in parents:
            row = row[parent]
        row[field] = value
        with pytest.raises(ValueError) as error:
            verify(restored)
        assert f"{key}.{path}" in str(error.value)
    del restored["periods"]["morning"]
    with pytest.raises(ValueError, match="periods"):
        verify(restored)


def test_benchmark_round_trip_is_isolated(tmp_path, monkeypatch, capsys):
    datasets, inventory = make_training_fixture(tmp_path)
    rentals = tmp_path / "rentals"
    rentals.mkdir()
    history = rentals / "2024-01.parquet"
    with duckdb.connect() as db:
        db.sql(
            """SELECT '1' AS station_no, t AS bucket_start_kst,
                      0 AS rental_count, 1 AS return_count
               FROM range(TIMESTAMP '2024-01-25 07:00', TIMESTAMP '2024-01-25 08:00',
                          INTERVAL '10 minutes') AS slots(t)"""
        ).write_parquet(str(history))
    original = checksum(history)
    evaluate = evaluate_model_c.evaluate_saved_model

    def replace_source(*args, **kwargs):
        # 학습이 끝난 뒤 원본 경로가 바뀌어도 같은 검증 사본을 사용해야 한다.
        history.write_bytes(b"changed")
        assert checksum(kwargs["rental_dir"] / history.name) == original
        assert kwargs["inventory_dir"] != inventory
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(evaluate_model_c, "evaluate_saved_model", replace_source)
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
            "--inventory-dir",
            str(inventory),
            "--rental-dir",
            str(rentals),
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
    assert report["algorithm"] == "random_forest"
    assert report["training_features"] is None
    assert report["target_policy"] is None
    assert report["algorithm_version"] == report["sklearn_version"]
    assert report["max_minutes"] == 60
    assert report["overall"]["rental_0_60"]["samples"] == 250
    assert report["overall"]["inventory_60"]["samples"] == 1
    assert report["inventory_inputs"]["2024-02"]["2024-01"] == original
    comparison = report["inventory_comparison"]
    assert comparison["overall"]["historical"]["mae"] == 5
    assert comparison["periods"]["morning"]["persistence"]["mae"] == 1
    assert comparison["monthly"]["2024-02"]["model_c"]["samples"] == 1
    assert "inventory_comparison_120" not in report
    assert report["stage_seconds"]["inventory_snapshot"] > 0
    assert not report["inventory_notes"]
    assert report["local_only"] is False
    elapsed = report["stage_seconds"]
    assert all(elapsed[key] > 0 for key in ("prepare", "data", "fit", "score", "save", "reload"))
    assert sum(elapsed.values()) == pytest.approx(
        report["train_validate_save_seconds"] + report["reload_validate_seconds"], abs=0.011
    )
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


def test_benchmark_snapshot_keeps_history_and_evidence_together(tmp_path):
    from ai_backend.training.train_model_c import Selection

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    snapshot = runpy.run_path(str(script))["_snapshot_inventory"]
    root = tmp_path / "private"
    root.mkdir()
    stock, rentals = tmp_path / "stock", tmp_path / "rentals"
    evidence = [tmp_path / "features" / Path(name).name for name in TARGET_EVIDENCE_FILES]
    sources = [
        stock / "2024-02.parquet", stock / "2024-03.parquet",
        rentals / "2024-01.parquet", *evidence,
    ]
    for path in sources:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(path.name.encode())
    selection = Selection("base", ("2024-01",), "2024-02", "2024-03", 120)
    versions = snapshot(root, selection, stock, rentals)
    assert versions["2024-02"]["next"] == versions["2024-03"]["stock"]
    for path in evidence:
        assert versions["2024-02"][path.name] == checksum(path)
        path.write_bytes(b"changed")
        assert (root / "features" / path.name).read_bytes() == path.name.encode()


def test_benchmark_unified_policy_and_features(monthly, tmp_path, monkeypatch, capsys):
    from test_unified import identity_inputs

    from ai_backend.training.daejeon_policy import BASES

    identity_inputs(monthly)
    plan = replace(monthly, station_identity=True, unified_revision=1)
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    capsys.readouterr()
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path / "scratch"))
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_random_forest.py"
    settings = tmp_path / "settings.json"
    settings.write_text('{"nthread": 1, "max_bin": 32}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--dataset-dir", str(plan.datasets),
            "--region", "daejeon",
            "--profile", plan.profile,
            "--target-policy", "C",
            "--training-features",
            "--algorithm", "xgboost",
            "--settings", str(settings),
            "--rounds", "2",
            "--train-months", "2025-06",
            "--validation-month", "2025-07",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    result = json.loads(capsys.readouterr().out)
    assert result["target_basis"] == BASES["C"]
    assert result["target_policy"] == "C"
    assert result["training_features"] == []
    assert "model_station_id" in result["feature_columns"]
    assert not any(
        name.startswith(("weight_", "estimated_slots_")) for name in result["feature_columns"]
    )
    assert "inventory_60" not in result["overall"]
    assert result["pooled_flows"]["samples"] == sum(result["validation_rows"].values())
    assert {"wape", "r2", "bias", "candidate_samples"} <= result["pooled_flows"].keys()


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
