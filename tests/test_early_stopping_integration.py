"""Real LightGBM candidates over a temporary regional dataset."""

from unittest.mock import Mock

import pytest
from test_model_c_training import make_training_fixture

from ai_backend.training import tune_model_c as tuning
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_options import resolve_tuning_options
from ai_backend.training.tuning_space import build_tuning_space

EARLY = {"early_stopping": {"min_rounds": 2, "patience": 1, "min_delta": 1e6}}


def inputs(root, rounds=5):
    datasets, _ = make_training_fixture(root)
    return (
        datasets,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        build_tuning_space(
            "lightgbm",
            objectives=["regression"],
            fixed_settings={"rounds": rounds, "num_threads": 1},
            ranges={},
        ),
    )


@pytest.mark.parametrize("options", [None, EARLY, {"preset": "lightgbm-fast", **EARLY}])
def test_one_monitor_per_search_and_real_iterations(tmp_path, monkeypatch, options):
    build = Mock(wraps=tuning.build_monitor)
    fit = Mock(wraps=tuning.fit_model_c)
    monkeypatch.setattr(tuning, "build_monitor", build)
    monkeypatch.setattr(tuning, "fit_model_c", fit)
    events = []
    report = tuning.study_summary(
        tuning.tune_model_c(
            *inputs(tmp_path),
            n_trials=2,
            tuning_options=options,
            selection_metric="rmse",
            on_progress=events.append,
        )
    )
    assert report["trial_counts"] == {"COMPLETE": 2}
    assert len(report["ranking"]) == 2
    assert build.call_count == int(bool(options))
    assert fit.call_count == 2
    if options:
        first, second = fit.call_args_list
        monitor = first.kwargs["monitor"]
        assert monitor is second.kwargs["monitor"]
        assert monitor.metadata() == report["monitor_metadata"]
        assert monitor.spec.selection_metric == "rmse"
        assert any(e.stage == "monitor" for e in events)
        assert max(e.iteration or 0 for e in events) == 2
    else:
        assert "monitor_metadata" not in report
        assert max(e.iteration or 0 for e in events) == 5
    for trial in report["trials"]:
        assert trial["training_settings"]["rounds"] == 5
        if options:
            assert set(trial["best_rounds_by_target"].values()) == {1}
            assert set(trial["executed_rounds_by_target"].values()) == {2}
        else:
            assert "best_rounds_by_target" not in trial


@pytest.mark.parametrize(
    "patch",
    [
        {"patience": True},
        {"min_rounds": 0},
        {"min_delta": -1},
        {"min_delta": float("inf")},
        {"min_delta": float("nan")},
        {"min_rounds": "7"},
        {"enable": True},
    ],
)
def test_bad_controls(patch):
    with pytest.raises(ValueError):
        resolve_tuning_options("lightgbm", {"early_stopping": patch})


def test_control_contract():
    for algorithm in ("xgboost", "catboost", "random_forest"):
        with pytest.raises(ValueError, match="LightGBM"):
            resolve_tuning_options(algorithm, EARLY)
    for patch in (
        {"selection_metric": "mse"},
        {"max_rows": 0},
        {"version": 2},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            resolve_tuning_options("lightgbm", {**EARLY, "monitor": patch})
    options = resolve_tuning_options(
        "lightgbm", {"early_stopping": {}}, selection_metric="MSE"
    )
    assert options.to_dict()["early_stopping"] == {
        "min_rounds": 50,
        "patience": 30,
        "min_delta": 0.0,
    }
    assert options.monitor.selection_metric == "mse"


def test_sqlite_and_portable_summary_match(tmp_path):
    from copy import deepcopy

    from ai_backend.training.study_sharing import (
        publish_study,
        read_shared_study,
        study_snapshot_digest,
    )
    from ai_backend.training.tuning_origin import trial_origin
    from ai_backend.training.tuning_progress import TuningRuntime

    args = inputs(tmp_path)
    options = {"storage_dir": tmp_path / "local", "study_name": "early"}
    first = tuning.tune_model_c(*args, **options, n_trials=1, tuning_options=EARLY)
    original = first.user_attrs["monitor_metadata"]
    runtime = TuningRuntime(options["storage_dir"], "early", region="seoul")
    timing = runtime.timings(first.user_attrs["study_uuid"])["trials"][0]
    assert set(timing["executed_rounds_by_target"].values()) == {2}
    assert timing["seconds"]["monitor"] > 0
    for changed in ({}, {"early_stopping": {}}, {**EARLY, "monitor": {"max_rows": 2}}):
        with pytest.raises(ValueError):
            tuning.tune_model_c(*args, **options, resume=True, tuning_options=changed)
    resumed = tuning.tune_model_c(*args, **options, n_trials=2, resume=True)
    report = tuning.study_summary(resumed)
    assert report["monitor_metadata"] == original
    assert len(report["ranking"]) == 2
    origin = trial_origin(report, 0)
    (tmp_path / "mock").mkdir()
    digest = publish_study(tmp_path / "mock", report)
    shared = read_shared_study(tmp_path / "mock", report["study_uuid"], digest)
    assert origin == trial_origin(shared, 0)
    assert origin["monitor_metadata"] == original
    assert set(origin["best_rounds_by_target"].values()) == {1}
    target = next(iter(original["targets"]))
    for key, value in [
        ("best_rounds_by_target", None),
        ("executed_rounds_by_target", {}),
        ("best_rounds_by_target", {**origin["best_rounds_by_target"], target: True}),
        (
            "executed_rounds_by_target",
            {**origin["executed_rounds_by_target"], target: 6},
        ),
        ("training_settings", {**origin["training_settings"], "rounds": 7}),
    ]:
        invalid = deepcopy(report)
        invalid["trials"][0][key] = value
        with pytest.raises(ValueError):
            study_snapshot_digest(invalid)
    for change in (
        {"count": 0},
        {"digest": "x"},
        {"raw": "not public"},
        {"monthly_counts": {}},
    ):
        invalid = deepcopy(report)
        invalid["monitor_metadata"]["targets"][target].update(change)
        with pytest.raises(ValueError):
            study_snapshot_digest(invalid)
    altered = deepcopy(original)
    altered["targets"][target]["digest"] = "0" * 64
    resumed.set_user_attr("monitor_metadata", altered)
    with pytest.raises(ValueError, match="monitor_metadata"):
        tuning.tune_model_c(*args, **options, resume=True)
