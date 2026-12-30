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


def test_recommended_clipboard_cli_refits_actual_workers(tmp_path, monkeypatch):
    import asyncio
    import json
    import sys
    from dataclasses import replace

    import duckdb
    import numpy as np
    from nicegui import ui
    from nicegui.testing.user_simulation import user_simulation

    from ai_backend.training import train_model_c as training
    from ai_backend.training.model_artifacts import read_model
    from ai_backend.training.model_catalog import read_model_run
    from ai_backend.ui.training_settings_state import TrainingSettingsState
    from ai_backend.ui.tuning_results import TuningResults

    datasets, selection, _ = inputs(tmp_path)
    selection = replace(selection, max_minutes=30)
    # 월별 조인과 범주 인코딩이 여러 행 그룹에서 병렬로 실행되는 조건을 재현한다.
    folder = datasets / selection.profile / "2024-01"
    with duckdb.connect(config={"threads": 4}) as db:
        for name in ("features", "targets"):
            path = folder / f"{name}.parquet"
            db.execute(
                """CREATE OR REPLACE TEMP TABLE expanded AS
                   SELECT * EXCLUDE (i) REPLACE ((station_no::INT + 2*i)::VARCHAR AS station_no)
                   FROM read_parquet(?) CROSS JOIN range(1440) copies(i)
                   WHERE prediction_at_kst < '2024-01-03'""",
                [str(path)],
            )
            db.table("expanded").write_parquet(str(path), row_group_size=32768)
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        fixed_settings={
            "rounds": 5,
            "num_threads": 4,
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
        },
        ranges={},
    )
    fit = tuning.fit_model_c
    samples = {}

    def capture(*args, **kwargs):
        models = fit(*args, **kwargs)
        for target, model in models.items():
            x = kwargs["monitor"].for_target(target).X
            samples[target] = (x, model.predict(x, num_threads=1))
        return models

    monkeypatch.setattr(tuning, "fit_model_c", capture)
    report = tuning.study_summary(
        tuning.tune_model_c(
            datasets, selection, space, n_trials=1, tuning_options=EARLY
        )
    )
    [trial] = report["trials"]
    copied = Mock()
    applied = Mock()
    monkeypatch.setattr(ui.clipboard, "write", copied)

    def page():
        TuningResults(applied).update(report)

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("실제 실행 2회 · 최적 1회")
            user.find(marker="copy-trial").click()
            user.find(marker="apply-trial").click()

    asyncio.run(interact())
    applied.assert_called_once_with(report, trial)
    payload = json.loads(copied.call_args.args[0])
    assert payload["best_rounds_by_target"] == trial["best_rounds_by_target"]
    for patch in (
        {"training_features": []},
        {"training_settings": {**trial["training_settings"], "rounds": 4}},
        {"extra": True},
    ):
        with pytest.raises(ValueError):
            training._parse_refit_config({**payload, **patch}, "seoul")
    unsigned = payload.copy()
    del unsigned["refit_sha256"]
    with pytest.raises(ValueError, match="체크섬"):
        training._parse_refit_config(unsigned, "seoul")
    config = tmp_path / "best.json"
    config.write_text(copied.call_args.args[0], encoding="utf-8")
    models = tmp_path / "models"
    monkeypatch.delenv("MODUTA_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(training.storage_settings, "drive_root", lambda _: None)
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model_c",
            "--settings",
            str(config),
            "--max-minutes",
            "30",
            "--dataset-dir",
            str(datasets),
            "--models-dir",
            str(models),
            "--profile",
            selection.profile,
            "--train-months",
            "2024-01",
            "--validation-start",
            "2024-02",
            "--validation-end",
            "2024-02",
        ],
    )
    worker = Mock(wraps=training._fit_in_worker)
    monkeypatch.setattr(training, "_fit_in_worker", worker)
    training.main()
    assert {call.args[1]: call.args[3] for call in worker.call_args_list} == payload[
        "best_rounds_by_target"
    ]
    [folder] = models.glob("run-*")
    run = read_model_run(folder, "CLI")
    assert run.manifest["rounds"] == 5
    assert run.manifest["best_rounds_by_target"] == payload["best_rounds_by_target"]
    assert run.tuning_validation_months == ("2024-02",)
    for target, path in run.files.items():
        x, expected = samples[target]
        model = read_model(path, target, run.manifest, threads=1)
        np.testing.assert_array_equal(model.predict(x, num_threads=1), expected)
    scores = json.loads((folder / "metrics.json").read_bytes())
    assert scores["selection_score"] == trial["score"]
    assert (
        scores["target_averages"]["overall"]
        == trial["validation"]["target_averages"]["overall"]
    )
    state = TrainingSettingsState()
    state.load_model(run)
    compatible = state.copied_model.compatible_rounds
    assert (
        compatible(state.resolved(), selection, None, "seoul")
        == payload["best_rounds_by_target"]
    )
    for changed in (
        replace(selection, max_minutes=60),
        replace(selection, policy="T02"),
    ):
        assert compatible(state.resolved(), changed, None, "seoul") is None
    assert compatible(state.resolved(), selection, (), "seoul") is None
    state.set_value("rounds", 4)
    assert compatible(state.resolved(), selection, None, "seoul") is None


@pytest.mark.parametrize(
    "phase",
    [
        "sample",
        "matrix",
        "early",
        "maps",
        "before_validation",
        "validation",
        "before_grant",
        "after_grant",
        "after_trial",
    ],
)
def test_stop_acceptance_order(phase, tmp_path, monkeypatch):
    import optuna

    from ai_backend.training import tuning_monitor
    from ai_backend.training.tuning_control import StopMode, TuningControl, request_stop
    from ai_backend.training.tuning_monitor import TuningMonitor
    from ai_backend.training.tuning_progress import TuningRuntime

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    seen = []

    def stop(at):
        if phase == at and not seen:
            mode = (
                StopMode.AFTER_TRIAL if phase == "after_trial" else StopMode.IMMEDIATE
            )
            seen.append(request_stop(runtime, runtime.active(), mode=mode))

    sample = tuning_monitor._sample

    def sampling(*args):
        stop("sample")
        return sample(*args)

    score = TuningMonitor.score
    calls = 0

    def evaluate(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            stop("early")
            stop("after_trial")
        return score(*args)

    attr = optuna.Trial.set_user_attr

    def record(self, key, value):
        attr(self, key, value)
        if key == "executed_rounds_by_target":
            stop("maps")
        if key == "best_rounds_by_target":
            stop("before_validation")

    check = TuningControl.check_stop

    def confirm(self, **kwargs):
        if kwargs.get("final"):
            stop("before_grant")
        check(self, **kwargs)
        if kwargs.get("final"):
            stop("after_grant")

    def observe(event):
        if event.stage == "matrix":
            stop("matrix")
        if event.stage == "validate" and event.validation_month:
            stop("validation")

    monkeypatch.setattr(tuning_monitor, "_sample", sampling)
    monkeypatch.setattr(TuningMonitor, "score", evaluate)
    monkeypatch.setattr(optuna.Trial, "set_user_attr", record)
    monkeypatch.setattr(TuningControl, "check_stop", confirm)
    args = inputs(tmp_path)
    options = {"storage_dir": tmp_path, "study_name": "demo"}
    acknowledged = []
    study = tuning.tune_model_c(
        *args,
        **options,
        n_trials=2,
        tuning_options=EARLY,
        on_progress=observe,
        on_stop_acknowledged=lambda: acknowledged.append(1),
    )
    assert seen and acknowledged == [1]
    assert runtime.active() is None
    if phase == "sample":
        assert study is None
        return
    report = tuning.study_summary(study)
    complete = phase in {"after_grant", "after_trial"}
    assert report["trial_counts"] == {("COMPLETE" if complete else "INTERRUPTED"): 1}
    assert report["remaining_trials"] == 2 - int(complete)
    assert len(report["ranking"]) == int(complete)
    if phase in {"maps", "after_trial"}:
        resumed = tuning.study_summary(
            tuning.tune_model_c(*args, **options, resume=True)
        )
        assert resumed["trial_counts"]["COMPLETE"] == 2
        assert resumed["remaining_trials"] == 0
        assert len(resumed["ranking"]) == 2
