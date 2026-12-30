"""Actual LightGBM fitting, shared monitor, Optuna callbacks and portable snapshots."""

import json
from copy import deepcopy
from dataclasses import replace
from math import inf, nextafter
from unittest.mock import Mock

import optuna
import pytest
from test_early_stopping_integration import EARLY, inputs
from test_model_c_period_evidence import fit_copy_in_process, make_inputs

from ai_backend.training import train_model_c as training
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.study_sharing import (
    publish_study,
    read_shared_study,
    study_snapshot_digest,
)
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_control import StopMode, TuningControl, request_stop
from ai_backend.training.tuning_options import resolve_tuning_options
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_progress import TuningRuntime
from ai_backend.training.tuning_pruning import SameStepMedianPruner, TrialPruning
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.training.tuning_storage import count_budgeted_trials, load_local_study
from ai_backend.ui.tuning_results import pruning_description, search_description

PRUNE = {"pruning": {}}


def space():
    return build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        fixed_settings={"rounds": 5, "num_threads": 1, "min_data_in_leaf": 1},
        ranges={"learning_rate": [0.01, 0.2]},
    )


def queue(study, rates=(0.15, 0.15, 0.15, 0.01, 0.2)):
    for rate in rates:
        study.enqueue_trial({"learning_rate": rate})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.23456789, "1.23457 > 완료 3개 중앙값 1"),
        (nextafter(1.0, inf), "1.0000000000000002 > 완료 3개 중앙값 1.0"),
    ],
)
def test_pruning_display_distinguishes_close_scores(
    tmp_path, monkeypatch, value, expected
):
    from ai_backend.training.tuning_monitor import TuningMonitor

    root, choice, _ = inputs(tmp_path)
    # The first three completed trials set the median. Only the fourth is worse.
    scores = iter([1.0] * 3 + [value])

    def average(self, partial):
        return next(scores) if len(partial) == 2 else 1.0

    monkeypatch.setattr(TuningMonitor, "average", average)
    messages = []
    study = tuning.tune_model_c(
        root,
        choice,
        space(),
        n_trials=4,
        tuning_options=PRUNE,
        progress=messages.append,
    )
    last = tuning.study_summary(study)["trials"][-1]
    assert last["state"] == "PRUNED"
    assert last["pruning_steps"][-1]["value"] == value
    assert expected in pruning_description(last)
    assert any("PRUNED" in msg and expected in msg for msg in messages)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("prune", [False, True])
def test_real_combinations_and_refit(tmp_path, monkeypatch, early, prune):
    datasets = tmp_path / "sets"
    make_inputs(datasets, "seoul")
    selection = Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120)
    options = {**(EARLY if early else {}), **(PRUNE if prune else {})}
    build = Mock(wraps=tuning.build_monitor)
    validate = Mock(wraps=tuning.score_model_c)
    monkeypatch.setattr(tuning, "build_monitor", build)
    monkeypatch.setattr(tuning, "score_model_c", validate)
    models = []
    monitors = []
    native = training.fit_lightgbm_regressor

    def fit(*args, **kwargs):
        models.append(args[1])
        if early:
            monitors.append(kwargs["monitor"])
        return native(*args, **kwargs)

    monkeypatch.setattr(training, "fit_lightgbm_regressor", fit)
    study = tuning.tune_model_c(
        datasets,
        selection,
        space(),
        n_trials=5,
        tuning_options=options,
        on_study_ready=queue,
        sampler="random" if early else "tpe",
    )
    report = tuning.study_summary(study)
    assert build.call_count == int(early or prune)
    assert isinstance(
        study.pruner, SameStepMedianPruner if prune else optuna.pruners.NopPruner
    )
    assert validate.call_count == 5 - int(prune)
    assert len(models) == 30 - 4 * int(prune)
    if early:
        assert len({id(m) for m in monitors}) == 1
    assert all(
        ("best_rounds_by_target" in row) == (early and row["state"] == "COMPLETE")
        for row in report["trials"]
    )
    assert bool(study.trials[0].intermediate_values) == prune
    drive = tmp_path / "drive"
    drive.mkdir()
    digest = publish_study(drive, report)
    shared = read_shared_study(drive, report["study_uuid"], digest)
    assert study_snapshot_digest(shared) == digest
    if prune:
        dropped = shared["trials"][3]
        assert dropped["state"] == "PRUNED" and dropped["score"] is None
        assert "validation" not in dropped and "best_rounds_by_target" not in dropped
        assert "4개 생략" in pruning_description(dropped)
        assert "최소 비교 3개" in search_description(shared)
        assert not any(r["trial"] == 3 for r in report["ranking"])
        assert shared["trials"][4]["pruning_steps"][0]["reference_count"] == 3
        with pytest.raises(ValueError):
            trial_origin(shared, 3)
        for field, value in (
            ("threshold", 0),
            ("reason", "foreign"),
            ("skipped_targets", 0),
            ("sample_id", "b" * 64),
            ("path", "private"),
        ):
            altered = deepcopy(shared)
            altered["trials"][3]["pruning_steps"][0][field] = value
            with pytest.raises(ValueError, match="Pruning"):
                study_snapshot_digest(altered)
    winner = shared["ranking"][0]["trial"]
    origin = trial_origin(shared, winner)
    assert origin == trial_origin(report, winner)
    # Keep real LightGBM and artifact writes. Only avoid starting a child per target.
    monkeypatch.setattr(training, "fit_lightgbm_regressor", native)
    monkeypatch.setattr(training, "_fit_in_worker", fit_copy_in_process)
    folder = training.train_model_c(
        datasets,
        tmp_path / "models",
        selection,
        settings=origin["training_settings"],
        tuning_origin=origin,
        source_study=shared,
        tracking_dir=tmp_path / "mlflow",
    )
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert result["selection_score"] == origin["score"]


@pytest.mark.parametrize("minutes", [30, 60])
def test_resume_restores_options_steps_and_history(tmp_path, minutes):
    root, selection, _ = inputs(tmp_path)
    args = (root, replace(selection, max_minutes=minutes), space())
    config = {"storage_dir": tmp_path, "study_name": "resume"}
    first = tuning.tune_model_c(
        *args,
        **config,
        n_trials=3,
        tuning_options={**PRUNE, "preset": "lightgbm-fast"},
        on_study_ready=lambda s: queue(s, [0.15] * 3),
    )
    assert isinstance(first.pruner, SameStepMedianPruner)
    with pytest.raises(ValueError, match="tuning_options"):
        tuning.tune_model_c(*args, **config, resume=True, tuning_options={})
    next_study = tuning.tune_model_c(
        *args,
        **config,
        resume=True,
        n_trials=4,
        on_study_ready=lambda s: queue(s, [0.01]),
    )
    assert isinstance(next_study.pruner, SameStepMedianPruner)
    loaded = load_local_study(tmp_path, "resume")
    assert isinstance(loaded.pruner, SameStepMedianPruner)
    last = loaded.trials[-1]
    assert set(last.intermediate_values) == {1}
    if minutes == 30:
        assert (
            last.state == optuna.trial.TrialState.COMPLETE
            and "pruning_steps" not in last.user_attrs
        )
    else:
        assert last.state == optuna.trial.TrialState.PRUNED
        assert last.user_attrs["pruning_steps"][0]["skipped_targets"] == 2
        runtime = TuningRuntime(tmp_path, "resume", region="seoul")
        row = runtime.timings(loaded.user_attrs["study_uuid"])["trials"][3]
        assert 0 < row["pruning_decision_seconds"] < row["seconds"]["monitor"]
    assert count_budgeted_trials(loaded) == 4
    assert len(tuning.tune_model_c(*args, **config, resume=True).trials) == 4


@pytest.mark.parametrize("mode", list(StopMode))
def test_real_stop_before_prune_commit(tmp_path, monkeypatch, mode):
    root, choice, _ = inputs(tmp_path)
    check = TuningControl.check_stop
    seen = []
    acknowledged = []

    def request_on_fourth(self, *, force=False, final=False):
        if final and len(seen) == 3 and not acknowledged:
            acknowledged.append(request_stop(self.runtime, self.key, mode=mode))
        check(self, force=force, final=final)

    monkeypatch.setattr(TuningControl, "check_stop", request_on_fourth)
    study = tuning.tune_model_c(
        root,
        choice,
        space(),
        study_name="race",
        storage_dir=tmp_path,
        n_trials=5,
        tuning_options=PRUNE,
        on_study_ready=queue,
        on_trial_end=lambda study, trial: seen.append(trial.number),
    )
    assert seen == [0, 1, 2, 3] and acknowledged
    report = tuning.study_summary(study)
    immediate = mode == StopMode.IMMEDIATE
    assert report["trials"][3]["state"] == ("INTERRUPTED" if immediate else "PRUNED")
    assert report["remaining_trials"] == 1 + int(immediate)
    assert report["status"] == "PARTIAL" and len(report["ranking"]) == 3


def test_regional_pruning_and_monitor_contract(tmp_path, monkeypatch):
    make_inputs(tmp_path, "daejeon")
    selection = Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120)
    real = TrialPruning.on_model
    calls = []

    def observe(self, target, model):
        calls.append((target, model.best_iteration))
        return real(self, target, model)

    monkeypatch.setattr(TrialPruning, "on_model", observe)
    study = tuning.tune_model_c(
        tmp_path,
        selection,
        space(),
        region="daejeon",
        n_trials=5,
        tuning_options={**PRUNE, **EARLY},
        on_study_ready=queue,
    )
    assert len(calls) == 26 and all(best == 1 for _, best in calls)
    report = tuning.study_summary(study)
    drive = tmp_path / "drive"
    drive.mkdir()
    digest = publish_study(drive, report)
    assert (
        read_shared_study(drive, report["study_uuid"], digest, region="daejeon")[
            "ranking"
        ]
        == report["ranking"]
    )


@pytest.mark.parametrize(
    "raw",
    [
        True,
        {"version": True},
        {"version": 2},
        {"other": 1},
        {"method": "other"},
        {"min_references": 2},
        {"min_references": True},
        {"min_references": 3.1},
    ],
)
def test_reject_invalid_pruning_options(raw):
    with pytest.raises(ValueError):
        resolve_tuning_options("lightgbm", {"pruning": raw})


@pytest.mark.parametrize("algorithm", ["xgboost", "catboost", "random_forest"])
def test_only_lightgbm(algorithm):
    with pytest.raises(ValueError, match="LightGBM"):
        resolve_tuning_options(algorithm, PRUNE)


def test_prefect_retry_preserves_pruner_and_pruned_child(tmp_path, monkeypatch):
    import errno

    from prefect.testing.utilities import prefect_test_harness

    from ai_backend.flows import tuning_pipeline
    from ai_backend.training.run_history import Operator, tracking_client

    datasets = tmp_path / "sets"
    make_inputs(datasets, "seoul")
    choice = Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120)
    attempts = []
    seen = []
    record = tuning_pipeline.TuningTracking.record_trial

    def search(*, on_study_ready, **kwargs):
        def ready(study):
            attempts.append(type(study.pruner))
            if not study.trials:
                queue(study)
            on_study_ready(study)

        return tuning.tune_model_c(on_study_ready=ready, **kwargs)

    def fail_once(self, study, trial):
        seen.append(trial.number)
        record(self, study, trial)
        if len(seen) == 1:
            raise OSError(errno.EIO, "temporary tracking error")

    monkeypatch.setattr(tuning_pipeline, "tune_model_c", search)
    monkeypatch.setattr(tuning_pipeline.TuningTracking, "record_trial", fail_once)
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    tracking = tmp_path / "mlflow"
    with prefect_test_harness():
        report = tuning_pipeline.run_tuning_flow(
            datasets,
            choice,
            space(),
            n_trials=5,
            tuning_options=PRUNE,
            tracking_dir=tracking,
            storage_dir=tmp_path / "studies",
            operator=Operator("tester", "테스트"),
            study_name="prune-retry",
        )
    assert attempts == [SameStepMedianPruner] * 2 and seen == list(range(5))
    assert report["trial_counts"] == {"COMPLETE": 4, "PRUNED": 1}
    client = tracking_client(tracking)
    parent = client.get_run(report["mlflow_run_id"])
    assert parent.data.tags["moduta.pruning"] == "same_step_median"
    runs = client.search_runs([parent.info.experiment_id])
    assert len(runs) == 6
    [pruned] = [run for run in runs if run.info.status == "KILLED"]
    assert pruned.data.metrics["pruning/skipped_targets"] == 4
    assert pruned.data.tags["moduta.trial_state"] == "PRUNED"


def test_changed_sample_fails_before_fitting_and_leaves_no_recommendation(
    tmp_path, monkeypatch
):
    root, choice, _ = inputs(tmp_path)

    def change_digest(study):
        metadata = deepcopy(study.user_attrs["monitor_metadata"])
        metadata["targets"]["rental_0_30"]["digest"] = "a" * 64
        study.set_user_attr("monitor_metadata", metadata)

    fit = Mock(side_effect=AssertionError("표본 불일치 이후 학습 실행"))
    monkeypatch.setattr(tuning, "fit_model_c", fit)
    study = tuning.tune_model_c(
        root,
        choice,
        space(),
        tuning_options=PRUNE,
        n_trials=1,
        on_study_ready=change_digest,
    )
    report = tuning.study_summary(study)
    assert report["status"] == "FAILED" and not report["ranking"]
    assert report["trial_counts"] == {"FAIL": 1} and not report["remaining_trials"]
    assert "검증 표본" in report["trials"][0]["error"]
    fit.assert_not_called()
    with pytest.raises(ValueError):
        trial_origin(report, 0)
