from uuid import uuid4

import optuna
import pytest

from ai_backend.training import tuning_tracking
from ai_backend.training.run_history import (
    EXPERIMENT,
    FAILURE_SUMMARY_TAG,
    OPERATOR_TAG,
    Operator,
    tracking_client,
)


def study_with_metadata():
    study = optuna.create_study(study_name="same-name")
    attrs = {
        "study_uuid": uuid4().hex,
        "algorithm": "lightgbm",
        "region": "seoul",
        "profile": "features-base",
        "algorithm_version": "4",
        "optuna_version": optuna.__version__,
        "selection_metric": "rmse",
        "scoring_version": "v1",
        "seed": 42,
        "sampler": "tpe",
        "datasets": [
            {"name": "features-base/2024-01", "context": "training", "sha256": "a" * 64}
        ],
    }
    for key, value in attrs.items():
        study.set_user_attr(key, value)
    return study


def test_sync_repairs_interrupted_writes_and_preserves_run_identity(
    tmp_path, monkeypatch
):
    directory = tmp_path / "tracking"
    study = study_with_metadata()
    tracking = tuning_tracking.TuningTracking(directory, Operator("test", "Tester"))
    tracking.start(study)
    trial = study.ask()
    trial.set_user_attr("training_settings", {"rounds": 2, "objective": "regression"})
    trial.set_user_attr(
        "validation", {"overall": {"rent": {"samples": 27, "rmse": 2.5}}}
    )
    study.tell(trial, 2.5)

    # Simulate losing the first trial notification after parameters and metrics were saved.
    original = tracking.client.log_dict

    def fail_after_metrics(*args):
        if args[-1] == "validation.json":
            raise OSError("interrupted")
        return original(*args)

    monkeypatch.setattr(tracking.client, "log_dict", fail_after_metrics)

    with pytest.warns(RuntimeWarning, match="interrupted"):
        tracking.record_trial(study, study.trials[0])

    client = tracking_client(directory)
    experiment = client.get_experiment_by_name(EXPERIMENT).experiment_id
    before = {r.info.run_id for r in client.search_runs([experiment])}
    resumed = tuning_tracking.TuningTracking(directory, Operator("test", "Tester"))
    resumed.start(study)
    parent = resumed.sync(study)
    runs = client.search_runs([experiment])
    assert len(runs) == 2
    assert {r.info.run_id for r in runs} == before
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent]
    assert len(children) == 1
    child = children[0]
    assert child.info.status == "FINISHED"
    assert child.data.params["rounds"] == "2"
    assert child.data.tags[OPERATOR_TAG] == "test"
    assert child.data.metrics["validation/rent/samples"] == 27
    assert child.data.metrics["validation/score"] == 2.5
    assert len(client.get_metric_history(child.info.run_id, "validation/score")) == 1
    parent_run = client.get_run(parent)
    assert parent_run.inputs.dataset_inputs[0].dataset.digest == "a" * 32
    assert parent_run.data.params["selection_metric"] == "rmse"
    assert parent_run.data.metrics["best_score"] == 2.5
    assert parent_run.data.metrics["trials/complete"] == 1

    # A resumed Study adds its missing failed child without duplicating either earlier run.
    trial = study.ask()
    trial.set_user_attr("error", "invalid rounds")
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    assert resumed.sync(study) == parent
    study.set_user_attr("status", "PARTIAL")
    assert resumed.sync(study, status="KILLED") == parent
    assert client.get_run(parent).data.tags["moduta.study_status"] == "PARTIAL"
    children = client.search_runs(
        [experiment], f"tags.`mlflow.parentRunId` = '{parent}'"
    )
    assert len(children) == 2
    failed = next(r for r in children if r.info.status == "FAILED")
    assert failed.data.tags[FAILURE_SUMMARY_TAG] == "invalid rounds"

    trial = study.ask()
    trial.set_user_attr("interrupted", True)
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    assert resumed.sync(study) == parent
    children = client.search_runs(
        [experiment], f"tags.`mlflow.parentRunId` = '{parent}'"
    )
    killed = next(r for r in children if r.info.status == "KILLED")
    assert killed.data.tags["moduta.interrupted"] == "true"
    assert client.get_run(parent).data.metrics["trials/interrupted"] == 1

    # Study names are display labels: independent Optuna databases can reuse a name.
    another = tuning_tracking.TuningTracking(directory)
    assert another.sync(study_with_metadata(), status="KILLED") != parent
    assert len(client.search_runs([experiment])) == 5


def test_unavailable_or_disabled_tracking_does_not_abort_tuning(tmp_path):
    study = study_with_metadata()
    bad = tmp_path / "not-a-directory"
    bad.write_text("x")
    messages = []
    tracking = tuning_tracking.TuningTracking(bad, progress=messages.append)
    tracking.start(study)
    assert tracking.sync(study) is None
    assert messages and "MLflow" in messages[0]
    assert tuning_tracking.TuningTracking(None).sync(study) is None
