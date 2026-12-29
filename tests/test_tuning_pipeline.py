"""Exercise a retried Prefect tuning task against real Optuna and MLflow databases."""

import errno

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_model_c_training import make_training_fixture

from ai_backend.flows import tuning_pipeline
from ai_backend.training.run_history import Operator, tracking_client
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_space import build_tuning_space


def test_prefect_retry_and_manual_resume_share_one_study_and_mlflow_parent(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression_l1"],
        ranges={},
        fixed_settings={"rounds": 1, "num_threads": 1},
    )
    storage = tmp_path / "studies"
    tracking = tmp_path / "mlflow"
    operator = Operator("tester", "테스트")
    events = []
    options = {
        "on_progress": events.append,
        "storage_dir": storage,
        "study_name": "retry-study",
        "tuning_options": {"preset": "lightgbm-fast", "tpe_startup_trials": 1},
        "tracking_dir": tracking,
        "operator": operator,
    }

    # Fail after the first result is durable. The retried task must resume the
    # original study, so each Trial is fitted and reported exactly once.
    seen = []
    record_trial = tuning_pipeline.TuningTracking.record_trial

    def fail_once(self, study, trial):
        seen.append(trial.number)
        record_trial(self, study, trial)
        if len(seen) == 1:
            raise OSError(errno.EIO, "temporary local storage failure")

    monkeypatch.setattr(tuning_pipeline.TuningTracking, "record_trial", fail_once)
    with prefect_test_harness():
        first = tuning_pipeline.run_tuning_flow(
            datasets, selection, space, n_trials=2, **options
        )
        assert seen == [0, 1]
        assert first["status"] == "COMPLETE"
        assert first["trial_counts"] == {"COMPLETE": 2}
        with pytest.raises(FileExistsError):
            tuning_pipeline.run_tuning_flow(
                datasets, selection, space, n_trials=2, **options
            )
        resumed = tuning_pipeline.run_tuning_flow(
            datasets, selection, space, n_trials=3, resume=True, **options
        )
    attempts = [e for e in events if e.seq == 1]
    assert [e.attempt for e in attempts[:2]] == [1, 2]
    assert attempts[0].execution_id == attempts[1].execution_id
    assert attempts[-1].attempt == 1
    assert attempts[-1].execution_id != attempts[0].execution_id
    assert events[-1].study_uuid == resumed["study_uuid"]
    assert seen == [0, 1, 2]
    assert resumed["tuning_options"] == first["tuning_options"]
    assert first["tuning_options"]["tpe_startup_trials"] == 1
    assert first["search_space"] == space.to_dict()
    assert resumed["trials"][:2] == first["trials"]
    assert resumed["prefect_flow_run_id"] != first["prefect_flow_run_id"]
    assert resumed["mlflow_run_id"] == first["mlflow_run_id"]
    client = tracking_client(tracking)
    parent = client.get_run(resumed["mlflow_run_id"])
    assert parent.info.status == "FINISHED"
    assert parent.data.tags["moduta.tuning_preset"] == "lightgbm-fast"
    assert parent.data.tags["moduta.study_id"] == options["study_name"]
    assert parent.data.tags["moduta.operator_id"] == operator.id
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{parent.info.run_id}'",
    )
    assert sorted(child.data.tags["moduta.trial_number"] for child in children) == [
        "0",
        "1",
        "2",
    ]
    assert all(child.info.status == "FINISHED" for child in children)


def test_tuning_flow_rejects_unnamed_resume_before_starting_prefect(tmp_path):
    with pytest.raises(ValueError, match="Study 이름"):
        tuning_pipeline.run_tuning_flow(
            tmp_path,
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            build_tuning_space("lightgbm"),
            storage_dir=tmp_path,
            resume=True,
        )
