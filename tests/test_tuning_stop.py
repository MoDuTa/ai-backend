"""Real Optuna storage and callbacks, with a test owner for the runtime contract."""

import errno
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Event

import optuna
import pytest
from prefect.testing.utilities import prefect_test_harness
from test_model_c_training import make_training_fixture
from test_tuning_control import Key, RuntimeStub

from ai_backend.flows import training_pipeline, tuning_pipeline
from ai_backend.local_job import WorkflowStopped
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.run_history import Operator, tracking_client
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_control import TuningControl, request_stop
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.training.tuning_storage import count_budgeted_trials, load_local_study


def inputs(tmp_path):
    datasets, _ = make_training_fixture(tmp_path)
    return (
        datasets,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        build_tuning_space(
            "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
    )


def score(value):
    return {
        "overall": {key: {"samples": 1, "mae": value} for key in TARGETS},
        "selection_score": value,
    }


@pytest.fixture
def search(tmp_path):
    return partial(
        tuning.tune_model_c, *inputs(tmp_path), storage_dir=tmp_path, study_name="demo"
    )


def controlled(search, runtime, **kwargs):
    control = TuningControl(runtime, runtime.current)

    def ready(study):
        runtime.ready(runtime.current, study.user_attrs["study_uuid"])

    acknowledged = []
    study = search(
        control=control,
        on_study_ready=ready,
        on_stop_acknowledged=lambda: acknowledged.append(True),
        **kwargs,
    )
    assert control.state.closed
    assert bool(acknowledged) == control.state.stop_acknowledged
    assert "stop_acknowledged" not in study.user_attrs
    return tuning.study_summary(study), control.state


@pytest.mark.parametrize(
    "phase", ["prepare", "ready", "fit", "validate", "record", "sync"]
)
def test_stop_windows(search, tmp_path, monkeypatch, phase):
    runtime = RuntimeStub()
    calls = []

    def stop(at):
        if at == phase:
            request_stop(runtime, runtime.current)

    def fit(*args, **kwargs):
        calls.append("fit")
        stop("fit")

    def validate(*args, **kwargs):
        calls.append("validate")
        stop("validate")
        return score(2.0)

    def record(study, trial):
        persisted = load_local_study(tmp_path, "demo").trials[trial.number]
        assert persisted.state == trial.state == optuna.trial.TrialState.COMPLETE
        calls.append("record")
        stop("record")

    def progress(message):
        if message.endswith("입력 준비"):
            stop("prepare")
        if "전체 목표" in message:
            stop("ready")

    early = phase in {"prepare", "ready"}
    if early:
        monkeypatch.setattr(
            optuna.Study, "optimize", lambda *a, **kw: pytest.fail("started")
        )
    monkeypatch.setattr(tuning, "fit_model_c", fit)
    monkeypatch.setattr(tuning, "score_model_c", validate)
    report, state = controlled(
        search,
        runtime,
        n_trials=1 if phase == "sync" else 2,
        on_trial_end=record,
        progress=progress,
        on_study_exit=lambda *_: stop("sync"),
    )
    assert state.stop_acknowledged
    assert state.last_trial == (None if early else 0)
    assert calls == ([] if early else ["fit", "validate", "record"])
    assert report["status"] == ("COMPLETE" if phase == "sync" else "PARTIAL")
    assert len(report["ranking"]) == int(not early)
    with pytest.raises(ValueError):
        request_stop(runtime, runtime.current)


def test_preparation_error_is_not_a_successful_stop(search, monkeypatch):
    runtime = RuntimeStub()

    def fail(*args, **kwargs):
        request_stop(runtime, runtime.current)
        raise OSError("input missing")

    monkeypatch.setattr(tuning, "prepare_model_c_data", fail)
    control = TuningControl(runtime, runtime.current)
    with pytest.raises(OSError, match="input missing"):
        search(control=control)
    assert control.state.closed


def test_retry_after_stop_before_resume_binds_study(search, tmp_path, monkeypatch):
    from ai_backend.training.tuning_progress import TuningRuntime

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    first = search(
        n_trials=2, on_trial_end=lambda *_: request_stop(runtime, runtime.active())
    )
    assert len(first.trials) == 1
    retry = partial(search, n_trials=2, resume=True, execution_id="resume")

    def fail(*args, **kwargs):
        key = runtime.active()
        assert key.study_uuid is None
        request_stop(runtime, key)
        raise OSError(errno.EIO, "input unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(tuning, "prepare_model_c_data", fail)
        with pytest.raises(OSError, match="input unavailable"):
            retry(attempt=1)
        acknowledged = []
        assert (
            retry(attempt=2, on_stop_acknowledged=lambda: acknowledged.append(True))
            is None
        )
        assert acknowledged == [True]
    assert runtime.active() is None
    assert len(first.trials) == 1
    resumed = search(n_trials=2, resume=True)
    assert [trial.number for trial in resumed.trials] == [0, 1]


def test_six_durable_trials_then_fourteen_new_trials(search, monkeypatch):
    runtime = RuntimeStub()
    seen = []

    def evaluate(trial, data, space, metric, observer):
        seen.append(trial.number)
        trial.set_user_attr("training_settings", space.sample(trial))
        if trial.number == 5:
            request_stop(runtime, runtime.current)
        value = 1.0 + trial.number % 6
        trial.set_user_attr("validation", score(value))
        return value

    monkeypatch.setattr(tuning, "_evaluate_trial", evaluate)
    before, stopped = controlled(search, runtime, n_trials=20)
    assert stopped.stop_acknowledged and stopped.last_trial == 5
    assert seen == list(range(6)) and before["remaining_trials"] == 14
    assert before["status"] == "PARTIAL" and before["trial_counts"] == {"COMPLETE": 6}
    runtime.current = Key(execution_id="resume")
    after, done = controlled(search, runtime, resume=True, n_trials=20)
    assert not done.stop_acknowledged and seen[6:] == list(range(6, 20))
    assert after["status"] == "COMPLETE" and after["remaining_trials"] == 0
    for key in (
        "study_uuid",
        "study_id",
        "n_trials",
        "training_months",
        "validation_months",
        "datasets",
        "target_basis",
        "search_space",
        "sampler",
        "seed",
        "selection_metric",
    ):
        assert before[key] == after[key]
    assert before["trials"] == after["trials"][:6]
    assert before["ranking"] == [row for row in after["ranking"] if row["trial"] < 6]


@pytest.mark.parametrize("after_grant", [True, False])
def test_next_start_and_stop_have_a_single_order(search, monkeypatch, after_grant):
    runtime = RuntimeStub()
    entered, release = Event(), Event()
    boundary = TuningControl.boundary

    def paused(self, last_trial, *, close=False):
        if last_trial != 0 or close:
            return boundary(self, last_trial, close=close)
        if after_grant:
            granted = boundary(self, last_trial)
        entered.set()
        assert release.wait(30)
        return granted if after_grant else boundary(self, last_trial)

    monkeypatch.setattr(TuningControl, "boundary", paused)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(controlled, search, runtime, n_trials=3)
        try:
            assert entered.wait(30)
            request_stop(runtime, runtime.current)
        finally:
            release.set()
        report, state = future.result()
    assert len(report["trials"]) == 1 + after_grant
    assert state.stop_acknowledged and state.last_trial == int(after_grant)


@pytest.mark.parametrize("kind", ["FAIL", "PRUNED"])
@pytest.mark.parametrize("budget", [1, 2])
def test_unranked_terminal_trial_can_stop(search, monkeypatch, kind, budget):
    runtime = RuntimeStub()

    def evaluate(trial, *args):
        if kind == "PRUNED":
            trial.report(0.1, 1)
            raise optuna.TrialPruned()
        raise tuning._TrialFailure()

    def record(study, trial):
        assert trial.state.name == kind and count_budgeted_trials(study) == 1
        assert not trial.user_attrs.get("interrupted")
        request_stop(runtime, runtime.current)

    monkeypatch.setattr(tuning, "_evaluate_trial", evaluate)
    report, state = controlled(search, runtime, n_trials=budget, on_trial_end=record)
    assert state.stop_acknowledged and not report["ranking"]
    assert (
        report["trial_counts"] == {kind: 1} and report["remaining_trials"] == budget - 1
    )
    assert report["status"] == ("FAILED" if budget == 1 else "PARTIAL")


def test_state_and_budget_agree_even_on_repaired_or_unrankable_trials():
    study = optuna.create_study()
    study.set_user_attr("n_trials", 7)
    study.set_user_attr("selection_metric", "mae")
    study.set_user_attr("interrupted_trial_numbers", [0])
    for i in range(3):
        trial = study.ask()
        if i != 2:
            trial.set_user_attr("validation", score(1.0))
        if i == 1:
            trial.set_user_attr("interrupted", True)
        study.tell(trial, 1.0)
    study.ask()
    study.enqueue_trial({})
    report = tuning.study_summary(study)
    assert report["trial_counts"] == {
        "INTERRUPTED": 2,
        "COMPLETE": 1,
        "RUNNING": 1,
        "WAITING": 1,
    }
    assert count_budgeted_trials(study) == 1 and report["remaining_trials"] == 6
    assert not report["ranking"]


@pytest.mark.parametrize(("early", "prune"), [(False, False), (True, False), (False, True)])
def test_prefect_retry_after_stop_and_tracking_failure(tmp_path, monkeypatch, early, prune):
    from unittest.mock import Mock

    prepare = Mock(wraps=tuning.prepare_model_c_data)
    monkeypatch.setattr(tuning, "prepare_model_c_data", prepare)
    monitor = Mock(wraps=tuning.build_monitor)
    monkeypatch.setattr(tuning, "build_monitor", monitor)
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    args = inputs(tmp_path)
    runtime = RuntimeStub(tmp_path / "runtime.sqlite3")
    attempts, seen = [], []
    sync = tuning_pipeline.TuningTracking.sync

    def inject(*args, **kwargs):
        # Model the lifecycle owned by #111 using the real task's run count.
        runtime.current = Key(
            execution_id=str(tuning_pipeline.flow_run.id),
            attempt=tuning_pipeline.task_run.run_count,
        )
        attempts.append(runtime.current)
        original = kwargs.pop("on_study_ready")

        def ready(study):
            runtime.ready(runtime.current, study.user_attrs["study_uuid"])
            original(study)

        return tuning.tune_model_c(
            *args,
            **kwargs,
            control=TuningControl(runtime, runtime.current),
            on_study_ready=ready,
        )

    def record(self, study, trial):
        seen.append(trial.number)
        if len(seen) == 1:
            request_stop(runtime, runtime.current)
        # Leave child creation to sync to simulate a lost callback.

    def fail_once(self, study, **kwargs):
        parent = sync(self, study, **kwargs)
        if len(attempts) == 1:
            raise OSError(errno.EIO, "retry after approval")
        return parent

    monkeypatch.setattr(tuning_pipeline, "tune_model_c", inject)
    monkeypatch.setattr(tuning_pipeline.TuningTracking, "record_trial", record)
    monkeypatch.setattr(tuning_pipeline.TuningTracking, "sync", fail_once)
    options = {
        "storage_dir": tmp_path / "studies",
        "study_name": "demo",
        "n_trials": 2,
        "tracking_dir": tmp_path / "tracking",
        "operator": Operator("tester", "tester"),
    }
    if early:
        options["tuning_options"] = {"early_stopping": {}}
    if prune:
        options["tuning_options"] = {"pruning": {}}
    with prefect_test_harness(server_startup_timeout=90):
        stopped = tuning_pipeline.run_tuning_flow(*args, **options)
        assert stopped["stop_acknowledged"] and stopped["status"] == "PARTIAL"
        assert prepare.call_count == 1
        assert monitor.call_count == int(early or prune)
        assert seen == [0] and attempts[1] == replace(attempts[0], attempt=2)
        client = tracking_client(options["tracking_dir"])
        parent = client.get_run(stopped["mlflow_run_id"])
        assert parent.info.status == "KILLED"
        resumed = tuning_pipeline.run_tuning_flow(*args, **options, resume=True)
    assert prepare.call_count == 2
    assert seen == [0, 1] and attempts[2].execution_id != attempts[0].execution_id
    assert resumed["mlflow_run_id"] == parent.info.run_id
    assert resumed["status"] == "COMPLETE" and not resumed.get("stop_acknowledged")
    runs = client.search_runs([parent.info.experiment_id])
    assert len(runs) == 3 and all(run.info.status == "FINISHED" for run in runs)
    assert monitor.call_count == 2 * int(early or prune)
    if early:
        assert parent.data.tags["moduta.early_stopping"] == "true"
        for run in runs:
            if run.info.run_id != parent.info.run_id:
                for key in ("executed_rounds_by_target", "best_rounds_by_target"):
                    assert run.data.metrics[f"{key}/{TARGETS[0]}"] == 1


@pytest.mark.parametrize("saved", [True, False])
def test_workflow_stop_precedes_selection_and_publication(tmp_path, monkeypatch, saved):
    from ai_backend.flows.training_pipeline import WorkflowRequest
    from ai_backend.flows.workflow_state import create_workflow

    drive = tmp_path / "drive"
    drive.mkdir()
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        tuning_trials=1,
        tuning_space={"ranges": {"rounds": [1, 2]}},
    )
    job = create_workflow(tmp_path / "jobs", req)
    if saved:
        job.update_step("tune", best_trial=0)
        monkeypatch.setattr(
            training_pipeline, "run_stage", lambda job, key, action: action()
        )
        monkeypatch.setattr(type(job), "stopping", lambda self: True)
    else:
        monkeypatch.setattr(
            tuning_pipeline,
            "run_tuning_flow",
            lambda *a, **kw: {"status": "COMPLETE", "stop_acknowledged": True},
        )
    for name in ("publish_study", "train_model_c", "checked_model", "trial_origin"):
        monkeypatch.setattr(
            training_pipeline, name, lambda *a, **kw: pytest.fail("follow-up")
        )
    with pytest.raises(WorkflowStopped):
        training_pipeline.tune_workflow_settings(job, req, {})
    if saved:
        with pytest.raises(WorkflowStopped):
            training_pipeline.train_workflow_model.fn(job, req, {})
    assert not (drive / "models").exists()


@pytest.mark.parametrize("phase", ["prepare", "pruned", "last_sync"])
def test_search_returns_only_valid_stops_and_preserves_mlflow_tags(
    tmp_path, monkeypatch, phase
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    datasets, selection, space = inputs(tmp_path)
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    monkeypatch.setattr(tuning_pipeline, "get_run_logger", Mock())
    monkeypatch.setattr(tuning_pipeline, "flow_run", SimpleNamespace(id="flow"))
    monkeypatch.setattr(tuning_pipeline, "task_run", SimpleNamespace(run_count=1))
    original_sync = tuning_pipeline.TuningTracking.sync

    def ready(self, study):
        runtime.ready(runtime.current, study.user_attrs["study_uuid"])

    def sync(self, study, **kwargs):
        if phase == "last_sync":
            request_stop(runtime, runtime.current)
        return original_sync(self, study, **kwargs)

    def prune(trial, *args):
        request_stop(runtime, runtime.current)
        trial.report(0.15, step=1)
        raise optuna.TrialPruned()

    monkeypatch.setattr(tuning_pipeline.TuningTracking, "start", ready)
    monkeypatch.setattr(tuning_pipeline.TuningTracking, "sync", sync)
    if phase == "prepare":
        request_stop(runtime, runtime.current)
    if phase == "pruned":
        monkeypatch.setattr(tuning, "_evaluate_trial", prune)

    def search():
        return tuning_pipeline.search_trials.fn(
            "demo",
            tmp_path / "studies",
            False,
            tmp_path / "tracking",
            Operator("tester", "tester"),
            {
                "dataset_dir": datasets,
                "selection": selection,
                "space": space.to_dict(),
                "n_trials": 1,
                "control": control,
            },
            execution_id=control.key.execution_id,
        )

    if phase == "pruned":
        with pytest.raises(tuning_pipeline.NoRankedTrials) as failure:
            search()
        report = failure.value.summary
        assert report["status"] == "FAILED" and not report["ranking"]
        client = tracking_client(tmp_path / "tracking")
        parent = client.get_run(report["mlflow_run_id"])
        assert parent.info.status == "FAILED"
        [child] = client.search_runs(
            [parent.info.experiment_id],
            f"tags.`mlflow.parentRunId` = '{parent.info.run_id}'",
        )
        assert child.info.status == "KILLED"
        assert child.data.tags["moduta.trial_state"] == "PRUNED"
        assert "moduta.interrupted" not in child.data.tags
    else:
        report = search()
        if phase == "prepare":
            assert report["status"] == "PARTIAL" and not report["trials"]
        else:
            assert report["status"] == "COMPLETE" and len(report["ranking"]) == 1
    assert report["stop_acknowledged"] and control.state.closed
    stored = load_local_study(tmp_path / "studies", "demo")
    assert "stop_acknowledged" not in tuning.study_summary(stored)


@pytest.mark.parametrize("failure", ["validation", "inputs", "progress"])
def test_preflight_error_seals_intake_before_runtime_finish(
    search, monkeypatch, failure
):
    runtime = RuntimeStub()
    key = runtime.current
    control = TuningControl(runtime, key)
    request_stop(runtime, key)

    def fail(*args):
        raise OSError("input lookup")

    if failure == "inputs":
        monkeypatch.setattr(tuning.TuningContext, "inputs", fail)
    with pytest.raises((ValueError, OSError), match="Trial 횟수|input lookup"):
        search(
            control=control,
            n_trials=0 if failure == "validation" else 2,
            progress=fail if failure == "progress" else None,
            on_stop_acknowledged=lambda: pytest.fail("masked a failure"),
        )
    assert control.state.closed
    with pytest.raises(ValueError):
        request_stop(runtime, key)


@pytest.mark.parametrize("mismatch", [{"region": "daejeon"}, {"study_id": "other"}])
def test_misrouted_control_never_creates_a_study(search, tmp_path, mismatch):
    runtime = RuntimeStub()
    runtime.current = Key(**mismatch)
    control = TuningControl(runtime, runtime.current)
    with pytest.raises(ValueError, match="실행 키"):
        search(control=control)
    assert not (tmp_path / "demo/study.sqlite3").exists()
    assert not control.state.closed  # does not own this control


def test_preflight_failure_is_preserved_if_control_cleanup_also_fails(
    search, monkeypatch
):
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)

    def fail(*args, **kwargs):
        runtime.rollback = True
        raise OSError("original failure")

    monkeypatch.setattr(tuning, "prepare_model_c_data", fail)
    with pytest.raises(OSError, match="original failure") as caught:
        search(control=control)
    assert "rollback" in str(caught.value.__notes__)


def test_stop_before_first_trial_allows_explicit_resume(search):
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    request_stop(runtime, runtime.current)
    first = search(
        control=control,
        n_trials=1,
        on_study_ready=lambda s: runtime.ready(
            runtime.current, s.user_attrs["study_uuid"]
        ),
    )
    before = tuning.study_summary(first)
    assert not before["trials"] and before["status"] == "PARTIAL"
    runtime.current = Key(execution_id="manual")
    after, state = controlled(search, runtime, n_trials=1, resume=True)
    assert not state.stop_acknowledged and after["status"] == "COMPLETE"
    assert before["study_uuid"] == after["study_uuid"]
    assert [t["number"] for t in after["trials"]] == [0]


def test_tracking_best_uses_the_same_full_validation_as_study_summary(tmp_path):
    from test_tuning_tracking import study_with_metadata

    study = study_with_metadata()
    study.set_user_attr("selection_metric", "mae")
    study.set_user_attr("n_trials", 5)
    tracker = tuning_pipeline.TuningTracking(tmp_path, Operator("tester", "tester"))
    tracker.start(study)
    for number in range(6):
        trial = study.ask()
        trial.set_user_attr("training_settings", {"rounds": 1})
        result = score(float(number))
        if number == 1:
            result["max_minutes"] = 30
        elif number == 2:
            result = score(0.25)  # does not agree with Optuna's objective value
        elif number == 3:
            result["overall"].pop(TARGETS[-1])
        elif number == 4:
            result["selection_unavailable_reason"] = "incomplete"
        trial.set_user_attr("validation", result)
        study.tell(trial, float(number))
    study.set_user_attr("interrupted_trial_numbers", [0])
    report = tuning.study_summary(study)
    assert report["ranking"] == [{"trial": 5, "score": 5.0}]
    assert report["trial_counts"] == {"INTERRUPTED": 1, "COMPLETE": 5}
    assert report["remaining_trials"] == 0
    parent_id = tracker.sync(study)
    parent = tracker.client.get_run(parent_id)
    assert parent.data.metrics["best_trial"] == 5
    assert parent.data.metrics["best_score"] == 5.0
    assert parent.data.metrics["trials/interrupted"] == 1
    [interrupted] = tracker.client.search_runs(
        [tracker.experiment], "tags.`moduta.trial_number` = '0'"
    )
    assert interrupted.info.status == "KILLED"
    assert "validation/score" not in interrupted.data.metrics


def test_unusable_complete_has_no_mlflow_winner(tmp_path):
    from test_tuning_tracking import study_with_metadata

    study = study_with_metadata()
    study.set_user_attr("n_trials", 1)
    trial = study.ask()
    trial.set_user_attr("training_settings", {"rounds": 2})
    study.tell(trial, 0.0)
    assert not tuning.study_summary(study)["ranking"]
    tracker = tuning_pipeline.TuningTracking(tmp_path, Operator("tester", "tester"))
    parent = tracker.sync(study, status="FAILED")
    assert "best_trial" not in tracker.client.get_run(parent).data.metrics


@pytest.mark.parametrize("phase", ["ready", "notify", "tracking"])
def test_confirmed_trial_and_first_failure_survive_control_errors(search, phase):
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)

    def ready(study):
        if phase == "ready":
            raise OSError("ready failed")
        runtime.ready(runtime.current, study.user_attrs["study_uuid"])

    def progress(message):
        if phase == "notify" and message.startswith("Trial 0 완료"):
            request_stop(runtime, runtime.current)
            raise OSError("notify failed")

    def record(study, trial):
        if phase == "tracking":
            runtime.rollback = True
            raise OSError("tracking failed")

    def synced(study, status):
        runtime.rollback = False
        assert status == "FAILED"
        assert len(study.trials) == int(phase != "ready")

    with pytest.raises(OSError, match=f"{phase} failed") as caught:
        search(
            n_trials=2,
            control=control,
            on_study_ready=ready,
            progress=progress,
            on_trial_end=record,
            on_study_exit=synced,
        )
    assert control.state.closed
    if phase == "notify":
        assert control.state.last_trial == 0 and control.state.stop_acknowledged
    else:
        assert caught.value.__notes__
