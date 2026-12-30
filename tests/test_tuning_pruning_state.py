"""#111·#112의 기존 계측·중지·예산 계약과 독립 Pruning 콜백을 함께 검증한다."""

import optuna
import pytest
from optuna.trial import TrialState
from test_tuning_pruning import (
    HORIZON,
    FixedMonitor,
    new_study,
    reference,
    run_models,
    validated,
)

from ai_backend.training.run_history import Operator
from ai_backend.training.tune_model_c import study_summary
from ai_backend.training.tuning_control import (
    StopMode,
    TuningControl,
    TuningStopRequested,
    request_stop,
)
from ai_backend.training.tuning_observer import TuningObserver
from ai_backend.training.tuning_progress import Execution, TuningRuntime
from ai_backend.training.tuning_pruning import PruningSpec, make_pruner
from ai_backend.training.tuning_storage import (
    consumed_trials,
    count_budgeted_trials,
    rank_trial_records,
    trial_states,
)
from ai_backend.training.tuning_tracking import TuningTracking


@pytest.mark.parametrize(
    "phase, expected, scored",
    [
        ("before", "INTERRUPTED", 0),
        ("score", "INTERRUPTED", 2),
        ("final", "INTERRUPTED", 2),
        ("approved", "PRUNED", 2),
        ("committed", "PRUNED", 2),
        ("scheduled", "PRUNED", 2),
        ("error", "FAIL", 2),
    ],
)
def test_stop_at_scoring_and_commit_boundaries(tmp_path, phase, expected, scored):
    study = new_study()
    for value in [2, 3, 4]:
        reference(study, [value])
    runtime = TuningRuntime(tmp_path, study.study_name, region="seoul")
    key = Execution("seoul", study.study_name)
    runtime.register(key)
    control = TuningControl(runtime, key)
    active = runtime.ready(key, "id")
    control.bind(study.study_name, "id")
    assert control.boundary(2)
    finished = []

    def stop(mode=StopMode.IMMEDIATE):
        request_stop(runtime, active, mode=mode)

    class Monitor(FixedMonitor):
        def score(self, target, predictions):
            value = super().score(target, predictions)
            if len(self.scores) == 2 and phase in {"score", "error"}:
                stop()
                if phase == "error":
                    raise ValueError("invalid predictions")
            return value

    monitor = Monitor()

    def check(*, force=False, final=False):
        assert force != final
        if final and phase == "final":
            stop()
        control.check_stop(force=force, final=final)
        if final and phase == "approved":
            stop()

    def objective(trial):
        assert trial.number == 3
        if phase == "before":
            stop()
        if phase == "scheduled":
            stop(StopMode.AFTER_TRIAL)
        try:
            return run_models(trial, [5] * 6, monitor=monitor, check_stop=check)
        except TuningStopRequested:
            # 독립 Study에서도 #112 objective와 동일한 논리 상태를 넘긴다.
            assert control.state.stop_acknowledged
            trial.set_user_attr("interrupted", True)
            raise
        except ValueError as exc:
            assert str(exc) == "invalid predictions"
            raise

    def end(current, trial):
        finished.append(trial.number)
        if phase == "committed":
            assert current.trials[-1].state == TrialState.PRUNED
            stop()
        if not control.boundary(trial.number):
            current.stop()

    study.optimize(
        objective,
        n_trials=2,
        n_jobs=1,
        callbacks=[end],
        catch=(TuningStopRequested, ValueError),
    )
    control.close()
    assert control.state.closed and control.state.stop_acknowledged
    assert control.state.last_trial == 3 and finished == [3]
    assert runtime.finish(active)
    assert len(monitor.scores) == scored
    summary = study_summary(study)
    result = summary["trials"][-1]
    assert result["state"] == expected
    assert ("pruning_steps" in result) == (expected == "PRUNED")
    if expected == "INTERRUPTED":
        assert study.trials[-1].state == TrialState.FAIL
        assert study.trials[-1].intermediate_values == (
            {1: 5} if phase == "final" else {}
        )
    assert count_budgeted_trials(study) == (3 if expected == "INTERRUPTED" else 4)
    assert len(summary["ranking"]) == 3


def test_mixed_budget_resume_and_full_validation_only(tmp_path):
    storage = f"sqlite:///{(tmp_path / 'mixed.db').as_posix()}"
    study = new_study(storage=storage)
    for _ in range(5):
        reference(study, [1, 2, 3], score=10)
    study.tell(study.ask(), state=TrialState.FAIL)
    study.optimize(lambda t: run_models(t, [2] * 6), n_trials=3)
    interrupted = study.ask()
    interrupted.set_user_attr("interrupted", True)
    study.tell(interrupted, state=TrialState.FAIL)
    stale = study.ask()
    study.set_user_attr("interrupted_trial_numbers", [stale.number])
    study.tell(stale, state=TrialState.FAIL)
    resumed = optuna.load_study(
        study_name="demo", storage=storage, pruner=make_pruner(PruningSpec())
    )
    summary = study_summary(resumed)
    assert summary["trial_counts"] == {
        "COMPLETE": 5,
        "FAIL": 1,
        "PRUNED": 3,
        "INTERRUPTED": 2,
    }
    assert len(summary["trials"]) == 11
    states = trial_states(resumed.trials, resumed.user_attrs)
    assert consumed_trials(states) == count_budgeted_trials(resumed) == 9
    assert summary["remaining_trials"] == 11
    assert resumed.trials[6].value == 2
    assert rank_trial_records(summary["trials"], summary) == [(i, 10) for i in range(5)]
    resumed.optimize(validated, n_trials=summary["remaining_trials"], n_jobs=1)
    assert len(resumed.trials) == 22
    assert count_budgeted_trials(resumed) == 20
    assert study_summary(resumed)["remaining_trials"] == 0


def test_no_full_validation_no_winner():
    study = new_study()
    study.tell(study.ask(), state=TrialState.FAIL)
    trial = study.ask()
    trial.report(0, step=1)
    study.tell(trial, state=TrialState.PRUNED)
    assert study_summary(study)["ranking"] == []
    study.tell(study.ask(), 0)
    invalid = study.ask()
    validated(invalid, 1)
    study.tell(invalid, 0)
    assert study_summary(study)["ranking"] == []


def test_pruned_timing_is_recorded_but_not_used_for_eta(tmp_path):
    study = new_study()
    for _ in range(3):
        reference(study, [1])
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    observer = TuningObserver(
        runtime, Execution("seoul", "demo"), 20, HORIZON.targets, (1, 10)
    )
    with observer.observe():
        observer.ready("id", study_summary(study))
        observer.begin(3)
        observer.candidate(10)
        observer.stage("fit", HORIZON.targets[0])
        study.optimize(lambda t: run_models(t, [2] * 6), n_trials=1)
        observer.recorded()
        observer.confirmed(study_summary(study), "PRUNED")
        assert observer.event.processed == 4 and observer.event.succeeded == 3
        assert not observer.history
        observer.status = "PARTIAL"
    row = runtime.timings("id")["trials"][3]
    assert row["state"] == "PRUNED" and row["seconds"]["fit"] > 0


def test_mlflow_resync_keeps_single_pruned_child_without_final_metric(tmp_path):
    study = new_study()
    for _ in range(3):
        reference(study, [1])
    study.optimize(lambda t: run_models(t, [2] * 6), n_trials=1)
    study.set_user_attr("status", "PARTIAL")
    operator = Operator("tester", "Tester")
    first = TuningTracking(tmp_path, operator)
    first.start(study)
    parent = first.sync(study, status="KILLED")
    assert parent
    resumed = TuningTracking(tmp_path, operator)
    resumed.start(study)
    assert resumed.sync(study, status="KILLED") == parent
    client = resumed.client
    assert client.get_run(parent).info.status == "KILLED"
    children = client.search_runs(
        [resumed.experiment], f"tags.`mlflow.parentRunId` = '{parent}'"
    )
    assert len(children) == 4
    [pruned] = [
        run for run in children if run.data.tags["moduta.trial_state"] == "PRUNED"
    ]
    assert pruned.info.status == "KILLED"
    assert "moduta.interrupted" not in pruned.data.tags
    assert pruned.data.tags["moduta.pruning_reason"] == "above_same_step_median"
    assert pruned.data.metrics["pruning/reference_count"] == 3
    assert pruned.data.metrics["pruning/skipped_targets"] == 4
    assert "validation/score" not in pruned.data.metrics
    assert client.get_run(parent).data.metrics["best_score"] == 10
