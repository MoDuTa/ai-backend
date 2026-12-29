"""Cooperative interruption on the standalone tuning path only."""

import errno
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier

import optuna
import pytest
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_tuning_control import Key, RuntimeStub
from test_tuning_stop import controlled, inputs, score

from ai_backend.flows import tuning_pipeline
from ai_backend.training import catboost_adapter, train_model_c, tuning_control
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.run_history import Operator, tracking_client
from ai_backend.training.tuning_control import (
    StopMode,
    TuningControl,
    TuningStopRequested,
    read_stop,
    request_stop,
)
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.training.tuning_storage import count_budgeted_trials, load_local_study


def interrupt(runtime):
    return request_stop(runtime, runtime.current, mode=StopMode.IMMEDIATE)


@pytest.fixture
def search(tmp_path):
    from functools import partial

    return partial(
        tuning.tune_model_c, *inputs(tmp_path), storage_dir=tmp_path, study_name="demo"
    )


@pytest.mark.parametrize("memory", [True, False])
def test_upgrade_legacy_request_without_replacing_rows(tmp_path, memory):
    runtime = RuntimeStub(None if memory else tmp_path / "runtime.sqlite3")
    key = runtime.current
    with runtime.transaction() as db:
        db.execute(tuning_control._SCHEMA)
        db.execute(
            "INSERT INTO stop_requests(region,study_id,execution_id,attempt,requested_at,requested_attempt) VALUES(?,?,?,?,?,?)",
            (key.region, key.study_id, key.execution_id, 1, 42, 1),
        )
    assert read_stop(runtime, key).mode == StopMode.AFTER_TRIAL
    control = TuningControl(runtime, key)
    first = interrupt(runtime)
    assert first.requested_at == 42 and first.immediate_at > 42
    assert first == request_stop(runtime, key) == interrupt(runtime)
    with pytest.raises(TuningStopRequested):
        control.check_stop(force=True)
    assert control.state.stop_acknowledged
    assert interrupt(runtime) == control.state
    control.close()
    with pytest.raises(ValueError):
        interrupt(runtime)
    runtime.current = replace(key, attempt=2)
    retry = TuningControl(runtime, runtime.current)
    with pytest.raises(ValueError):
        request_stop(runtime, key, mode=StopMode.IMMEDIATE)
    with pytest.raises(TuningStopRequested):
        retry.check_stop()
    retry.close()
    runtime.current = Key(execution_id="new")
    fresh = TuningControl(runtime, runtime.current)
    fresh.check_stop()
    assert fresh.state.requested_at is None


@pytest.mark.parametrize("close", [False, True])
def test_concurrent_modes_and_close_preserve_accepted_priority(tmp_path, close):
    path = tmp_path / "control.sqlite3"
    runtime = RuntimeStub(path)
    control = TuningControl(runtime, runtime.current)
    barrier = Barrier(3)

    def click(mode):
        barrier.wait(timeout=10)
        try:
            return request_stop(RuntimeStub(path), runtime.current, mode=mode)
        except ValueError:
            return None

    with ThreadPoolExecutor(2) as pool:
        after, now = [pool.submit(click, mode) for mode in StopMode]
        barrier.wait(timeout=10)
        if close:
            control.close()
        reserved, immediate = after.result(), now.result()
    state = read_stop(runtime, runtime.current)
    if not close:
        assert immediate and reserved
    assert (state.mode == StopMode.IMMEDIATE) == bool(immediate)
    assert state.closed == close
    if close:
        assert state.stop_acknowledged == bool(immediate or reserved)


def test_approval_freezes_mode_and_rejects_wrong_keys():
    runtime = RuntimeStub()
    key = runtime.current = Key(study_uuid="uuid")
    control = TuningControl(runtime, key)
    for change in ({"region": "daejeon"}, {"study_id": "wrong"}, {"study_uuid": "old"}):
        with pytest.raises(ValueError):
            request_stop(runtime, replace(key, **change), mode=StopMode.IMMEDIATE)
    request_stop(runtime, key)
    assert not control.boundary(1)
    with pytest.raises(ValueError):
        interrupt(runtime)
    assert read_stop(runtime, key).mode == StopMode.AFTER_TRIAL


def test_upgrade_requires_its_own_commit(tmp_path):
    class LostResponse(RuntimeStub):
        lost = False

        @contextmanager
        def transaction(self, *, write=True):
            with super().transaction(write=write) as db:
                yield db
            if write and self.lost:
                self.lost = False
                raise OSError("reply lost")

    runtime = LostResponse(tmp_path / "runtime.sqlite3")
    key = runtime.current
    TuningControl(runtime, key)
    first = request_stop(runtime, key)
    runtime.rollback = True
    with pytest.raises(OSError):
        interrupt(runtime)
    runtime.rollback = False
    with (
        RuntimeStub(runtime.path).transaction(),
        pytest.raises(sqlite3.OperationalError),
    ):
        interrupt(runtime)
    assert first == read_stop(runtime, key)
    runtime.lost = True
    accepted = interrupt(runtime)
    assert accepted.mode == StopMode.IMMEDIATE
    assert accepted.requested_at == first.requested_at
    assert read_stop(runtime, key) == accepted


def test_poll_rate_and_stop_latency(monkeypatch):
    from unittest.mock import Mock

    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(tuning_control, "monotonic", clock)
    poll = Mock(wraps=control._poll)
    monkeypatch.setattr(control, "_poll", poll)
    for i in range(1000):
        clock.return_value = i / 1000
        control.check_stop()
    assert poll.call_count == 2
    interrupt(runtime)
    clock.return_value = 1.0
    for _ in range(10):
        with pytest.raises(TuningStopRequested):
            control.check_stop()
    assert poll.call_count == 3


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "xgboost", "random_forest", "catboost"]
)
def test_native_training_interrupts_and_releases_writer(
    tmp_path, monkeypatch, algorithm
):
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    datasets, selection, _ = inputs(tmp_path)
    space = build_tuning_space(
        algorithm, ranges={}, fixed_settings={"rounds": 30, "num_threads": 1}
    )
    runtime = RuntimeStub(tmp_path / "runtime.sqlite3")
    iterations, events, progress = [], [], []
    tick = [0.0]
    monkeypatch.setattr(tuning_control, "monotonic", lambda: tick[0])
    name = f"fit_{algorithm}_regressor"
    original = getattr(train_model_c, name)
    original_fit = tuning.fit_model_c

    def fit(*args, **kwargs):
        kwargs["report"] = progress.append
        return original_fit(*args, **kwargs)

    def adapter(data, target, rounds, params, callback, **kwargs):
        def iteration(number):
            iterations.append(number)
            if len(iterations) == (2 if algorithm in {"lightgbm", "xgboost"} else 1):
                interrupt(runtime)
                tick[0] += 0.5
            callback(number)

        return original(data, target, rounds, params, iteration, **kwargs)

    def worker(folder, target, on_iteration, observe):
        def event(value):
            events.append(value)
            observe(value)

        run_worker(folder, target, on_iteration, event)
        assert not (folder / "model.cbm").exists() or iterations[-1] == 30

    run_worker = catboost_adapter._run_worker
    monkeypatch.setattr(catboost_adapter, "_run_worker", worker)
    monkeypatch.setattr(train_model_c, name, adapter)
    monkeypatch.setattr(tuning, "fit_model_c", fit)
    monkeypatch.setattr(tuning, "score_model_c", lambda *a, **kw: pytest.fail("scored"))

    def run(**kwargs):
        return tuning.tune_model_c(
            datasets,
            selection,
            space,
            storage_dir=tmp_path,
            study_name="demo",
            n_trials=1,
            **kwargs,
        )

    report, state = controlled(run, runtime)
    assert iterations and progress and state.stop_acknowledged
    if algorithm == "catboost":
        assert events[-1]["stage"] == "worker_exit" and events[-1]["exit_code"] == 0
    else:
        assert iterations == ([10] if algorithm == "random_forest" else [1, 2])
        if algorithm != "random_forest":
            assert any("1/30" in event.message for event in progress)
    assert state.last_trial == 0 and report["status"] == "PARTIAL"
    assert report["trial_counts"] == {"INTERRUPTED": 1}
    assert not report["ranking"] and report["remaining_trials"] == 1
    study = load_local_study(tmp_path, "demo")
    [trial] = study.trials
    assert trial.state == optuna.trial.TrialState.FAIL and trial.value is None
    assert trial.user_attrs["interrupted"] and "validation" not in trial.user_attrs
    assert count_budgeted_trials(study) == 0
    assert not list(scratch.iterdir())
    runtime.current = Key(execution_id="manual")
    request = TuningControl(runtime, runtime.current)
    request_stop(runtime, runtime.current)
    resumed = run(
        resume=True,
        control=request,
        on_study_ready=lambda s: runtime.ready(
            runtime.current, s.user_attrs["study_uuid"]
        ),
    )
    assert len(resumed.trials) == 1 and request.state.closed


@pytest.mark.parametrize(
    "phase",
    [
        "input",
        "ready",
        "objective",
        "target",
        "matrix",
        "between",
        "validation",
        "month",
        "final",
        "accepted",
        "recorded",
    ],
)
def test_immediate_boundaries(search, tmp_path, phase, monkeypatch):
    from ai_backend.training import model_c_metrics, target_data

    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    hits = []
    ended = []
    saved = []
    real_fit = train_model_c.fit_lightgbm_regressor
    real_score = tuning.score_model_c
    real_batch = target_data.fill_feature_batch
    real_month = model_c_metrics.score_flows
    real_check = control.check_stop

    def stop(point):
        if point == phase and not hits:
            hits.append(point)
            interrupt(runtime)

    def check(**kwargs):
        if kwargs.get("final"):
            stop("final")
        real_check(**kwargs)
        if kwargs.get("final"):
            stop("accepted")

    def ready(study):
        runtime.ready(runtime.current, study.user_attrs["study_uuid"])
        stop("ready")

    def progress(message):
        if message.endswith("입력 준비"):
            stop("input")
        if message.startswith("Trial 0 시작"):
            stop("objective")

    def fit(*args, **kwargs):
        stop("target")
        model = real_fit(*args, **kwargs)
        stop("between")
        return model

    def batch(*args):
        stop("matrix")
        return real_batch(*args)

    def validate(*args, **kwargs):
        stop("validation")
        return real_score(*args, **kwargs)

    def month(*args, **kwargs):
        stop("month")
        return real_month(*args, **kwargs)

    def recorded(study, trial):
        saved.append(trial.number)
        stop("recorded")

    monkeypatch.setattr(control, "check_stop", check)
    monkeypatch.setattr(train_model_c, "fit_lightgbm_regressor", fit)
    monkeypatch.setattr(target_data, "fill_feature_batch", batch)
    monkeypatch.setattr(tuning, "score_model_c", validate)
    monkeypatch.setattr(model_c_metrics, "score_flows", month)
    study = search(
        n_trials=1,
        control=control,
        progress=progress,
        on_study_ready=ready,
        on_trial_end=recorded,
        on_stop_acknowledged=lambda: ended.append(True),
    )
    assert hits == [phase] and ended == [True]
    assert control.state.closed and control.state.stop_acknowledged
    if phase == "input":
        assert study is None and not (tmp_path / "demo" / "study.sqlite3").exists()
        return
    report = tuning.study_summary(study)
    complete = phase in {"accepted", "recorded"}
    assert saved == ([] if phase == "ready" else [0])
    assert report["status"] == ("COMPLETE" if complete else "PARTIAL")
    assert report["remaining_trials"] == int(not complete)
    assert len(report["ranking"]) == int(complete)
    if saved:
        [trial] = report["trials"]
        assert trial["state"] == ("COMPLETE" if complete else "INTERRUPTED")
        assert ("validation" in trial) == complete


def test_interrupt_sixth_and_resume_without_losing_budget(search, monkeypatch):
    runtime = RuntimeStub()
    seen = []

    def evaluate(trial, data, space, metric, observer):
        seen.append(trial.number)
        trial.set_user_attr("training_settings", space.sample(trial))
        if trial.number == 5:
            interrupt(runtime)
            data.check_stop(force=True)
        value = 1.0 + trial.number
        trial.set_user_attr("validation", score(value))
        return value

    monkeypatch.setattr(tuning, "_evaluate_trial", evaluate)
    first, state = controlled(search, runtime, n_trials=20)
    assert state.stop_acknowledged and state.last_trial == 5
    assert first["trial_counts"] == {"COMPLETE": 5, "INTERRUPTED": 1}
    assert first["remaining_trials"] == 15 and len(first["ranking"]) == 5
    runtime.current = Key(execution_id="resume")
    after, state = controlled(search, runtime, resume=True, n_trials=20)
    assert not state.stop_acknowledged and seen[6:] == list(range(6, 21))
    assert after["remaining_trials"] == 0 and after["status"] == "COMPLETE"
    assert after["trial_counts"] == {"COMPLETE": 20, "INTERRUPTED": 1}
    assert after["trials"][:6] == first["trials"]
    assert after["ranking"][:5] == first["ranking"]
    assert 5 not in {t["trial"] for t in after["ranking"]}


def test_repeated_stop_and_resume_preserves_saved_study(search, tmp_path, monkeypatch):
    runtime = RuntimeStub()
    original = tuning._evaluate_trial

    def stop_trial(trial, data, *args):
        interrupt(runtime)
        data.check_stop(force=True)

    monkeypatch.setattr(tuning, "_evaluate_trial", stop_trial)
    for attempt in range(2):
        runtime.current = Key(execution_id=f"try-{attempt}")
        report, _ = controlled(search, runtime, resume=bool(attempt), n_trials=1)
        assert report["remaining_trials"] == 1 and not report["ranking"]
    runtime.current = Key(execution_id="preflight")
    control = TuningControl(runtime, runtime.current)
    interrupt(runtime)
    assert search(control=control, resume=True, n_trials=1) is None
    assert tuning.study_summary(load_local_study(tmp_path, "demo")) == report
    monkeypatch.setattr(tuning, "_evaluate_trial", original)
    runtime.current = Key(execution_id="finish")
    result, _ = controlled(search, runtime, resume=True, n_trials=1)
    assert result["trial_counts"] == {"INTERRUPTED": 2, "COMPLETE": 1}
    assert result["remaining_trials"] == 0 and result["ranking"][0]["trial"] == 2


def test_stop_does_not_mask_real_training_failure(search, monkeypatch):
    runtime = RuntimeStub()

    def fail(*a, **kw):
        interrupt(runtime)
        raise ValueError("invalid candidate")

    monkeypatch.setattr(tuning, "fit_model_c", fail)
    report, state = controlled(search, runtime, n_trials=1)
    assert state.stop_acknowledged and report["status"] == "FAILED"
    assert report["trial_counts"] == {"FAIL": 1}
    assert report["trials"][0]["error"] == "invalid candidate"


@pytest.mark.parametrize("sync_failure", [False, True])
def test_prefect_does_not_retry_user_stop_and_syncs_only_once(
    tmp_path, monkeypatch, sync_failure
):
    args = inputs(tmp_path)
    runtime = tuning.TuningRuntime(tmp_path / "studies", "demo", region="seoul")
    attempts, started = [], []
    sync = tuning_pipeline.TuningTracking.sync
    evaluate = tuning._evaluate_trial

    def stop_trial(trial, data, *args):
        started.append(trial.number)
        if trial.number == 0:
            request_stop(runtime, runtime.active(), mode=StopMode.IMMEDIATE)
            data.check_stop(force=True)
        return evaluate(trial, data, *args)

    def synchronize(self, study, **kwargs):
        attempts.append(runtime.active())
        parent = sync(self, study, **kwargs)
        if sync_failure and len(attempts) == 1:
            raise OSError(errno.EIO, "sync failed")
        return parent

    monkeypatch.setattr(tuning_pipeline.TuningTracking, "sync", synchronize)
    monkeypatch.setattr(tuning, "_evaluate_trial", stop_trial)
    options = {
        "storage_dir": tmp_path / "studies",
        "study_name": "demo",
        "n_trials": 1,
        "tracking_dir": tmp_path / "tracking",
        "operator": Operator("tester", "tester"),
    }
    with prefect_test_harness(server_startup_timeout=90):
        stopped = tuning_pipeline.run_tuning_flow(*args, **options)
        assert started == [0] and len(attempts) == 1 + int(sync_failure)
        assert stopped["stop_acknowledged"] and stopped["status"] == "PARTIAL"
        assert [key.attempt for key in attempts] == list(range(1, len(attempts) + 1))
        assert len({key.execution_id for key in attempts}) == 1
        assert runtime.active() is None
        event, timings = runtime.read_snapshot(stopped["study_uuid"])
        assert event.status == "PARTIAL" and event.succeeded == 0
        assert timings["trials"][0]["state"] == "INTERRUPTED"
        state = read_stop(runtime, event.key)
        assert state.closed and state.stop_acknowledged and state.acknowledged_attempt == 1
        assert not stopped["ranking"] and stopped["remaining_trials"] == 1
        client = tracking_client(options["tracking_dir"])
        parent = client.get_run(stopped["mlflow_run_id"])
        assert parent.info.status == "KILLED"
        resumed = tuning_pipeline.run_tuning_flow(*args, **options, resume=True)
    assert started == [0, 1] and resumed["mlflow_run_id"] == parent.info.run_id
    assert attempts[-1].execution_id != attempts[0].execution_id
    assert not read_stop(runtime, attempts[-1]).stop_acknowledged
    runs = client.search_runs([parent.info.experiment_id])
    assert len(runs) == 3
    [child] = [run for run in runs if run.info.status == "KILLED"]
    assert child.data.tags["moduta.interrupted"] == "true"
    assert not any(k.startswith("validation/") for k in child.data.metrics)
    assert resumed["status"] == "COMPLETE" and resumed["ranking"][0]["trial"] == 1


@pytest.mark.parametrize("resume", [False, True])
def test_search_cancelled_preparation_never_invents_a_study(
    tmp_path, monkeypatch, resume
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    datasets, selection, space = inputs(tmp_path)
    if resume:
        original = tuning.tune_model_c(
            datasets,
            selection,
            space,
            n_trials=2,
            storage_dir=tmp_path,
            study_name="demo",
            stop_requested=lambda: True,
        )
        before = tuning.study_summary(original)
    monkeypatch.setattr(tuning_pipeline, "get_run_logger", Mock())
    monkeypatch.setattr(tuning_pipeline, "flow_run", SimpleNamespace(id="flow"))
    monkeypatch.setattr(tuning_pipeline, "task_run", SimpleNamespace(run_count=1))
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)
    interrupt(runtime)
    report = tuning_pipeline.search_trials.fn(
        "demo",
        tmp_path,
        resume,
        None,
        Operator("tester", "tester"),
        {
            "dataset_dir": datasets,
            "selection": selection,
            "space": space.to_dict(),
            "n_trials": 2,
            "control": control,
        },
        execution_id=control.key.execution_id,
    )
    assert report.pop("stop_acknowledged") and control.state.closed
    if resume:
        assert report == before
    else:
        assert report == {"status": "STOPPED", "study_id": "demo"}
        with pytest.raises(FileNotFoundError):
            load_local_study(tmp_path, "demo")


def test_no_request_keeps_model_outputs_and_settings(search):
    runtime = RuntimeStub()
    base = tuning.study_summary(search(study_name="reference", n_trials=1))
    result, state = controlled(search, runtime, n_trials=1)
    assert state.closed and not state.stop_acknowledged
    assert base["ranking"] == result["ranking"]
    for key in ("training_settings", "validation", "params"):
        assert base["trials"][0][key] == result["trials"][0][key]
    assert (
        not {"mode", "check_stop", "immediate_at", "stop_acknowledged"} & result.keys()
    )


def test_failed_control_read_never_becomes_an_invalid_candidate(search, monkeypatch):
    runtime = RuntimeStub()
    control = TuningControl(runtime, runtime.current)

    def ready(study):
        runtime.ready(runtime.current, study.user_attrs["study_uuid"])

    def fail(data, *args, **kwargs):
        original = runtime.current
        runtime.current = replace(original, execution_id="other")
        try:
            data.check_stop(force=True)
        finally:
            runtime.current = original

    monkeypatch.setattr(tuning, "fit_model_c", fail)
    with pytest.raises(RuntimeError, match="활성 로컬"):
        search(control=control, on_study_ready=ready, n_trials=2)
    assert control.state.closed and not control.state.stop_acknowledged


@pytest.mark.parametrize("minutes", [30, 120])
def test_seoul_stops_before_last_target_and_restarts_entire_trial(
    tmp_path, monkeypatch, minutes
):
    from datetime import datetime

    from test_prediction_horizons import make_month

    from ai_backend.training.prediction_horizons import PredictionHorizon

    horizon = PredictionHorizon(minutes)
    datasets = horizon.dataset_root(tmp_path / "sets")
    for month, day in ((1, 31), (2, 29)):
        make_month(datasets, datetime(2024, month, day, 21), horizon.targets)
    options = {
        "dataset_dir": datasets,
        "selection": train_model_c.Selection(
            "features-base", ("2024-01",), "2024-02", "2024-02", minutes
        ),
        "space": build_tuning_space(
            "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
        "study_name": "demo",
        "storage_dir": tmp_path,
        "n_trials": 1,
    }
    runtime = RuntimeStub()
    original = train_model_c.fit_lightgbm_regressor
    fitted = []

    def fit(data, target, *args):
        model = original(data, target, *args)
        fitted.append(target)
        if len(fitted) == horizon.model_count - 1:
            interrupt(runtime)
        return model

    monkeypatch.setattr(train_model_c, "fit_lightgbm_regressor", fit)
    stopped, _ = controlled(tuning.tune_model_c, runtime, **options)
    assert tuple(fitted) == horizon.targets[:-1] and not stopped["ranking"]
    runtime.current = Key(execution_id="new")
    result, _ = controlled(tuning.tune_model_c, runtime, resume=True, **options)
    assert tuple(fitted[-horizon.model_count :]) == horizon.targets
    assert result["trial_counts"] == {"COMPLETE": 1, "INTERRUPTED": 1}
    assert result["max_minutes"] == minutes and result["ranking"][0]["trial"] == 1


def test_daejeon_immediate_with_same_local_study_name(monthly, tmp_path):
    options = {
        "dataset_dir": monthly.datasets,
        "region": "daejeon",
        "selection": train_model_c.Selection(
            "features-base", ("2025-06",), "2025-07", "2025-07"
        ),
        "space": build_tuning_space(
            "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
        "study_name": "demo",
        "storage_dir": tmp_path / "studies",
        "n_trials": 1,
    }
    runtime = RuntimeStub()
    runtime.current = Key(region="daejeon")

    def progress(message):
        if message.startswith("Trial 0 시작"):
            interrupt(runtime)

    stopped, _ = controlled(tuning.tune_model_c, runtime, progress=progress, **options)
    assert stopped["trial_counts"] == {"INTERRUPTED": 1}
    with pytest.raises(FileNotFoundError):
        load_local_study(options["storage_dir"], "demo")
    runtime.current = Key(region="daejeon", execution_id="manual")
    resumed, _ = controlled(tuning.tune_model_c, runtime, resume=True, **options)
    assert resumed["status"] == "COMPLETE" and resumed["region"] == "daejeon"
    assert resumed["ranking"][0]["trial"] == 1


@pytest.mark.parametrize("phase", ["prepare", "ready", "final"])
def test_local_runtime_accepts_stop_until_final_tracking_sync(search, tmp_path, phase):
    runtime = tuning.TuningRuntime(tmp_path, "demo", region="seoul")
    events, requests, acknowledgements = [], [], []

    def stop(point):
        if phase != point or requests:
            return
        key = runtime.active()
        assert key is not None and (key.study_uuid is None) == (phase == "prepare")
        mode = StopMode.IMMEDIATE if phase == "prepare" else StopMode.AFTER_TRIAL
        request_stop(runtime, key, mode=mode)
        requests.append(key)

    def progress(message):
        if "입력 준비" in message:
            stop("prepare")

    study = search(
        n_trials=1,
        progress=progress,
        on_progress=events.append,
        on_study_ready=lambda _: stop("ready"),
        on_study_exit=lambda *_: stop("final"),
        on_stop_acknowledged=lambda: acknowledgements.append(True),
    )
    assert acknowledgements == [True] and len(requests) == 1
    assert runtime.active() is None and events[-1] == runtime.read()
    terminal = events[-1]
    assert terminal.key == requests[0] and terminal.stage == "done"
    state = read_stop(runtime, terminal.key)
    assert state.closed and state.stop_acknowledged
    with pytest.raises(ValueError):
        request_stop(runtime, terminal.key)
    if phase == "prepare":
        assert study is None and terminal.status == "STOPPED"
        assert not (tmp_path / "demo" / "study.sqlite3").exists()
    else:
        assert terminal.status == ("PARTIAL" if phase == "ready" else "COMPLETE")
        assert len(study.trials) == int(phase == "final")
