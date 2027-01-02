import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict, replace
from threading import Event

import pytest

from ai_backend.training import tuning_storage
from ai_backend.training.tuning_progress import Execution, TuningProgress, TuningRuntime


def snapshot(key, seq=1):
    return TuningProgress(
        **asdict(key),
        seq=seq,
        stage="prepare",
        total=5,
        model_count=6,
        remaining=5,
        updated_at_utc="2026-12-29T04:20:00+00:00",
    )


@pytest.mark.parametrize("memory", [True, False])
def test_execution_fencing_and_control_transaction(tmp_path, memory):
    runtime = TuningRuntime(None if memory else tmp_path, "demo", region="daejeon")
    key = Execution("daejeon", "demo")
    assert runtime.active() is runtime.read() is None
    runtime.register(key)
    with runtime.transaction() as db:
        assert runtime.active(db) == key
        db.execute("CREATE TABLE control(execution_id TEXT PRIMARY KEY, value INTEGER)")
        db.execute("INSERT INTO control VALUES(?,42)", (key.execution_id,))
    with pytest.raises(RuntimeError), runtime.transaction() as db:
        db.execute("UPDATE control SET value=0")
        raise RuntimeError
    assert runtime.save(snapshot(key))
    ready = runtime.ready(key, "persistent")
    assert not runtime.save(snapshot(key, 2))
    assert runtime.save(snapshot(ready, 3))
    assert not runtime.save(snapshot(ready, 2))
    assert not runtime.save(snapshot(ready, 3))
    retry = replace(key, attempt=2)
    runtime.register(retry)
    assert not runtime.finish(ready)
    assert not runtime.save(snapshot(ready, 4))
    assert runtime.save(snapshot(retry))
    assert runtime.read() == snapshot(retry)
    with runtime.transaction(write=False) as db:
        assert db.execute("SELECT value FROM control").fetchone()[0] == 42
    assert runtime.save(replace(snapshot(retry, 2), stage="error", status="FAILED"))
    assert runtime.active() is None
    resumed = Execution("daejeon", "demo")
    runtime.register(resumed)
    assert not runtime.save(snapshot(retry, 9))
    with pytest.raises(ValueError):
        runtime.register(replace(key, attempt=3))
    assert runtime.finish(resumed)


def locked_observer(tmp_path, monkeypatch, region):
    from ai_backend.training.training_telemetry import TrainingTelemetry
    from ai_backend.training.tuning_observer import TuningObserver

    monkeypatch.setattr(TrainingTelemetry, "_watch", lambda _: None)
    runtime = TuningRuntime(tmp_path, "demo", region=region)
    return TuningObserver(
        runtime, Execution(region, "demo"), 2, ("rental_0_30",), (5, 5)
    )


def record_trial(observer, number):
    observer.begin(number)
    observer.candidate(5)
    observer.stage("fit", "rental_0_30")
    observer.stage("record")
    observer.recorded()


@pytest.mark.parametrize("replace_owner", [False, True])
def test_ready_retries_blocked_commit_with_fresh_ownership(
    tmp_path, monkeypatch, replace_owner
):
    from ai_backend.training import tuning_progress

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    retry = replace(key, attempt=2)
    with closing(sqlite3.connect(runtime.path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM attempts").fetchall()
        waits = []

        def unlock(delay):
            waits.append(delay)
            reader.rollback()
            assert runtime.active() == key
            if replace_owner:
                runtime.register(retry)

        monkeypatch.setattr(tuning_progress, "sleep", unlock)
        if replace_owner:
            with pytest.raises(ValueError, match="활성 튜닝 실행"):
                runtime.ready(key, "uuid")
            assert runtime.active() == retry
        else:
            bound = runtime.ready(key, "uuid")
            assert runtime.active() == bound == replace(key, study_uuid="uuid")
        assert len(waits) == 1


def test_ready_limits_retries_to_busy_errors(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from ai_backend.training import tuning_progress

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    monkeypatch.setattr(tuning_progress, "sleep", lambda _: None)
    for code, expected in ((sqlite3.SQLITE_LOCKED, 3), (sqlite3.SQLITE_READONLY, 1)):
        error = sqlite3.OperationalError("failure")
        error.sqlite_errorcode = code
        transaction = Mock(side_effect=error)
        monkeypatch.setattr(runtime, "transaction", transaction)
        with pytest.raises(sqlite3.OperationalError):
            runtime.ready(key, "uuid")
        assert transaction.call_count == expected


def test_locked_confirmation_survives_next_trial(tmp_path, monkeypatch):
    observer = locked_observer(tmp_path, monkeypatch, "daejeon")
    with observer.observe():
        observer.ready(
            "uuid", {"remaining_trials": 2, "trial_counts": {}, "trials": []}
        )
        record_trial(observer, 4)
        with closing(sqlite3.connect(observer.runtime.path)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            observer.confirmed(
                {"remaining_trials": 1, "trial_counts": {"COMPLETE": 1}}, "COMPLETE"
            )
        record_trial(observer, 7)
        observer.confirmed(
            {"remaining_trials": 0, "trial_counts": {"COMPLETE": 1, "FAIL": 1}}, "FAIL"
        )
        observer.status = "PARTIAL"

    reader = TuningRuntime(tmp_path, "demo", region="daejeon")
    trials = reader.timings("uuid")["trials"]
    assert {number: row["state"] for number, row in trials.items()} == {
        4: "COMPLETE",
        7: "FAIL",
    }
    assert reader.read().status == "PARTIAL"
    assert reader.active() is None


@pytest.mark.parametrize("fail", [False, True])
def test_locked_exit_releases_owner_and_preserves_result(tmp_path, monkeypatch, fail):
    observer = locked_observer(tmp_path, monkeypatch, "seoul")
    reader = TuningRuntime(tmp_path, "demo", region="seoul")
    with ExitStack() as stack:
        with (
            pytest.raises(RuntimeError, match="training failed")
            if fail
            else nullcontext(),
            observer.observe(),
        ):
            observer.ready(
                "uuid", {"remaining_trials": 2, "trial_counts": {}, "trials": []}
            )
            record_trial(observer, 3)
            writer = stack.enter_context(
                closing(sqlite3.connect(observer.runtime.path))
            )
            writer.execute("BEGIN IMMEDIATE")
            observer.confirmed(
                {"remaining_trials": 1, "trial_counts": {"COMPLETE": 1}}, "COMPLETE"
            )
            if fail:
                raise RuntimeError("training failed")
            observer.status = "PARTIAL"
        assert reader.active() is None
        assert reader.read().status == ("FAILED" if fail else "PARTIAL")
        assert reader.timings("uuid")["trials"][3]["state"] == "COMPLETE"

    assert reader.active() is None
    with pytest.raises(RuntimeError), reader.transaction() as db:
        assert db.execute("SELECT active FROM attempts").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM trial_timings").fetchone()[0] == 1
        assert reader.active(db) is None
        raise RuntimeError
    assert reader.read().status == ("FAILED" if fail else "PARTIAL")
    resumed = Execution("seoul", "demo")
    reader.register(resumed)
    assert reader.active() == resumed
    assert not reader.save(replace(observer.event, seq=999))
    with reader.transaction(write=False) as db:
        assert db.execute("SELECT count(*) FROM trial_timings").fetchone()[0] == 1
        assert db.execute("SELECT active FROM attempts ORDER BY id").fetchone()[0] == 0
    assert len(reader.timings("uuid")["attempts"]) == 1
    assert reader.timings("uuid")["trials"][3]["state"] == "COMPLETE"
    assert reader.timings("other")["trials"] == {}


def test_exclusive_lock_during_prepare_recovers_before_next_run(tmp_path):
    runtime = TuningRuntime(tmp_path, "demo", region="daejeon")
    first = Execution("daejeon", "demo")
    runtime.register(first)
    assert runtime.save(snapshot(first))
    terminal = replace(snapshot(first, 2), stage="error", status="INTERRUPTED")
    with closing(sqlite3.connect(runtime.path)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        assert runtime.save(terminal)
    reader = TuningRuntime(tmp_path, "demo", region="daejeon")
    assert reader.active() is None
    assert reader.read() == terminal
    resumed = Execution("daejeon", "demo")
    reader.register(resumed)
    assert reader.active() == resumed
    assert reader.read() is None
    assert not list((runtime.path.parent / "runtime-pending").glob("*.json"))


def test_corrupt_checkpoint_does_not_block_replay_or_next_attempt(tmp_path, caplog):
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    bound = runtime.ready(key, "uuid")
    trial = {"seconds": {"fit": 1}}
    good = replace(snapshot(bound, 3), trial_number=0)
    runtime._defer(good, None, trial)
    pending = runtime.path.parent / "runtime-pending"
    broken = pending / "progress-000-a.json"
    broken.write_text("{", encoding="utf8")
    missing = pending / "progress-000-b.json"
    missing.write_text("[{}, null, null]", encoding="utf8")
    (pending / "progress-000-c.json").write_text(
        json.dumps([{**asdict(good), "seq": "bad"}, None, trial]), encoding="utf8"
    )
    runtime._defer(replace(good, seq=4), [], None)

    # A dashboard read must never move or delete files.
    event, timings = runtime.read_snapshot("uuid")
    assert event == good and timings["trials"] == {0: trial}
    assert len(runtime._files()) == 5
    with pytest.raises(RuntimeError), runtime.transaction():
        raise RuntimeError("rollback")
    assert len(runtime._files()) == 5
    runtime.register(replace(key, attempt=2))
    assert runtime.timings("uuid")["trials"] == {0: trial}
    assert not runtime._files()
    assert len(list(pending.glob("*.invalid"))) == 4
    assert "Trial" in caplog.text and "격리" in caplog.text


def test_locked_commit_replays_once_and_ignores_late_attempt(tmp_path):
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    first = Execution("seoul", "demo")
    runtime.register(first)
    assert runtime.save(snapshot(first))
    with runtime.transaction() as db:
        db.execute("CREATE TABLE control(value INTEGER)")
        db.execute("INSERT INTO control VALUES(42)")
    terminal = replace(snapshot(first, 2), stage="done", status="COMPLETE")
    with closing(sqlite3.connect(runtime.path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM attempts").fetchall()
        # BEGIN IMMEDIATE succeeds, but COMMIT cannot acquire the exclusive lock.
        assert runtime.save(terminal)
        assert runtime.read() == terminal
    retry = replace(first, attempt=2)
    runtime.register(retry)
    assert runtime.save(snapshot(retry))
    with closing(sqlite3.connect(runtime.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert not runtime.save(replace(terminal, seq=999))
    assert runtime.active() == retry
    assert runtime.read() == snapshot(retry)
    with runtime.transaction() as db:
        assert db.execute("SELECT value FROM control").fetchone()[0] == 42
        assert db.execute("SELECT seq FROM attempts WHERE attempt=1").fetchone()[0] == 2


def test_stale_owner_and_new_reader(tmp_path):
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    runtime.save(snapshot(key))
    reader = TuningRuntime(tmp_path, "demo", region="seoul")
    assert reader.read() == snapshot(key)
    with runtime.transaction() as db:
        db.execute("UPDATE attempts SET created=0")
    assert reader.active() is None
    assert reader.read().status == "INTERRUPTED"
    runtime.register(Execution("seoul", "demo"))
    assert not runtime.finish(key)


def test_progress_during_atomic_study_initialization(tmp_path, monkeypatch):
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    entered, release = Event(), Event()
    configure = tuning_storage._configure

    def pause(*args, **kwargs):
        configure(*args, **kwargs)
        entered.set()
        assert release.wait(15)

    monkeypatch.setattr(tuning_storage, "_configure", pause)

    def initialize():
        with tuning_storage.open_tuning_study(
            tmp_path, "demo", False, {"sampler": "random", "seed": 42}
        ) as study:
            return study.user_attrs["study_uuid"]

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(initialize)
        try:
            assert entered.wait(15)
            assert runtime.save(snapshot(key))
            assert runtime.read() == snapshot(key)
            assert not tuning_storage.local_study_database(tmp_path, "demo").exists()
        finally:
            release.set()
        runtime.ready(key, future.result())
    assert (
        runtime.active().study_uuid
        == tuning_storage.load_local_study(tmp_path, "demo").user_attrs["study_uuid"]
    )


def test_exclusive_timings_and_throttled_ticks(monkeypatch):
    from ai_backend.training.train_model_c import Progress
    from ai_backend.training.training_telemetry import TrainingTelemetry
    from ai_backend.training.tuning_observer import TuningObserver

    monkeypatch.setattr(TrainingTelemetry, "_watch", lambda _: None)
    runtime = TuningRuntime(None, "demo", region="seoul")
    emitted, stored = [], []
    save = runtime.save

    def capture(event, **kwargs):
        stored.append(event)
        return save(event, **kwargs)

    monkeypatch.setattr(runtime, "save", capture)
    now = 0
    observer = TuningObserver(
        runtime,
        Execution("seoul", "demo"),
        2,
        ("rental_0_30",),
        (1, 1000),
        emitted.append,
        clock=lambda: now,
    )
    with observer.observe():
        now = 2
        observer.ready(
            "uuid", {"trial_counts": {}, "remaining_trials": 2, "trials": []}
        )
        observer.begin(4)
        observer.candidate(1000)
        observer.stage("matrix", "rental_0_30")
        now = 5
        observer.stage("fit", "rental_0_30")
        for i in range(1, 1001):
            now = 5 + i / 100
            observer.iteration(Progress("fit", "", iteration=i))
        assert [e.iteration for e in emitted if e.iteration] == list(
            range(100, 1001, 100)
        )
        assert [e.iteration for e in stored if e.iteration] == [500, 1000]
        assert stored[-1].trial_number == 4 and stored[-1].ordinal == 1
        observer.stage("monitor", "rental_0_30")
        now += 2
        observer.stage("fit", "rental_0_30")
        now += 1
        observer.stage("validate")
        observer.validation("2024-02")
        assert runtime.read().validation_month == "2024-02"
        now += 4
        observer.stage("record")
        now += 1
        observer.recorded()
        with observer.tracking():
            now += 3
        observer.confirmed(
            {"trial_counts": {"COMPLETE": 1}, "remaining_trials": 1}, "COMPLETE"
        )
        observer.status = "PARTIAL"
    assert stored[-1].stage == "done" and runtime.active() is None
    assert observer.seconds == {
        "prepare": 2,
        "matrix": 3,
        "fit": 11,
        "monitor": 2,
        "validate": 4,
        "record": 1,
        "mlflow": 3,
    }
    assert sum(observer.seconds.values()) == stored[-1].elapsed_s
    assert runtime.timings("uuid")["trials"][4]["targets"]["rental_0_30"]["fit"] == 11


def test_queued_trials_flush_in_sequence_before_terminal_snapshot(
    tmp_path, monkeypatch
):
    observer = locked_observer(tmp_path, monkeypatch, "seoul")
    runtime = observer.runtime
    save = runtime.save
    sent = []
    blocked = False

    def persist(event, **kwargs):
        if blocked:
            raise OSError("local telemetry unavailable")
        if kwargs.get("trial") is not None:
            sent.append((event.trial_number, event.seq))
        return save(event, **kwargs)

    monkeypatch.setattr(runtime, "save", persist)
    with observer.observe():
        observer.ready(
            "uuid", {"remaining_trials": 2, "trial_counts": {}, "trials": []}
        )
        expected = []
        for index, number in enumerate((3, 7), 1):
            record_trial(observer, number)
            blocked = True
            observer.confirmed(
                {"remaining_trials": 2 - index, "trial_counts": {"COMPLETE": index}},
                "COMPLETE",
            )
            expected.append((number, observer.event.seq))
        blocked = False
        observer.status = "COMPLETE"
    assert sent == expected
    assert set(runtime.timings("uuid")["trials"]) == {3, 7}
    assert runtime.read().status == "COMPLETE"
    assert runtime.active() is None


def test_invalid_timing_fields_do_not_discard_other_eta_samples(tmp_path, monkeypatch):
    observer = locked_observer(tmp_path, monkeypatch, "seoul")
    target = observer.targets[0]
    valid = {
        "state": "COMPLETE",
        "rounds": 4,
        "seconds": {"fit": 2},
        "targets": {target: {"fit": 2}},
    }
    rows = [
        valid,
        None,
        {},
        {**valid, "rounds": True},
        {**valid, "rounds": 0},
        {**valid, "rounds": "4"},
        {**valid, "seconds": []},
        {**valid, "seconds": {"record": float("nan")}},
        {**valid, "targets": {target: {"fit": -1}}},
        {**valid, "targets": {target: {"fit": 2, "monitor": "bad"}}},
        {**valid, "targets": {target: {"fit": float("inf")}}},
        {**valid, "targets": {target: {"matrix": 2}}},
        valid,
    ]
    monkeypatch.setattr(
        observer.runtime, "timings", lambda _: {"trials": dict(enumerate(rows))}
    )
    observer._restore_history("uuid", set(range(len(rows))))
    assert observer.history == [valid, valid]


def test_eta_uses_remaining_targets_and_unseen_bounds():
    from ai_backend.training.tuning_observer import estimate_seconds
    from ai_backend.ui.tuning_results import progress_text

    history = [
        {
            "seconds": {"validate": 5, "record": 1},
            "rounds": 10,
            "targets": {"a": {"matrix": 3, "fit": 10}, "b": {"matrix": 4, "fit": 20}},
        }
    ] * 3
    event = replace(
        snapshot(Execution("seoul", "demo")),
        stage="fit",
        target="b",
        target_index=2,
        model_count=2,
        processed=3,
        remaining=2,
        ordinal=4,
        iteration=8,
        max_iterations=10,
    )

    def estimate(rows):
        return estimate_seconds(event, rows, ("a", "b"), (10, 100))

    assert estimate(history[:2]) == (None, None)
    assert "산정 중" in progress_text(event)
    low, high = estimate(history)
    # Current B has 2 iterations and validation/record left. One unselected candidate.
    assert (low, high) == (10 + 7 + 30 + 6, 10 + 7 + 300 + 6)
    assert "00:00:53 ~ 00:05:23" in progress_text(
        replace(event, eta_low_s=low, eta_high_s=high)
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_ppo_discards_finished_tuning_but_not_running_tuning(monkeypatch, region):
    from ai_backend.ui import training_job

    monkeypatch.setattr(training_job.background_tasks, "create", asyncio.create_task)
    job = training_job.TrainingJob()

    async def check():
        tuning = job.start_task("tuning", lambda: asyncio.sleep(0))
        receive = job.tuning_sink()
        failed = replace(
            snapshot(Execution("seoul", "demo")), stage="error", status="FAILED"
        )
        receive(failed)
        assert job.start_policy_task(region, lambda: asyncio.sleep(0)) is None
        assert job.tuning == failed
        await tuning
        policy = job.start_policy_task(region, lambda: asyncio.sleep(0))
        assert job.occupied and job.tuning is None
        receive(replace(failed, seq=2))
        assert job.tuning is None
        await policy
        assert not job.occupied

    asyncio.run(check())


def test_live_slot_is_independent_and_discards_late_callbacks():
    from ai_backend.ui.training_job import Progress, TrainingJob, TrainingStatus

    job = TrainingJob()
    job._status = TrainingStatus(
        "manual", Progress("data", "입력", 0, 0.0, 60), "data", False
    )
    original = job.status
    policies = job.policies.copy()
    assert set(policies) == {"seoul", "daejeon"}
    assert policies["seoul"] is not policies["daejeon"]
    first = job.tuning_sink()
    event = snapshot(Execution("seoul", "demo"))
    first(event)
    first(replace(event, attempt=2))
    first(replace(event, seq=100))
    assert job.tuning.attempt == 2
    next_sink = job.tuning_sink()
    resumed = snapshot(Execution("seoul", "demo"))
    next_sink(resumed)
    first(replace(event, attempt=3))
    assert job.tuning == resumed
    assert job.status is original
    assert set(job.policies) == set(policies)
    assert all(job.policies[region] is policy for region, policy in policies.items())


def test_reopen_progress_before_ready_and_during_fit(tmp_path):
    from ai_backend.ui.tuning_results import progress_text
    from ai_backend.ui.tuning_studies import StudyReader, list_local_studies

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    runtime.save(snapshot(key))
    assert list_local_studies(tmp_path) == ["demo"]
    reader = StudyReader(tmp_path, "demo")
    assert reader.read() is None and reader.event.stage == "prepare"
    metadata = {
        "sampler": "random",
        "seed": 11,
        "n_trials": 5,
        "selection_metric": "mae",
    }
    with tuning_storage.open_tuning_study(tmp_path, "demo", False, metadata) as study:
        key = runtime.ready(key, study.user_attrs["study_uuid"])
        event = replace(
            snapshot(key, 2),
            stage="fit",
            target="rental_0_30",
            target_index=1,
            trial_number=0,
            ordinal=1,
            iteration=7,
            max_iterations=20,
        )
        runtime.save(event)
        reopened = StudyReader(tmp_path, "demo")
        report = reopened.read()
        assert reopened.event == event
        assert "반복 7/20" in progress_text(reopened.event)
        assert "execution_id" not in report
        runtime.finish(key)


def test_observation_preserves_fixed_candidate_predictions_and_score(
    tmp_path, monkeypatch
):
    import lightgbm
    import numpy as np
    from test_model_c_training import make_training_fixture

    from ai_backend.features.dataset_catalog import output_profiles
    from ai_backend.training.model_c_preparation import prepare_model_c_data
    from ai_backend.training.train_model_c import Selection, fit_model_c, score_model_c
    from ai_backend.training.tune_model_c import tune_model_c
    from ai_backend.training.tuning_space import build_tuning_space

    inputs, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        ranges={},
        fixed_settings={"rounds": 5, "num_threads": 1},
    )
    predictions = []
    predict = lightgbm.Booster.predict

    def capture(*args, **kwargs):
        values = predict(*args, **kwargs)
        predictions.append(values.copy())
        return values

    monkeypatch.setattr(lightgbm.Booster, "predict", capture)
    events = []
    study = tune_model_c(
        inputs, selection, space, n_trials=1, on_progress=events.append
    )
    assert events[0].study_uuid is None and events[-1].succeeded == 1
    assert [e.target_index for e in events if e.stage == "matrix"] == [1, 2, 3, 4]
    assert any(e.validation_month == "2024-02" for e in events)
    assert events[-1].status == "COMPLETE"
    assert {e.target_index for e in events if e.iteration == e.max_iterations == 5} == {
        1,
        2,
        3,
        4,
    }
    observed = predictions.copy()
    predictions.clear()
    with prepare_model_c_data(
        inputs,
        selection.profile,
        output_profiles(inputs)[selection.profile],
        selection.training,
        ("2024-02",),
        threads=1,
    ) as data:
        models = fit_model_c(
            data,
            settings=study.best_trial.user_attrs["training_settings"],
            report=lambda _: None,
        )
        expected = score_model_c(data, models, threads=1, include_inventory=False)
    assert expected["selection_score"] == study.best_value
    assert observed
    for left, right in zip(observed, predictions, strict=True):
        np.testing.assert_array_equal(left, right)


def test_30_minute_eta_restored_from_complete_trials(tmp_path):
    from datetime import datetime

    from test_prediction_horizons import EXPECTED, make_month

    from ai_backend.training.train_model_c import Selection
    from ai_backend.training.tune_model_c import tune_model_c
    from ai_backend.training.tuning_space import build_tuning_space

    inputs = tmp_path / "sets"
    for day in (datetime(2024, 1, 31, 21), datetime(2024, 2, 29, 21)):
        make_month(inputs, day, EXPECTED)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02", 30)
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        ranges={"rounds": [2, 5]},
        fixed_settings={"num_threads": 1},
    )
    events = []
    options = {
        "study_name": "short",
        "storage_dir": tmp_path / "optuna",
        "on_progress": events.append,
    }
    tune_model_c(inputs, selection, space, n_trials=3, **options)
    assert all(e.eta_low_s is None for e in events if e.succeeded < 3)
    first = events[-1]
    events.clear()
    tune_model_c(inputs, selection, space, n_trials=5, resume=True, **options)
    fit = next(e for e in events if e.stage == "fit")
    assert fit.model_count == 2 and fit.ordinal == 4 and fit.trial_number == 3
    assert fit.study_uuid == first.study_uuid and fit.execution_id != first.execution_id
    assert fit.eta_high_s > fit.eta_low_s > 0
    assert events[-1].counts == {"COMPLETE": 5}
    assert events[-1].remaining == 0 and events[-1].status == "COMPLETE"
