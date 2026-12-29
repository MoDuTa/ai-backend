from concurrent.futures import ThreadPoolExecutor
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
