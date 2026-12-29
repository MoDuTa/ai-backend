"""Read Optuna progress from the same on-disk format used by the CLI and workflow."""

import os
from unittest.mock import Mock

import pytest

from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.tuning_progress import Execution, TuningProgress, TuningRuntime
from ai_backend.training.tuning_storage import open_tuning_study
from ai_backend.ui import tuning_studies


def test_reader_refreshes_running_trial_and_preserves_real_ranking(
    tmp_path, monkeypatch
):
    folder = tmp_path / "optuna"
    reader = tuning_studies.StudyReader(folder, "demo")
    assert reader.read() is None
    assert tuning_studies.list_local_studies(folder) == []
    load = Mock(wraps=tuning_studies.load_local_study)
    monkeypatch.setattr(tuning_studies, "load_local_study", load)
    metadata = {
        "sampler": "random",
        "seed": 11,
        "n_trials": 2,
        "selection_metric": "mse",
    }
    with open_tuning_study(folder, "demo", False, metadata) as writer:
        preparing = reader.read()
        assert preparing["status"] == "PREPARING"
        assert preparing["remaining_trials"] == 2 and not preparing["trials"]
        assert "status" not in writer.user_attrs
        writer.set_user_attr("status", "RUNNING")
        for number, score in enumerate((1.5, 0.75)):
            trial = writer.ask()
            running = reader.read()
            assert running["status"] == "RUNNING"
            assert running["trials"][-1]["state"] == "RUNNING"
            assert running["remaining_trials"] == 2 - number
            trial.set_user_attr("training_settings", {"rounds": number + 10})
            trial.set_user_attr(
                "validation",
                {
                    "overall": {
                        target: {"samples": 3, "mse": score} for target in TARGETS
                    }
                },
            )
            writer.tell(trial, score)
        writer.set_user_attr("status", "COMPLETE")
    done = reader.read()
    assert done["status"] == "COMPLETE" and done["remaining_trials"] == 0
    assert done["ranking"] == [{"trial": 1, "score": 0.75}, {"trial": 0, "score": 1.5}]
    assert done["trials"][1]["training_settings"] == {"rounds": 11}
    load.assert_called_once_with(folder, "demo", region="seoul")
    assert tuning_studies.StudyReader(folder, "demo").read() == done


@pytest.mark.parametrize("status", ["PARTIAL", "FAILED", "INTERRUPTED", "COMPLETE"])
def test_terminal_reader_refreshes_trials_before_polling_stops(
    tmp_path, monkeypatch, status
):
    reader = tuning_studies.StudyReader(tmp_path, "race")
    reader.database.parent.mkdir()
    reader.database.touch()
    monkeypatch.setattr(tuning_studies, "load_local_study", Mock())
    old = {"status": status, "remaining_trials": 1, "ranking": []}
    final = {**old, "ranking": [{"trial": 1, "score": 0.5}]}
    summary = Mock(side_effect=[old, final])
    monkeypatch.setattr(tuning_studies, "study_summary", summary)
    assert reader.read() == final
    assert summary.call_count == 2


def test_history_lists_only_named_studies_and_handles_unreadable_database(tmp_path):
    (tmp_path / "unpublished").mkdir()
    (tmp_path / "notes.txt").write_text("memo")
    for index, name in enumerate(("older", "most-recent", ".ignored")):
        folder = tmp_path / name
        folder.mkdir()
        db = folder / "study.sqlite3"
        db.write_bytes(b"wrong local file")
        os.utime(db, (1000 + index, 1000 + index))
    assert tuning_studies.list_local_studies(tmp_path) == ["most-recent", "older"]
    with pytest.raises(ValueError, match="Study 결과"):
        tuning_studies.StudyReader(tmp_path, "older").read()
    with pytest.raises(ValueError, match="Study ID"):
        tuning_studies.StudyReader(tmp_path, "../other")


def test_final_checkpoint_racing_with_running_report(tmp_path, monkeypatch):
    from dataclasses import asdict

    reader = tuning_studies.StudyReader(tmp_path, "race")
    runtime = TuningRuntime(tmp_path, "race", region="seoul")
    key = Execution("seoul", "race")
    runtime.register(key)
    key = runtime.ready(key, "persistent")
    reader.database.touch()
    monkeypatch.setattr(tuning_studies, "load_local_study", Mock())
    running = {"study_uuid": "persistent", "status": "RUNNING", "remaining_trials": 1}
    done = {**running, "status": "COMPLETE", "remaining_trials": 0}

    def read_snapshot(study):
        if runtime.active():
            runtime.save(
                TuningProgress(
                    **asdict(key),
                    seq=1,
                    stage="done",
                    status="COMPLETE",
                    total=1,
                    model_count=2,
                    remaining=0,
                    updated_at_utc="2026-12-29T04:20:00+00:00",
                )
            )
            return running
        return done

    monkeypatch.setattr(tuning_studies, "study_summary", read_snapshot)
    assert reader.read() == done
    assert reader.event.stage == "done"


def test_registration_gap_follows_only_a_live_matching_attempt(tmp_path):
    runtime = TuningRuntime(tmp_path, "demo", region="daejeon")
    key = Execution("daejeon", "demo", attempt=2)
    runtime.register(key)
    assert runtime.read() is None
    assert runtime.read_snapshot()[1]["preparing_attempt"] == 2
    assert runtime.read_snapshot("uuid")[1]["preparing_attempt"] == 2
    bound = runtime.ready(key, "uuid")
    assert "preparing_attempt" not in runtime.read_snapshot("other")[1]
    assert runtime.read_snapshot("uuid")[1]["preparing_attempt"] == 2
    assert runtime.finish(bound)
    assert "preparing_attempt" not in runtime.read_snapshot("uuid")[1]


def test_retry_between_event_and_timings_keeps_one_snapshot(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from dataclasses import asdict, replace

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    bound = runtime.ready(key, "uuid")
    first = TuningProgress(
        **asdict(bound),
        seq=1,
        stage="error",
        status="FAILED",
        total=1,
        remaining=1,
        model_count=2,
        updated_at_utc="",
    )
    assert runtime.save(first, summary={"seconds": {"prepare": 1}})
    # Let a separate writer commit while this reader holds a snapshot.
    with closing(sqlite3.connect(runtime.path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    reader = tuning_studies.StudyReader(tmp_path, "demo")
    snapshot = reader.runtime._snapshot
    second = replace(first, attempt=2, stage="fit", status="RUNNING")

    def switch_attempt(db):
        result = snapshot(db)
        monkeypatch.setattr(reader.runtime, "_snapshot", snapshot)
        retry = replace(key, attempt=2)
        runtime.register(retry)
        runtime.ready(retry, "uuid")
        assert runtime.save(second, summary={"seconds": {"fit": 2}})
        return result

    monkeypatch.setattr(reader.runtime, "_snapshot", switch_attempt)
    reader.read_progress("uuid")
    assert reader.event == first
    assert [a["attempt"] for a in reader.timings["attempts"]] == [1]
    reader.read_progress("uuid")
    assert reader.event == second
    assert [a["attempt"] for a in reader.timings["attempts"]] == [1, 2]


def test_busy_timings_keep_matching_snapshot_with_bounded_retries(
    tmp_path, monkeypatch
):
    import sqlite3

    reader = tuning_studies.StudyReader(tmp_path, "demo")
    event = Mock(study_uuid="uuid")
    timings = {"trials": {1: {}}}
    snapshot = Mock(return_value=(event, timings))
    monkeypatch.setattr(reader.runtime, "read_snapshot", snapshot)
    reader.read_progress("uuid")
    busy = sqlite3.OperationalError("busy")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    snapshot.side_effect = busy
    for _ in range(5):
        reader.read_progress("uuid")
        assert reader.retry_progress
        assert reader.event is event and reader.timings == timings
    reader.read_progress("uuid")
    assert not reader.retry_progress
    reader.read_progress("other")
    assert reader.event is None and not reader.timings
    snapshot.side_effect = None
    snapshot.return_value = (None, {})
    reader.read_progress("other")
    assert reader.event is None and not reader.timings and not reader.retry_progress


def test_progress_io_error_is_not_an_empty_snapshot(tmp_path, monkeypatch):
    reader = tuning_studies.StudyReader(tmp_path, "demo")
    snapshot = Mock(side_effect=OSError("temporarily unavailable"))
    monkeypatch.setattr(reader.runtime, "read_snapshot", snapshot)
    for _ in range(7):
        reader.read_progress("alpha")
        assert reader.retry_progress and reader.progress_unavailable
    snapshot.side_effect = None
    event = Mock(study_uuid="alpha")
    snapshot.return_value = (event, {"attempts": []})
    reader.read_progress("alpha")
    assert reader.event is event and not reader.progress_unavailable

    snapshot.side_effect = OSError("new study")
    reader.read_progress("beta")
    assert reader.event is None and reader.timings == {} and reader.retry_progress
    snapshot.side_effect = None
    snapshot.return_value = (None, {})
    reader.read_progress("beta")
    assert not reader.progress_unavailable and not reader.retry_progress
