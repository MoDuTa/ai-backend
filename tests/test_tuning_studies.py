"""Read Optuna progress from the same on-disk format used by the CLI and workflow."""

import os
from unittest.mock import Mock

import pytest

from ai_backend.training.model_c_data import TARGETS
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
