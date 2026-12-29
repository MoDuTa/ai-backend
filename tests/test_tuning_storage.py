"""Exercise durable study identity, budgets and recovery on real monthly datasets."""

import json
import sys
from functools import partial

import pyarrow.parquet as pq
import pytest
from prefect.testing.utilities import prefect_test_harness
from test_model_c_training import make_training_fixture

from ai_backend.training import run_history, study_sharing
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.training.tuning_storage import (
    count_budgeted_trials,
    load_local_study,
    open_tuning_study,
)


@pytest.fixture
def search(tmp_path):
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
    )
    return partial(
        tuning.tune_model_c,
        datasets,
        selection,
        space,
        storage_dir=tmp_path / "실험",
        study_name="test-1",
        n_trials=2,
    )


@pytest.mark.parametrize(
    "version",
    [{"commit": "a" * 40, "dirty": True}, {"commit": None, "dirty": None}],
    ids=["dirty", "unknown"],
)
def test_resume_checks_actual_sources_when_git_cannot_prove_identity(
    search, tmp_path, monkeypatch, version
):
    from ai_backend.training import tuning_storage

    module = tmp_path / "src/ai_backend/training/tuning_storage.py"
    module.parent.mkdir(parents=True)
    module.write_text("value = 1", encoding="utf-8")
    monkeypatch.setattr(tuning_storage, "__file__", str(module))
    monkeypatch.setattr(tuning, "code_version", lambda: version)
    first = search(n_trials=1)
    saved = first.user_attrs["code_version"]
    assert len(saved["source_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(saved)
    module.write_text("value = 2", encoding="utf-8")
    with pytest.raises(ValueError, match="code_version"):
        search(resume=True)
    assert first.user_attrs["n_trials"] == 1 and len(first.trials) == 1
    module.write_text("value = 1", encoding="utf-8")
    resumed = search(resume=True)
    assert len(resumed.trials) == 2
    assert resumed.user_attrs["resume_code_version"] == saved


@pytest.mark.parametrize("change", ["rounds", "fixed", "params"])
def test_shared_trial_must_replay_in_the_recorded_space(search, tmp_path, change):
    from hashlib import sha256

    report = tuning.study_summary(search(n_trials=1))
    trial = report["trials"][0]
    assert trial["training_settings"]["rounds"] == 1
    digest = study_sharing.publish_study(tmp_path, report)
    space = report["search_space"]
    if change == "rounds":
        del space["fixed_settings"]["rounds"]
        space["ranges"]["rounds"] = {"low": 120, "high": 300, "log": False}
        trial["params"]["rounds"] = 1
    elif change == "fixed":
        space["fixed_settings"]["num_threads"] = 2
    else:
        trial["params"]["ignored"] = 1

    with pytest.raises(ValueError, match="탐색"):
        study_sharing.publish_study(tmp_path, report)
    with pytest.raises(ValueError, match="탐색"):
        trial_origin(report, 0)
    with pytest.raises(ValueError, match="추천 Trial"):
        trial_origin({**report, "status": "PARTIAL"}, 0)

    # A consistent file checksum alone is not sufficient proof of a valid trial.
    uuid = report["study_uuid"]
    root = tmp_path / "tuning_studies" / uuid
    manifest = json.loads((root / digest / "study.json").read_bytes())
    manifest["study"]["search_space"] = space
    trials = json.dumps(report["trials"]).encode()
    manifest["trials_sha256"] = sha256(trials).hexdigest()
    summary = json.dumps(manifest).encode()
    altered = sha256(summary).hexdigest()
    folder = root / altered
    folder.mkdir()
    (folder / "study.json").write_bytes(summary)
    (folder / "trials.json").write_bytes(trials)
    with pytest.raises(ValueError, match="탐색"):
        study_sharing.read_shared_study(tmp_path, uuid, altered)


def test_cli_resume_retains_timeout_until_explicitly_overridden(
    search, monkeypatch, capsys
):
    study = search(timeout_seconds=60, on_trial_end=lambda current, _: current.stop())
    assert study.user_attrs["status"] == "PARTIAL"
    storage = search.keywords["storage_dir"]
    argv = [
        "tune_model_c",
        "--resume",
        study.study_name,
        "--storage-dir",
        str(storage),
        "--dataset-dir",
        str(search.args[0]),
        "--no-mlflow",
    ]
    with prefect_test_harness():
        for options, expected in (
            ([], 60),
            (["--timeout-seconds", "120"], 120),
            ([], 120),
        ):
            monkeypatch.setattr(sys, "argv", [*argv, *options])
            tuning.main()
            report = json.loads(capsys.readouterr().out)
            assert report["status"] == "COMPLETE"
            assert report["timeout_seconds"] == expected
            assert (
                load_local_study(storage, study.study_name).user_attrs[
                    "timeout_seconds"
                ]
                == expected
            )


@pytest.mark.parametrize("partial_study", [False, True], ids=["complete", "partial"])
def test_republish_uses_the_study_revision_at_fit_time(
    search, tmp_path, monkeypatch, partial_study
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    study = search(
        on_trial_end=(lambda current, _: current.stop()) if partial_study else None
    )
    report = tuning.study_summary(study)
    origin = trial_origin(report, report["ranking"][0]["trial"])
    drive = tmp_path / "drive"
    drive.mkdir()
    events = []
    publish = study_sharing.publish_study

    def first_publish(destination, snapshot):
        if destination == drive:
            raise OSError("공유 Drive 연결 끊김")
        return publish(destination, snapshot)

    with monkeypatch.context() as blocked:
        blocked.setattr(study_sharing, "publish_study", first_publish)
        folder = train_model_c(
            search.args[0],
            tmp_path / "models",
            search.args[1],
            settings=origin["training_settings"],
            selection_metric=origin["selection_metric"],
            tracking_dir=tmp_path / "tracking",
            share_drive=drive,
            progress=events.append,
            tuning_origin=origin,
            source_study=report,
        )
    assert "로컬 모델 저장됨" in events[-1].message
    assert "공유 Drive 게시 실패" in events[-1].message
    assert ("완료한 원본 Study" if partial_study else "공유 Drive 연결 끊김") in events[
        -1
    ].message
    assert len(list(folder.glob("*.txt"))) == 4
    destination = drive / "models" / "lightgbm" / folder.name
    assert not destination.exists()

    # The mutable SQLite Study now has a newer completed revision on Drive.
    extended = tuning.study_summary(search(resume=True, n_trials=3))
    newer_digest = publish(drive, extended)
    if partial_study:
        assert "share_digest" not in origin
        with pytest.raises(ValueError, match="완료한 원본 Study"):
            run_history.publish_run(folder, drive, source_study=extended)
        assert not destination.exists()
        return

    uuid, digest = origin["study_uuid"], origin["share_digest"]
    assert newer_digest != digest
    snapshot_path = folder / study_sharing.MODEL_STUDY_FILE
    original_bytes = snapshot_path.read_bytes()
    local_copy = json.loads(original_bytes)
    assert trial_origin(local_copy, origin["trial_number"]) == origin
    snapshot_path.write_text(json.dumps(extended), encoding="utf-8")
    with pytest.raises(ValueError, match="원본 기록"):
        run_history.publish_run(folder, drive)
    assert not destination.exists()
    snapshot_path.write_bytes(original_bytes)

    # The documented CLI has only the model folder and the destination.
    monkeypatch.setattr(
        sys, "argv", ["run_history", "publish", str(folder), "--drive-root", str(drive)]
    )
    run_history.main()
    assert study_sharing.read_shared_study(drive, uuid, digest) == {
        **local_copy,
        "share_digest": digest,
    }
    assert study_sharing.read_shared_study(drive, uuid, newer_digest)["n_trials"] == 3
    snapshot_path.unlink()  # Older bundles can reuse a verified copy already on this Drive.
    assert run_history.publish_run(folder, drive) == destination
    assert (
        json.loads(
            (destination / "artifacts" / "manifest.json").read_text(encoding="utf-8")
        )["tuning_origin"]
        == origin
    )


def test_persistent_study_resumes_remaining_trials_and_validates_compatibility(search):
    folder = search.keywords["storage_dir"]
    events = []

    def first_done(study, trial):
        events.append(trial.number)
        study.stop()

    partial_study = search(on_trial_end=first_done)
    old_trial = partial_study.trials[0]
    assert events == [0] and partial_study.user_attrs["status"] == "PARTIAL"
    uid = partial_study.user_attrs["study_uuid"]
    assert (folder / "test-1" / "study.sqlite3").is_file()

    with pytest.raises(FileExistsError):
        search()
    with pytest.raises(ValueError, match="selection_metric"):
        search(resume=True, selection_metric="mse")
    with pytest.raises(ValueError, match="목표"):
        search(resume=True, n_trials=1)
    resumed = search(
        resume=True, on_trial_end=lambda _, trial: events.append(trial.number)
    )
    assert resumed.user_attrs["study_uuid"] == uid
    assert resumed.user_attrs["status"] == "COMPLETE"
    assert count_budgeted_trials(resumed) == 2 and events == [0, 1]
    assert resumed.trials[0] == old_trial
    search(resume=True, on_trial_end=lambda *_: pytest.fail("budget already reached"))
    extended = search(resume=True, n_trials=3)
    assert len(extended.trials) == 3
    assert load_local_study(folder, "test-1").best_value == extended.best_value

    targets = search.args[0] / "features-base" / "2024-02" / "targets.parquet"
    table = pq.read_table(targets)
    pq.write_table(table, targets, compression="gzip")
    with pytest.raises(ValueError, match="datasets"):
        search(resume=True, n_trials=3)
    assert load_local_study(folder, "test-1").trials == extended.trials


def test_killed_trial_is_retained_and_receives_a_replacement(search):
    study = search(n_trials=1)
    old_trial = study.trials[0]
    # ask() leaves the same durable RUNNING record as a worker killed mid-objective.
    orphan = study.ask()
    resumed = search(resume=True, n_trials=2)
    assert [t.state.name for t in resumed.trials] == ["COMPLETE", "FAIL", "COMPLETE"]
    assert resumed.trials[0] == old_trial
    summary = tuning.study_summary(resumed)
    assert summary["trial_counts"] == {"COMPLETE": 2, "INTERRUPTED": 1}
    assert summary["trials"][orphan.number]["state"] == "INTERRUPTED"
    assert summary["remaining_trials"] == 0
    assert resumed.user_attrs["interrupted_trial_numbers"] == [orphan.number]
    assert count_budgeted_trials(resumed) == 2


def test_interrupt_releases_writer_and_retries_unfinished_candidate(
    search, monkeypatch
):
    original = tuning._evaluate_trial

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(tuning, "_evaluate_trial", interrupt)
    with pytest.raises(KeyboardInterrupt):
        search(n_trials=1)
    stopped = load_local_study(search.keywords["storage_dir"], "test-1")
    assert stopped.user_attrs["status"] == "INTERRUPTED"
    assert stopped.trials[0].user_attrs["interrupted"]
    monkeypatch.setattr(tuning, "_evaluate_trial", original)
    resumed = search(resume=True, n_trials=1)
    assert len(resumed.trials) == 2 and count_budgeted_trials(resumed) == 1
    summary = tuning.study_summary(resumed)
    assert summary["trials"][0]["state"] == "INTERRUPTED"
    assert summary["remaining_trials"] == 0
    assert resumed.best_trial.number == 1


def test_single_writer_and_explicit_resume(tmp_path):
    metadata = {"sampler": "tpe", "seed": 42, "n_trials": 1}
    with (
        pytest.raises(FileNotFoundError),
        open_tuning_study(tmp_path, "missing", True, metadata),
    ):
        pytest.fail("unknown study")
    with pytest.raises(ValueError, match="Study ID"):
        load_local_study(tmp_path, "../outside")
    with open_tuning_study(tmp_path, "a", False, metadata) as current:
        with (
            pytest.raises(ValueError, match="사용 중"),
            open_tuning_study(tmp_path, "a", True, metadata),
        ):
            pytest.fail("second writer")
        assert load_local_study(tmp_path, "a").user_attrs == current.user_attrs


def test_interrupted_initialization_allows_a_fresh_attempt(tmp_path, monkeypatch):
    from ai_backend.training import tuning_storage

    metadata = {"sampler": "random", "seed": 42, "n_trials": 1}
    with monkeypatch.context() as patch:

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(tuning_storage, "_configure", interrupt)
        with (
            pytest.raises(KeyboardInterrupt),
            open_tuning_study(tmp_path, "new", False, metadata),
        ):
            pytest.fail("initialization was interrupted")
    assert not (tmp_path / "new" / "study.sqlite3").exists()
    with open_tuning_study(tmp_path, "new", False, metadata) as study:
        assert study.user_attrs["seed"] == 42
