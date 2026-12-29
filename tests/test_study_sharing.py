"""Immutable Drive snapshots remain usable without the original PC or its Optuna DB."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from nicegui.testing.user_simulation import user_simulation
from test_tuning_results_ui import scored_trial

from ai_backend.training.study_sharing import (
    list_shared_studies,
    publish_study,
    read_shared_study,
    study_snapshot_digest,
)
from ai_backend.ui.tuning_workspace import TuningWorkspace


def completed(count=2):
    trials = [scored_trial(i) for i in range(count)]
    return {
        "study_id": "metro",
        "study_uuid": "a" * 32,
        "algorithm": "catboost",
        "profile": "features-base",
        "region": "seoul",
        "training_months": ["2024-01"],
        "validation_months": ["2024-02"],
        "datasets": [
            {
                "context": "training",
                "name": "features-base/2024-01",
                "sha256": "1" * 64,
            },
            {
                "context": "validation",
                "name": "features-base/2024-02",
                "sha256": "2" * 64,
            },
        ],
        "selection_metric": "rmse",
        "target_basis": "fixture",
        "scoring_version": "fixture-v1",
        "n_trials": count,
        "trial_counts": {"COMPLETE": count},
        "remaining_trials": 0,
        "status": "COMPLETE",
        "trials": trials,
        "ranking": [
            {"trial": t["number"], "score": t["score"]} for t in reversed(trials)
        ],
    }


def test_mixed_validation_metrics_keep_the_same_winner_and_snapshot(
    tmp_path, monkeypatch
):
    from test_tuning_stop import inputs

    from ai_backend.training import tune_model_c as tuning
    from ai_backend.training.run_history import Operator
    from ai_backend.training.tuning_origin import trial_origin
    from ai_backend.training.tuning_tracking import TuningTracking

    score = tuning.score_model_c
    calls = 0

    def mismatched_first(*args, **kwargs):
        nonlocal calls
        result = score(*args, **kwargs)
        if calls == 0:
            result["selection_metric"] = "rmse"
        calls += 1
        return result

    monkeypatch.setattr(tuning, "score_model_c", mismatched_first)
    study = tuning.tune_model_c(
        *inputs(tmp_path),
        storage_dir=tmp_path / "local",
        study_name="mixed",
        n_trials=2,
        selection_metric="mae",
    )
    report = tuning.study_summary(study)
    assert report["status"] == "COMPLETE"
    assert report["trial_counts"] == {"COMPLETE": 2}
    assert report["remaining_trials"] == 0
    assert report["ranking"] == [{"trial": 1, "score": report["trials"][1]["score"]}]
    tracker = TuningTracking(tmp_path / "tracking", Operator("tester", "tester"))
    parent = tracker.sync(study)
    assert tracker.client.get_run(parent).data.metrics["best_trial"] == 1
    with pytest.raises(ValueError, match="추천 Trial"):
        trial_origin(report, 0)
    origin = trial_origin(report, 1)
    drive = tmp_path / "drive"
    drive.mkdir()
    digest = publish_study(drive, report)
    assert origin["share_digest"] == digest
    restored = read_shared_study(drive, report["study_uuid"], digest)
    assert restored["ranking"] == report["ranking"]
    assert restored["trials"] == report["trials"]
    assert trial_origin(restored, 1) == origin


def test_unranked_complete_trial_still_requires_intact_validation():
    report = completed()
    excluded = report["trials"][0]
    excluded["validation"]["selection_metric"] = "mae"
    with pytest.raises(ValueError, match="순위"):
        study_snapshot_digest(report)  # includes an ineligible trial
    report["ranking"] = report["ranking"][:1]
    digest = study_snapshot_digest(report)
    excluded["duration_seconds"] += 1
    assert study_snapshot_digest(report) != digest
    excluded["score"] += 1
    with pytest.raises(ValueError, match="선택한 지표"):
        study_snapshot_digest(report)
    excluded["score"] -= 1
    excluded["validation"]["target_averages"]["overall"]["mse"] += 1
    with pytest.raises(ValueError, match="타깃별 점수"):
        study_snapshot_digest(report)


def test_shared_study_requires_at_least_one_eligible_trial():
    report = completed()
    for trial in report["trials"]:
        trial["validation"]["selection_metric"] = "mae"
    report["ranking"] = []
    with pytest.raises(ValueError, match="순위"):
        study_snapshot_digest(report)


def test_study_snapshots_are_scoped_to_the_region(tmp_path):
    from shutil import copytree

    from ai_backend.training.study_sharing import ensure_origin_study
    from ai_backend.training.tuning_origin import trial_origin

    seoul = completed()
    daejeon = {**seoul, "region": "daejeon"}
    uuid = seoul["study_uuid"]
    first = publish_study(tmp_path, seoul)
    second = publish_study(tmp_path, daejeon)
    assert set(list_shared_studies(tmp_path)) == {f"{uuid}/{first}"}
    assert set(list_shared_studies(tmp_path, region="daejeon")) == {f"{uuid}/{second}"}
    assert read_shared_study(tmp_path, uuid, second, region="daejeon")["region"] == "daejeon"
    ensure_origin_study(tmp_path, trial_origin(daejeon, 0), None)
    copytree(
        tmp_path / "regions/daejeon/tuning_studies" / uuid / second,
        tmp_path / "tuning_studies" / uuid / second,
    )
    assert set(list_shared_studies(tmp_path)) == {f"{uuid}/{first}"}
    with pytest.raises(ValueError, match="지역"):
        read_shared_study(tmp_path, uuid, second)


def test_snapshots_are_repeatable_and_remain_available_after_a_resume(tmp_path):
    report = completed()
    with ThreadPoolExecutor(2) as workers:
        ids = list(workers.map(lambda _: publish_study(tmp_path, report), range(2)))
    digest = ids[0]
    assert ids == [digest, digest]
    assert study_snapshot_digest({**report, "mlflow_run_id": "PC-specific"}) == digest
    assert read_shared_study(tmp_path, report["study_uuid"], digest) == {
        **report,
        "share_digest": digest,
    }
    resumed = completed(3)
    extended = publish_study(tmp_path, resumed)
    assert digest != extended
    same_name = {**report, "study_uuid": "b" * 32}
    another = publish_study(tmp_path, same_name)
    assert set(list_shared_studies(tmp_path)) == {
        f"{report['study_uuid']}/{digest}",
        f"{report['study_uuid']}/{extended}",
        f"{same_name['study_uuid']}/{another}",
    }
    assert not list(tmp_path.rglob("*.sqlite3"))
    assert read_shared_study(tmp_path, report["study_uuid"], digest)["n_trials"] == 2


def test_incomplete_or_tampered_studies_are_never_reused(tmp_path):
    report = completed()
    with pytest.raises(ValueError, match="완료"):
        publish_study(tmp_path, {**report, "status": "RUNNING"})
    with pytest.raises(ValueError, match="순위"):
        publish_study(tmp_path, {**report, "ranking": report["ranking"][1:]})
    with pytest.raises(ValueError, match="버전"):
        publish_study(tmp_path, {**report, "datasets": report["datasets"][:1]})
    for required in ("target_basis", "scoring_version"):
        incomplete = {key: value for key, value in report.items() if key != required}
        with pytest.raises(ValueError, match="평가 기준"):
            publish_study(tmp_path, incomplete)
    digest = publish_study(tmp_path, report)
    folder = tmp_path / "tuning_studies" / report["study_uuid"] / digest
    trials = folder / "trials.json"
    trials.unlink()
    assert list_shared_studies(tmp_path) == {}
    trials.write_text(json.dumps(report["trials"][:1]), encoding="utf-8")
    with pytest.raises(ValueError, match="체크섬"):
        read_shared_study(tmp_path, report["study_uuid"], digest)
    with pytest.raises(ValueError, match="체크섬"):
        publish_study(tmp_path, report)
    with pytest.raises(ValueError):
        read_shared_study(tmp_path, "../elsewhere", digest)
    with pytest.raises(ValueError):
        read_shared_study(tmp_path, report["study_uuid"], "../elsewhere")


def test_snapshot_destination_cannot_redirect_outside_drive(tmp_path):
    drive, other = tmp_path / "drive", tmp_path / "outside"
    drive.mkdir()
    other.mkdir()
    try:
        (drive / "tuning_studies").symlink_to(other, target_is_directory=True)
    except OSError:
        # Windows often allows junctions while symlink creation requires Developer Mode.
        import os
        import subprocess

        if os.name != "nt":
            raise
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(drive / "tuning_studies"), str(other)],
            capture_output=True,
            check=True,
        )
    with pytest.raises(ValueError, match="다른 위치"):
        publish_study(drive, completed())
    assert list(Path(other).iterdir()) == []


def test_model_link_opens_exact_trial_and_clears_stale_results(tmp_path):
    report = completed(6)
    digest = publish_study(tmp_path, report)
    origin = {
        "study_id": report["study_id"],
        "study_uuid": report["study_uuid"],
        "share_digest": digest,
        "trial_number": 0,  # Rank six: available in the snapshot even outside TOP 5.
    }
    views, applied = [], Mock()

    def page():
        view = TuningWorkspace(tmp_path / "pc-b", applied, lambda: tmp_path)
        views.append(view)
        view.show(True)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            view = views[0]
            with user:
                await view.open_origin(origin)
            assert view.panel.picker.value == 0
            assert (
                json.loads(view.panel.config.text)
                == report["trials"][0]["training_settings"]
            )
            assert view.shared.value == f"{report['study_uuid']}/{digest}"
            assert len(view.panel.top.rows) == 5
            applied.assert_not_called()
            with user:
                await view.open_origin({**origin, "trial_number": 12})
            assert view.snapshot is None and not view.panel.apply.enabled
            await user.should_see("Trial #12")
            with user:
                await view.open_origin({**origin, "share_digest": "e" * 64})
            assert not view.panel.panel.visible
            await user.should_see("해당 버전의 파일을 찾을 수 없습니다.")

    asyncio.run(exercise())
