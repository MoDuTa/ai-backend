"""타슈 탐색 CLI와 추천 설정의 지역 경계를 검사한다."""

import json
import sys

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import monthly as monthly  # noqa: PLC0414

from ai_backend.training import tune_model_c
from ai_backend.training.train_model_c import Selection, load_refit_settings
from ai_backend.training.tuning_context import TuningContext
from ai_backend.training.tuning_space import tuning_space_from_config


def test_regional_cli_resume_and_show(monthly, tmp_path, monkeypatch, capsys):
    storage = tmp_path / "optuna"
    space = tuning_space_from_config(
        "lightgbm", {"ranges": {"rounds": [1, 2]}, "fixed_settings": {"num_threads": 1}}
    )
    context = TuningContext("daejeon")
    study = tune_model_c.tune_model_c(
        monthly.datasets,
        Selection("features-base", ("2025-06",), "2025-07", "2025-07"),
        space,
        region="daejeon",
        n_trials=2,
        storage_dir=storage,
        study_name="test-1",
        on_trial_end=lambda current, _: current.stop(),
    )
    assert study.user_attrs["status"] == "PARTIAL"
    with pytest.raises(FileNotFoundError):
        TuningContext().local(storage, "test-1")
    args = [
        "tune_model_c",
        "--region",
        "daejeon",
        "--storage-dir",
        str(storage),
        "--dataset-dir",
        str(monthly.output),
        "--no-mlflow",
    ]
    capsys.readouterr()
    with prefect_test_harness():
        monkeypatch.setattr(sys, "argv", [*args, "--resume", "test-1"])
        tune_model_c.main()
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["status"] == "COMPLETE" and len(resumed["trials"]) == 2
    monkeypatch.setattr(
        sys,
        "argv",
        [*args, "--show-study", "test-1", "--share-drive", str(monthly.drive)],
    )
    tune_model_c.main()
    report = json.loads(capsys.readouterr().out)
    assert (
        report["region"] == "daejeon" and report["study_uuid"] == resumed["study_uuid"]
    )
    assert (
        context.shared(monthly.drive, report["study_uuid"], report["share_digest"])[
            "ranking"
        ]
        == resumed["ranking"]
    )
    with pytest.raises(ValueError, match="지역"):
        TuningContext().check(report)
    with pytest.raises(ValueError, match="대전"):
        context.check({**report, "validation_months": ["2026-01"]})


@pytest.mark.parametrize("early", [False, True])
def test_daejeon_study_resume_requires_same_groups_and_experiment(monthly, tmp_path, early):
    space = tuning_space_from_config(
        "lightgbm", {"ranges": {"rounds": [1, 2]}, "fixed_settings": {"num_threads": 1}}
    )
    link = {"experiment_id": "experiment-1", "group_id": "compare"}

    def search(**options):
        return tune_model_c.tune_model_c(
            monthly.datasets,
            Selection("features-base", ("2025-06",), "2025-07", "2025-07"),
            space,
            region="daejeon",
            n_trials=1,
            storage_dir=tmp_path / "optuna",
            study_name="selection",
            **options,
        )

    study = search(
        training_features=(), workflow_experiment=link,
        tuning_options={"early_stopping": {}} if early else None,
    )
    if early:
        assert len(study.trials[0].user_attrs["best_rounds_by_target"]) == 4
    assert study.user_attrs["training_features"] == []
    with pytest.raises(ValueError, match="training_features"):
        search(resume=True, workflow_experiment=link)
    with pytest.raises(ValueError, match="workflow_experiment"):
        search(
            resume=True,
            training_features=(),
            workflow_experiment={**link, "group_id": "other"},
        )
    resumed = search(resume=True, training_features=(), workflow_experiment=link)
    assert resumed.user_attrs["study_uuid"] == study.user_attrs["study_uuid"]
    assert len(resumed.trials) == 1


def test_copy_keeps_region_and_excluded_months(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "region": "daejeon",
                "training_settings": {"rounds": 2},
                "tuning_validation_months": ["2025-07"],
            }
        ),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="지역"):
        load_refit_settings(path)
    assert load_refit_settings(path, region="daejeon") == (
        {"rounds": 2},
        ("2025-07",),
        False,
    )
