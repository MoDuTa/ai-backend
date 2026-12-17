"""Exercise real Model C tuning against a fixed chronological split."""

from collections import Counter
from itertools import batched
from unittest.mock import Mock

import optuna
import pytest
from test_model_c_training import make_training_fixture

from ai_backend.training import model_c_preparation
from ai_backend.training import train_model_c as model_training
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.catboost_adapter import _run_worker
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.train_model_c import Selection
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space


@pytest.mark.parametrize(
    "worker_fault", [False, True], ids=["bad-candidate", "broken-worker"]
)
def test_catboost_study_classifies_subprocess_errors(
    tmp_path, monkeypatch, worker_fault
):
    datasets, _ = make_training_fixture(tmp_path)
    fit = model_training.fit_catboost_regressor
    attempted = []

    def fit_with_first_error(data, target, rounds, params, progress):
        attempted.append(target)
        if len(attempted) == 1:
            if worker_fault:
                # No request.json: worker initialization really exits abnormally.
                _run_worker(tmp_path, target, progress, None)
            params = {**params, "loss_function": "InvalidCandidateLoss"}
        return fit(data, target, rounds, params, progress)

    monkeypatch.setattr(model_training, "fit_catboost_regressor", fit_with_first_error)
    args = (
        datasets,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        build_tuning_space(
            "catboost", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
    )
    if worker_fault:
        with pytest.raises(RuntimeError, match="request.json"):
            tuning.tune_model_c(*args, n_trials=2)
        assert attempted == [TARGETS[0]]
    else:
        study = tuning.tune_model_c(*args, n_trials=2)
        failed, completed = study.trials
        assert failed.state.name == "FAIL" and not failed.user_attrs.get("interrupted")
        assert "InvalidCandidateLoss" in failed.user_attrs["error"]
        assert completed.state.name == "COMPLETE"
        assert attempted == [TARGETS[0], *TARGETS]


@pytest.mark.parametrize(
    ("algorithm", "trial_count", "metric"),
    [
        ("lightgbm", 3, "mse"),
        ("xgboost", 1, "rmse"),
        ("catboost", 1, "mae"),
        ("random_forest", 2, "rmse"),
    ],
)
def test_study_reuses_preparation_and_trains_exactly_four_models_per_trial(
    tmp_path, monkeypatch, algorithm, trial_count, metric
):
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    # March is present in the catalog, but is held out for independent testing.
    # Invalid Parquet makes any attempt to score or stage this period fail.
    held_out = datasets / selection.profile / "2024-03"
    for filename in ("features.parquet", "targets.parquet"):
        (held_out / filename).write_bytes(b"independent-test-data-must-stay-unread")

    prepare = Mock(wraps=tuning.prepare_model_c_data)
    stage = Mock(wraps=model_c_preparation.stage_month)
    adapter_name = f"fit_{algorithm}_regressor"
    fit = Mock(wraps=getattr(model_training, adapter_name))
    monkeypatch.setattr(tuning, "prepare_model_c_data", prepare)
    monkeypatch.setattr(model_c_preparation, "stage_month", stage)
    monkeypatch.setattr(model_training, adapter_name, fit)
    space = build_tuning_space(
        algorithm,
        objectives=[
            {
                "lightgbm": "regression_l1",
                "xgboost": "reg:squarederror",
                "catboost": "RMSE",
                "random_forest": "absolute_error",
            }[algorithm]
        ],
        ranges={"rounds": [1, 3]},
        fixed_settings={"num_threads": 1},
    )
    study = tuning.tune_model_c(
        datasets,
        selection,
        space,
        n_trials=trial_count,
        selection_metric=metric,
        sampler="random",
        seed=42,
    )
    # Producing a summary or selecting the best trial must not perform a final refit.
    summary = tuning.study_summary(study)
    assert len(summary["trials"]) == len(summary["ranking"]) == trial_count
    prepare.assert_called_once()
    assert Counter(call.args[3] for call in stage.call_args_list) == {
        "2024-01": 1,
        "2024-02": 1,
    }
    assert fit.call_count == trial_count * len(TARGETS)
    assert len({id(call.args[0]) for call in fit.call_args_list}) == 1

    info = study.user_attrs
    if algorithm == "random_forest":
        from importlib.metadata import version

        assert info["algorithm_version"] == version("scikit-learn")
    assert info["planned_trial_fits"] == trial_count * 4
    assert info["final_refit_fits"] == 4
    assert info["training_months"] == ["2024-01"] and info["validation_months"] == [
        "2024-02"
    ]
    assert info["selection_metric"] == metric
    assert {ref["context"]: ref["name"] for ref in info["datasets"]} == {
        "training": "features-base/2024-01",
        "validation": "features-base/2024-02",
    }
    assert all(len(ref["sha256"]) == 64 for ref in info["datasets"])

    for trial, target_fits in zip(
        study.trials, batched(fit.call_args_list, len(TARGETS)), strict=True
    ):
        assert trial.state == optuna.trial.TrialState.COMPLETE
        assert [call.args[1] for call in target_fits] == list(TARGETS)
        settings = trial.user_attrs["training_settings"]
        assert settings == resolve_training_settings(algorithm, settings)
        for call in target_fits:
            assert {**call.args[3], "rounds": call.args[2]} == settings
        validation = trial.user_attrs["validation"]
        assert set(validation["monthly"]) == {"2024-02"}
        values = validation["overall"]
        assert [values[target]["samples"] for target in TARGETS] == [301, 301, 250, 300]
        expected = sum(values[target][metric] for target in TARGETS) / len(TARGETS)
        assert trial.value == pytest.approx(expected)
        assert trial.value == validation["selection_score"]
    assert study.best_value == min(trial.value for trial in study.trials)


def test_refit_rejects_mismatched_settings_labels_and_dataset_versions(
    tmp_path, monkeypatch
):
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    study = tuning.tune_model_c(
        datasets,
        selection,
        build_tuning_space(
            "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
        ),
        n_trials=1,
        sampler="random",
    )
    report = tuning.study_summary(study)
    origin = trial_origin(report, 0)
    with pytest.raises(ValueError, match="추천 Trial"):
        trial_origin(report, 100)
    with pytest.raises(ValueError, match="체크섬"):
        trial_origin({**report, "share_digest": "0" * 64}, 0)
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.setattr(
        model_training,
        "_fit_targets",
        lambda *args, **kw: pytest.fail("입력 변경 후 모델 학습"),
    )
    datasets_with_changed_hash = [
        {**origin["datasets"][0], "sha256": "c" * 64},
        *origin["datasets"][1:],
    ]
    for changed in (
        {"training_settings": {**origin["training_settings"], "rounds": 3}},
        {"target_basis": "another-definition"},
        {"datasets": datasets_with_changed_hash},
    ):
        with pytest.raises(ValueError, match="원본 Study·Trial"):
            model_training.train_model_c(
                datasets,
                tmp_path / "models",
                selection,
                settings=origin["training_settings"],
                tracking_dir=tmp_path / "tracking",
                tuning_origin={**origin, **changed},
            )
    assert not list((tmp_path / "models").glob("run-*"))


@pytest.mark.parametrize(
    "all_fail", [False, True], ids=["recover-next-trial", "no-ranked-trials"]
)
def test_invalid_trial_settings_do_not_rank_or_abort_the_remaining_trials(
    tmp_path, monkeypatch, all_fail
):
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
    )
    original_sample = type(space).sample

    def simulate_invalid_candidate(self, trial):
        settings = original_sample(self, trial)
        if all_fail or trial.number == 0:
            settings["rounds"] = 0
        return settings

    monkeypatch.setattr(type(space), "sample", simulate_invalid_candidate)
    study = tuning.tune_model_c(datasets, selection, space, n_trials=2)
    summary = tuning.study_summary(study)
    failures = [trial for trial in summary["trials"] if trial["state"] == "FAIL"]
    assert all(
        "rounds" in trial["error"] and trial["score"] is None for trial in failures
    )
    assert [trial["number"] for trial in failures] == ([0, 1] if all_fail else [0])
    if all_fail:
        assert summary["trial_counts"] == {"FAIL": 2} and not summary["ranking"]
    else:
        assert summary["trial_counts"] == {"FAIL": 1, "COMPLETE": 1}
        assert summary["ranking"] == [{"trial": 1, "score": study.trials[1].value}]
