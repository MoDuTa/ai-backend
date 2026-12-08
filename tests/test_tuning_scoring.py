from pathlib import Path

import pytest
from test_model_c_training import make_training_fixture

from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.training import model_c_metrics
from ai_backend.training.model_c_metrics import FLOW_TARGETS, SELECTION_METRICS
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.train_model_c import fit_model_c, score_model_c


def test_trial_scores_match_full_evaluation_without_inventory_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets, inventory = make_training_fixture(tmp_path)
    profile = "features-base"
    with prepare_model_c_data(
        datasets,
        profile,
        output_profiles(datasets)[profile],
        ("2024-01",),
        ("2024-02", "2024-03"),
        threads=1,
    ) as data:
        models = fit_model_c(data, rounds=3, threads=1, report=lambda _: None)
        full = score_model_c(data, models, threads=1, inventory_dir=inventory)
        assert full["overall"]["inventory_60"]["samples"] > 0
        assert (
            full["overall"]["rental_0_30"]["samples"]
            != full["overall"]["rental_30_60"]["samples"]
        )

        def unexpected_inventory_query(*args, **kwargs):
            pytest.fail(
                "Trial scoring must skip inventory reads and historical baselines"
            )

        monkeypatch.setattr(
            model_c_metrics, "score_inventory", unexpected_inventory_query
        )
        monkeypatch.setattr(model_c_metrics, "load_history", unexpected_inventory_query)
        for metric in SELECTION_METRICS:
            trial = score_model_c(
                data,
                models,
                threads=1,
                selection_metric=metric,
                include_inventory=False,
                inventory_dir=inventory,
                drive_root=tmp_path,
            )
            assert trial["selection_metric"] == metric
            assert (
                trial["selection_score"] == full["target_averages"]["overall"][metric]
            )
            assert trial["target_averages"] == full["target_averages"]
            assert trial["overall"] == {
                key: full["overall"][key] for key in FLOW_TARGETS
            }
            assert trial["monthly"] == {
                month: {key: row[key] for key in FLOW_TARGETS}
                for month, row in full["monthly"].items()
            }
            assert "inventory_comparison" not in trial
            assert "inventory_notes" not in trial
