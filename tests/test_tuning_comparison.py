"""Only attribute reductions in independent test error to tuning for matched model pairs."""

import asyncio
import json
from copy import deepcopy

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_model_evaluation_ui import report

from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.model_c_data import (
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
    TARGETS,
)
from ai_backend.training.model_catalog import read_report
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.training.tuning_comparison import comparison_model
from ai_backend.ui.model_c_results import (
    comparable_flow_scores,
    comparison_panel,
    tuning_improvement,
)


def training_manifest():
    defaults = resolve_training_settings("lightgbm")
    return {
        "algorithm": "lightgbm",
        "lightgbm_version": "4.6.0",
        "region": "seoul",
        "profile": "features-base",
        "feature_columns": ["station_no"],
        "default_training_settings": defaults,
        "training_settings": defaults.copy(),
        "target_basis": RECORDED_TARGET_BASIS,
        "training_rows": dict.fromkeys(TARGETS, 3),
        "training_months": ["2024-01"],
        "validation_months": ["2024-02"],
        "datasets": [
            {
                "name": "features-base/2024-01",
                "context": "training",
                "sha256": "1" * 64,
            },
            {
                "name": "features-base/2024-02",
                "context": "validation",
                "sha256": "2" * 64,
            },
        ],
    }


def pair(base=2, tuned=1.5, *, weights=None):
    baseline, candidate = report(base, 1), report(tuned, 4)
    manifest = training_manifest()
    for index, scores in enumerate((baseline, candidate)):
        if weights is not None:
            scores["target_basis"] = manifest["target_basis"] = ESTIMATED_TARGET_BASIS
            scores["comparison_context"]["target_basis"] = ESTIMATED_TARGET_BASIS
            manifest.pop("estimated_weight", None)
            if weights[index] is not None:
                scores["estimated_weight"] = manifest["estimated_weight"] = weights[
                    index
                ]
        scores.update(
            model_training_months=["2024-01"],
            model_validation_months=["2024-02"],
            evaluation_months=["2024-03"],
        )
        scores["comparison_model"] = comparison_model(manifest)
        manifest["tuning_origin"] = {
            "study_id": "study-abc",
            "study_uuid": "7" * 32,
            "trial_number": 0,
        }
        manifest["training_settings"]["learning_rate"] = 0.07
    return baseline, candidate


@pytest.mark.parametrize(
    "base,tuned,comparable",
    [(None, 1.0, True), (0.3, 0.3, True), (None, 0.3, False), (0.3, 0.8, False)],
)
def test_tuning_gain_requires_matching_seoul_weights(base, tuned, comparable):
    first, second = pair(weights=(base, tuned))
    conditions = second["comparison_model"]["conditions"]
    assert conditions.get("estimated_weight", 1.0) == tuned
    scores, reason = comparable_flow_scores({"a": first, "b": second}, "mae")
    assert not reason and dict(scores) == {"a": 2, "b": 1.5}
    for legacy in (False, True):
        if legacy:
            # 구판 평가는 바깥쪽에만 가중치가 있다.
            for item in (first, second):
                item["comparison_model"]["conditions"].pop("estimated_weight", None)
        result, reason = tuning_improvement(first, second, "mae")
        if comparable:
            assert not reason and result["improvement_pct"] == 25
        else:
            assert result is None and "가중치" in reason


def test_gains_select_metric_keep_negative_and_handle_zero_or_missing_baseline():
    baseline, candidate = pair()
    assert tuning_improvement(candidate, baseline, "mae") == (
        {"default": 2, "tuned": 1.5, "improvement_pct": 25.0},
        "",
    )
    result, _ = tuning_improvement(baseline, candidate, "mse")
    assert result["improvement_pct"] == -300
    result, why = tuning_improvement(*pair(0, 1), "mae")
    assert result["default"] == 0 and result["improvement_pct"] is None and "0" in why
    del baseline["overall"][TARGETS[0]]["mae"]
    assert tuning_improvement(baseline, candidate, "mae")[0] is None


@pytest.mark.parametrize(
    "change",
    [
        "role",
        "library_version",
        "algorithm",
        "datasets",
        "training_rows",
        "feature_columns",
        "holdout_digest",
        "samples",
        "candidate_samples",
        "kind",
        "target_basis",
        "split",
        "selection_months",
        "unrecorded",
    ],
)
def test_incompatible_models_or_samples_do_not_show_an_improvement(change):
    baseline, candidate = pair()
    metadata = candidate["comparison_model"]
    if change in metadata["conditions"]:
        metadata["conditions"][change] = "different"
    elif change == "role":
        metadata["role"] = "default"
    elif change == "holdout_digest":
        candidate["comparison_context"]["datasets"]["2024-03"] = "b" * 64
    elif change == "samples":
        candidate["monthly"]["2024-03"][TARGETS[0]]["samples"] += 1
    elif change == "candidate_samples":
        for scores, count in ((baseline, 4), (candidate, 6)):
            for row in (scores["overall"], scores["monthly"]["2024-03"]):
                row[TARGETS[0]]["candidate_samples"] = count
    elif change == "kind":
        candidate["evaluation_kind"] = "revalidation"
    elif change == "split":
        candidate["model_validation_months"] = ["2024-03"]
    elif change == "selection_months":
        candidate["model_validation_months"] = ["2024-01", "2024-02"]
    else:
        del candidate["comparison_model"]
    result, reason = tuning_improvement(baseline, candidate, "mae")
    assert result is None and reason


def test_only_complete_evidence_of_training_settings_and_data_can_establish_default():
    manifest = training_manifest()
    assert comparison_model(manifest)["role"] == "default"
    assert (
        comparison_model({**manifest, "tuning_validation_months": ["2024-03"]}) is None
    )
    for key in (
        "training_settings",
        "default_training_settings",
        "lightgbm_version",
        "training_rows",
    ):
        assert comparison_model({k: v for k, v in manifest.items() if k != key}) is None
    manifest["datasets"].pop()
    assert comparison_model(manifest) is None
    manifest = training_manifest()
    manifest["training_settings"]["rounds"] += 1
    assert comparison_model(manifest) is None
    manifest["tuning_origin"] = {"trial_number": 0}
    assert comparison_model(manifest) is None


def test_shared_evaluation_reload_verifies_model_context_with_its_manifest(tmp_path):
    base, tuned = pair()
    path = tmp_path / "metrics.json"
    context = tuned["comparison_model"]
    manifest = {
        "region": "seoul",
        "profile": tuned["profile"],
        "target_basis": tuned["target_basis"],
        "scoring_version": FLOW_SCORING_VERSION,
        "evaluation_kind": "independent_test",
        "evaluation_months": ["2024-03"],
        "comparison_model": context,
        "datasets": [
            {"context": "test", "name": "features-base/2024-03", "sha256": "a" * 64}
        ],
    }
    path.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    path.write_text(json.dumps(tuned), encoding="utf-8")
    restored = read_report(path, "features-base")
    assert tuning_improvement(base, restored, "mae")[0]["improvement_pct"] == 25.0
    mixed = deepcopy(tuned)
    mixed["comparison_model"]["role"] = "default"
    path.write_text(json.dumps(mixed), encoding="utf-8")
    assert "comparison_model" not in read_report(path, "features-base")


def test_comparison_ui_shows_baseline_tuned_and_metric_dependent_gain():
    base, tuned = pair()

    def page():
        comparison_panel({"A": base, "B": tuned}, {"A": "A 모델", "B": "B 모델"})

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            [records] = user.find(kind=ui.select, content="비교할 평가 기록").elements
            with user:
                records.set_value(["B", "A"])
            await user.should_see("오차 개선율 +25.00%")
            [metric] = user.find(marker="comparison-metric").elements
            with user:
                metric.set_value("mse")
            await user.should_see("오차 개선율 -300.00%")

    asyncio.run(interact())


@pytest.mark.parametrize(
    ("digest", "connected", "link"),
    [
        ("a" * 64, True, True),
        ("bad", True, False),
        ("a" * 64, False, False),
    ],
)
def test_open_origin_uses_exact_saved_trial_and_shared_snapshot(
    tmp_path, monkeypatch, digest, connected, link
):
    from ai_backend.training.model_catalog import read_model_run
    from ai_backend.training.run_history import Operator
    from ai_backend.ui import model_validation

    folder = tmp_path / "run-demo"
    folder.mkdir()
    files = {target: f"{target}.txt" for target in TARGETS}
    for name in files.values():
        (folder / name).write_text("model", encoding="utf8")
    origin = {
        "study_id": "study-a",
        "study_uuid": "a" * 32,
        "trial_number": 1,
        "share_digest": digest,
    }
    manifest = {
        **training_manifest(),
        "run_id": folder.name,
        "models": files,
        "tuning_origin": origin,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    model = read_model_run(folder, "로컬")
    monkeypatch.setattr(
        model_validation,
        "scan_validation_sources",
        lambda *_, region: ([model], 0, {}, {}),
    )
    calls = []

    async def open_origin(selected):
        calls.append(selected)
        ui.label("원본 열림")

    def page():
        model_validation.validation_workspace(
            tmp_path,
            tmp_path,
            lambda: tmp_path if connected else None,
            Operator("tester", "테스터"),
            open_tuning_origin=open_origin,
        )

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="모델 새로고침").click()
            await user.should_see(model.label)
            user.find(kind=ui.button, content=model.label).click()
            await user.should_see("원본 Study · study-a · Trial #1")
            if link:
                user.find(marker="open-origin-study").click()
                await user.should_see("원본 열림")
                assert calls == [origin]
            else:
                await user.should_not_see(marker="open-origin-study")

    asyncio.run(interact())
