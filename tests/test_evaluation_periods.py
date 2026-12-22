import json
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest
from test_model_c_training import make_training_fixture

from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    LEGACY_ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.evaluate_model_c import evaluate_saved_model, evaluation_months
from ai_backend.training.model_catalog import ModelRun, read_model_run
from ai_backend.training.run_history import read_run_export
from ai_backend.training.train_model_c import Selection, train_model_c


def april_from_march(third: Path) -> Path:
    fourth = third.with_name("2024-04")
    fourth.mkdir()
    with duckdb.connect() as db:
        for filename in ("targets.parquet", "features.parquet"):
            db.sql(
                "SELECT * REPLACE (prediction_at_kst + INTERVAL '1 month' AS prediction_at_kst) "
                "FROM read_parquet(?)",
                params=[str(third / filename)],
            ).write_parquet(str(fourth / filename))
    (fourth / "manifest.json").write_bytes((third / "manifest.json").read_bytes())
    return fourth


def test_only_months_after_model_selection_qualify_as_independent_test() -> None:
    run = ModelRun(
        Path("run-example"),
        "local",
        "lightgbm",
        "features-base",
        ("station_no",),
        ("2024-01",),
        ("2024-02",),
        {},
        {"tuning_validation_months": ["2024-03"]},
    )
    available = {"2024-02", "2024-03", "2024-04"}
    assert evaluation_months(run, "2024-02", "2024-03", available) == (
        "2024-02",
        "2024-03",
    )
    assert evaluation_months(
        run, "2024-04", "2024-04", {"2024-04"}, "independent_test"
    ) == ("2024-04",)
    for overlapping in ("2024-02", "2024-03"):
        with pytest.raises(ValueError, match="2024-03"):
            evaluation_months(
                run, overlapping, "2024-04", available, "independent_test"
            )
    with pytest.raises(ValueError, match="학습셋이 없는 월"):
        evaluation_months(
            run, "2024-04", "2024-06", {"2024-04", "2024-06"}, "independent_test"
        )
    with pytest.raises(ValueError, match="평가 구분"):
        evaluation_months(run, "2024-04", "2024-04", available, "invalid")

    # Earlier exact refits may only carry the original Study's nested months.
    old_refit = replace(
        run, manifest={"tuning_origin": {"validation_months": ["2024-03"]}}
    )
    with pytest.raises(ValueError, match="2024-03"):
        evaluation_months(
            old_refit, "2024-03", "2024-03", available, "independent_test"
        )

    legacy = replace(run, validation_months=(), manifest={})
    assert evaluation_months(legacy, "2024-02", "2024-02", available) == ("2024-02",)
    for unknown in (legacy, replace(run, training_months=())):
        with pytest.raises(ValueError, match="검증 월 기록"):
            evaluation_months(
                unknown, "2024-04", "2024-04", available, "independent_test"
            )


def test_reused_trial_month_is_preserved_when_final_validation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    folder = train_model_c(
        datasets,
        tmp_path / "models",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        rounds=2,
        tuning_validation_months=("2024-03",),
        tracking_dir=tmp_path / "tracking",
        share_drive=drive,
    )
    remote = drive / "models" / "lightgbm" / folder.name
    for location in (folder, remote):
        model = read_model_run(location, "local" if location == folder else "Drive")
        assert model.validation_months == ("2024-02",)
        assert model.manifest["tuning_validation_months"] == ["2024-03"]
        assert "tuning_origin" not in model.manifest
        params = read_run_export(location)["params"]
        assert params["tuning_validation_months"] == "2024-03"
        assert params["validation_months"] == "2024-02"

    shared = read_model_run(remote, "Drive")
    march = evaluate_saved_model(shared, datasets, "2024-03", "2024-03")
    assert march["evaluation_kind"] == "revalidation"
    assert march["model_validation_months"] == ["2024-02", "2024-03"]
    with pytest.raises(ValueError, match="2024-03"):
        evaluate_saved_model(
            shared, datasets, "2024-03", "2024-03", evaluation_kind="independent_test"
        )
    april_from_march(datasets / shared.profile / "2024-03")
    april = evaluate_saved_model(
        shared, datasets, "2024-04", "2024-04", evaluation_kind="independent_test"
    )
    assert april["evaluation_months"] == ["2024-04"]
    assert april["selection_score"] is not None


def test_independent_test_records_only_future_data_as_test_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    models, tracking, drive = [
        tmp_path / name for name in ("models", "tracking", "drive")
    ]
    drive.mkdir()
    folder = train_model_c(
        datasets,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        rounds=2,
        selection_metric="rmse",
        tracking_dir=tracking,
    )
    model = read_model_run(folder, "local")
    with pytest.raises(ValueError, match="마지막 검증 월"):
        evaluate_saved_model(
            model, datasets, "2024-02", "2024-03", evaluation_kind="independent_test"
        )

    report = evaluate_saved_model(
        model,
        datasets,
        "2024-03",
        "2024-03",
        evaluation_kind="independent_test",
        record_to=models,
        tracking_dir=tracking,
        share_drive=drive,
    )
    assert report["evaluation_kind"] == "independent_test"
    assert report["evaluation_months"] == ["2024-03"]
    assert report["model_training_months"] == ["2024-01"]
    assert report["model_validation_months"] == ["2024-02"]
    assert report["selection_metric"] == "rmse"
    assert set(report["monthly"]) == {"2024-03"}
    # 마지막 날 23:20 표본은 30분 평가에만 쓰고, 60분 누적에는 섞지 않는다.
    assert report["overall"]["rental_0_30"]["samples"] == 265
    assert report["overall"]["rental_30_60"]["samples"] == 220
    assert report["overall"]["rental_0_60"]["samples"] == 220
    assert not report["record_warning"]
    local_record = models / "evaluations" / model.identity / report["evaluation_id"]
    manifest = json.loads((local_record / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluation_kind"] == report["evaluation_kind"]
    assert manifest["evaluation_months"] == report["evaluation_months"]
    assert manifest["model_validation_months"] == report["model_validation_months"]
    assert manifest["region"] == model.manifest["region"]
    assert manifest["scoring_version"]
    assert "validation_months" not in manifest
    [dataset] = manifest["datasets"]
    assert dataset["context"] == "test" and dataset["name"].endswith("/2024-03")

    assert report["comparison_context"]["datasets"] == {"2024-03": dataset["sha256"]}
    assert report["comparison_context"]["region"] == manifest["region"]

    export = read_run_export(local_record)
    [test_input] = export["inputs"]["dataset_inputs"]
    assert {"key": "mlflow.data.context", "value": "test"} in test_input["tags"]
    assert export["params"]["evaluation_kind"] == "independent_test"
    assert export["params"]["evaluation_months"] == "2024-03"
    assert export["params"]["model_validation_months"] == "2024-02"
    assert export["params"]["selection_metric"] == "rmse"
    assert "validation_months" not in export["params"]
    for key in ("mae", "wape", "r2", "bias", "candidate_samples"):
        assert f"test/rental_0_30/{key}" in export["metrics"]
        assert f"test/pooled_flows/{key}" in export["metrics"]
    assert "validation/rental_0_30/mae" not in export["metrics"]

    # A changed tuning history must not allow the selected model to test on a reused month.
    updated = {**model.manifest, "tuning_validation_months": ["2024-03"]}
    (folder / "manifest.json").write_text(json.dumps(updated), encoding="utf-8")
    with pytest.raises(ValueError, match="모델 파일이 변경"):
        evaluate_saved_model(
            model, datasets, "2024-03", "2024-03", evaluation_kind="independent_test"
        )

    # An older bundle still supports ordinary revalidation without an evaluation run.
    legacy = {
        key: value
        for key, value in model.manifest.items()
        if key not in ("region", "selection_metric", "validation_months")
    }
    (folder / "manifest.json").write_text(json.dumps(legacy), encoding="utf-8")
    legacy_run = read_model_run(folder, "local")
    legacy_report = evaluate_saved_model(legacy_run, datasets, "2024-02", "2024-02")
    assert legacy_report["evaluation_kind"] == "revalidation"
    assert legacy_report["selection_metric"] == "mae"
    assert legacy_report["comparison_context"]["region"] is None
    assert set(legacy_report["comparison_context"]["datasets"]) == {"2024-02"}


def test_independent_test_requires_one_known_matching_target_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    model = read_model_run(
        train_model_c(
            datasets,
            tmp_path / "models",
            Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
            rounds=2,
            tracking_dir=tmp_path / "tracking",
        ),
        "local",
    )
    third = datasets / model.profile / "2024-03"
    fourth = april_from_march(third)
    marker = fourth / "manifest.json"
    for basis, match in [
        (None, "확인할 수 없는 월"),
        (CONFIRMED_TARGET_BASIS, "정답 기준이 다른 월"),
    ]:
        marker.write_text(json.dumps({"target_basis": basis}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            evaluate_saved_model(
                model,
                datasets,
                "2024-03",
                "2024-04",
                evaluation_kind="independent_test",
            )
        report = evaluate_saved_model(model, datasets, "2024-03", "2024-04")
        assert report["overall"]["rental_0_30"]["mae"] is not None
        assert report["selection_score"] is None
        assert report["selection_unavailable_reason"]
        assert "pooled_flows" not in report
        assert set(report["target_averages"]["overall"].values()) == {None}

    assert model.manifest["target_basis"] == RECORDED_TARGET_BASIS
    with pytest.raises(ValueError, match="저장 모델의 정답 기준"):
        evaluate_saved_model(
            model, datasets, "2024-04", "2024-04", evaluation_kind="independent_test"
        )


def test_legacy_estimated_model_requires_retraining_for_independent_test():
    run = ModelRun(
        Path("run-example"), "local", "lightgbm", "features-base", ("station_no",),
        ("2024-01",), ("2024-02",), {}, {"target_basis": LEGACY_ESTIMATED_TARGET_BASIS},
    )
    for legacy in (run, replace(run, profile="features-base-estimated_zero_v1", manifest={})):
        with pytest.raises(ValueError, match="v1 모델.*독립 테스트.*v2"):
            evaluation_months(legacy, "2024-03", "2024-03", {"2024-03"}, "independent_test")
