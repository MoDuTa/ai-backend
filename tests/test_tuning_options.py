"""Fast mode, legacy snapshots and the shared UI / Prefect settings contract."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import optuna
import pytest
from test_model_c_training import make_training_fixture
from test_study_sharing import completed

from ai_backend.flows import tuning_pipeline
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training import study_sharing, tuning_storage
from ai_backend.training import tune_model_c as tuning
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_control import StopMode, read_stop, request_stop
from ai_backend.training.tuning_options import (
    FAST,
    make_sampler,
    resolve_tuning_options,
    saved_tuning_options,
    search_budget,
)
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_progress import TuningRuntime
from ai_backend.training.tuning_space import (
    build_tuning_space,
    tuning_space_from_config,
)
from ai_backend.training.tuning_storage import _configure
from ai_backend.ui.training_settings_state import TrainingSettingsState


@pytest.mark.parametrize("minutes,models", [(30, 2), (60, 4), (120, 6)])
def test_preset_matches_reference_and_preserves_default(minutes, models):
    count = PredictionHorizon(minutes).model_count
    assert count == models
    reference = Path(__file__).parent / "fixtures/lightgbm-fast-space.json"
    standard = resolve_tuning_options("lightgbm")
    assert standard.to_dict() == {
        "version": 2,
        "preset": "standard",
        "tpe_startup_trials": None,
        "early_stopping": None,
        "pruning": None,
        "monitor": None,
    }
    fast = resolve_tuning_options("lightgbm", {"preset": FAST})
    assert fast.tpe_startup_trials == 2
    raw = json.loads(reference.read_text(encoding="utf-8"))
    assert fast.space("lightgbm").to_dict() == {"choices": {}, **raw}
    assert fast.space("lightgbm") == tuning_space_from_config("lightgbm", raw)
    assert standard.space("lightgbm") == build_tuning_space("lightgbm")
    for options, trials, high in ((standard, 20, 1500), (fast, 5, 300)):
        assert options.default_trials == trials
        budget = search_budget(options.space("lightgbm"), trials, count)
        assert f"최대 {trials * models}회 학습" in budget
        assert f"{trials * models * high:,}회" in budget
        assert f"재학습 {models}회 별도" in budget


@pytest.mark.parametrize(
    "raw",
    [
        {"version": 1},
        {"version": 3},
        {"version": 2.0},
        {"preset": "unknown"},
        {"early_stopping": True},
        {"monitor": {}},
        {"pruning": {"enabled": True}},
        {"tpe_startup_trials": -1},
        {"tpe_startup_trials": False},
        {"tpe_startup_trials": 1.5},
        {"tpe_startup_trials": "2"},
        {"n_trials": 3},
    ],
)
def test_unsupported_settings_are_rejected(raw):
    with pytest.raises(ValueError):
        resolve_tuning_options("lightgbm", raw)
    with pytest.raises(ValueError):
        tuning_space_from_config("lightgbm", raw)


@pytest.mark.parametrize("algorithm", ["xgboost", "catboost", "random_forest"])
def test_fast_is_lightgbm_only(algorithm):
    with pytest.raises(ValueError, match="LightGBM"):
        resolve_tuning_options(algorithm, {"preset": FAST})


def test_sampler_defaults_warning_and_random(monkeypatch):
    default = resolve_tuning_options("lightgbm")
    assert "10개" in default.startup_notice("tpe", 5)
    assert not default.startup_notice("random", 1)
    explicit = resolve_tuning_options("lightgbm", {"tpe_startup_trials": 2})
    assert explicit.startup_notice("tpe", 2) and not explicit.startup_notice("tpe", 3)
    with pytest.raises(ValueError, match="TPE"):
        resolve_tuning_options("lightgbm", explicit.to_dict(), sampler="random")
    tpe, random = Mock(), Mock()
    monkeypatch.setattr(optuna.samplers, "TPESampler", tpe)
    monkeypatch.setattr(optuna.samplers, "RandomSampler", random)
    make_sampler("random", 42, default)
    random.assert_called_once_with(seed=42)
    make_sampler("tpe", 42, default)
    tpe.assert_called_once_with(seed=42)
    make_sampler("tpe", 2**32 - 1, explicit, offset=3)
    tpe.assert_called_with(seed=2, n_startup_trials=2)


def test_edited_space_and_startup_survive_sqlite_resume_and_share(
    tmp_path, monkeypatch
):
    datasets, _ = make_training_fixture(tmp_path)
    state = TrainingSettingsState()
    state.set_mode("optuna")
    state.set_preset({"preset": FAST})
    state.startup_input = "1"
    state.trial_input = "2"
    state.tuning_draft["ranges"]["rounds"].update(low=1, high=2)
    restored = TrainingSettingsState.from_tab(state.tab_snapshot())
    assert restored.tuning_options() == state.tuning_options()
    assert restored.tuning_space() == state.tuning_space()
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")

    def run(**kwargs):
        return tuning.tune_model_c(
            datasets,
            selection,
            restored.tuning_space(),
            storage_dir=tmp_path / "db",
            study_name="edited",
            **kwargs,
        )

    first = run(
        n_trials=2,
        tuning_options=restored.tuning_options(),
        selection_metric="rmse",
        timeout_seconds=60,
        on_trial_end=lambda study, _: study.stop(),
    )
    assert first.sampler._n_startup_trials == 1
    first.ask()  # interrupted attempts still count toward the sampler offset
    with pytest.raises(ValueError, match="tuning_options"):
        run(resume=True, tuning_options={"preset": FAST})
    with pytest.raises(ValueError, match="목표"):
        run(resume=True, n_trials=1)
    sampler = Mock(wraps=make_sampler)
    monkeypatch.setattr(tuning_storage, "make_sampler", sampler)
    resumed = run(resume=True)
    assert sampler.call_args.kwargs["offset"] == 2
    report = tuning.study_summary(resumed)
    assert resumed.sampler._n_startup_trials == 1
    assert report["study_uuid"] == first.user_attrs["study_uuid"]
    assert report["trial_counts"] == {"COMPLETE": 2, "INTERRUPTED": 1}
    assert report["timeout_seconds"] == 60 and report["selection_metric"] == "rmse"
    assert report["search_space"] == state.tuning_space().to_dict()
    assert report["resume_code_version"] == report["code_version"]
    assert report["tuning_options"] == restored.tuning_options()
    assert all(
        t["training_settings"]["objective"] == "regression"
        for t in report["trials"]
        if t["state"] == "COMPLETE"
    )
    digest = study_sharing.publish_study(tmp_path, {**report, "runtime": "private"})
    shared = study_sharing.read_shared_study(tmp_path, report["study_uuid"], digest)
    assert "runtime" not in shared and "resume_code_version" not in shared
    assert shared["tuning_options"] == report["tuning_options"]
    assert trial_origin(shared, 0) == trial_origin(report, 0)
    assert shared["ranking"] == report["ranking"]
    folder = tmp_path / "tuning_studies" / report["study_uuid"] / digest
    assert json.loads((folder / "study.json").read_bytes())["format_version"] == 2
    with pytest.raises(ValueError):
        study_sharing.publish_study(tmp_path, {**report, "local_only": True})
    with pytest.raises(ValueError, match="버전"):
        study_sharing.study_snapshot_digest(
            {**report, "tuning_options": {"version": 3}}
        )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("mode", [StopMode.AFTER_TRIAL, StopMode.IMMEDIATE])
def test_fast_study_restores_budget_and_settings_after_local_stop(
    tmp_path, region, mode, monkeypatch
):
    from test_model_c_period_evidence import make_inputs

    datasets = tmp_path / "sets"
    make_inputs(datasets, region)
    runtime = TuningRuntime(tmp_path, "fast", region=region)
    controls = resolve_tuning_options("lightgbm", {"preset": FAST, "tpe_startup_trials": 1})
    edited = controls.space("lightgbm").to_dict()
    edited["ranges"]["rounds"].update(low=1, high=2)
    edited["fixed_settings"]["num_threads"] = 1
    events = []
    inputs = {
        "dataset_dir": datasets,
        "selection": Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120),
        "region": region,
        "study_name": "fast",
        "storage_dir": tmp_path,
        "space": controls.space("lightgbm", edited),
        "on_progress": events.append,
    }

    def stop_second(message):
        if message.startswith("Trial 1 시작"):
            request_stop(runtime, runtime.active(), mode=mode)

    first = tuning.tune_model_c(
        **inputs, n_trials=3, tuning_options=controls.to_dict(), progress=stop_second
    )
    before = tuning.study_summary(first)
    event, timings = runtime.read_snapshot(before["study_uuid"])
    pending = 2 if mode == StopMode.IMMEDIATE else 1
    assert event == events[-1] and event.status == "PARTIAL" and event.model_count == 6
    assert event.remaining == before["remaining_trials"] == pending
    assert timings["trials"][1]["state"] == (
        "INTERRUPTED" if mode == StopMode.IMMEDIATE else "COMPLETE"
    )
    stop = read_stop(runtime, event.key)
    assert stop.closed and stop.stop_acknowledged and stop.mode == mode

    sampler = Mock(wraps=make_sampler)
    monkeypatch.setattr(tuning_storage, "make_sampler", sampler)
    resumed = tuning.tune_model_c(**inputs, resume=True)
    after = tuning.study_summary(resumed)
    assert sampler.call_args.kwargs["offset"] == 2  # both attempts affect the seed
    assert resumed.sampler._n_startup_trials == 1
    assert after["tuning_options"] == controls.to_dict() and after["search_space"] == edited
    assert after["study_uuid"] == before["study_uuid"]
    assert after["trials"][:2] == before["trials"]
    assert after["status"] == "COMPLETE" and after["remaining_trials"] == 0
    assert len(after["trials"]) == 2 + pending
    assert events[-1].execution_id != event.execution_id and events[-1].succeeded == 3
    assert not read_stop(runtime, events[-1].key).stop_acknowledged
    digest = study_sharing.publish_study(tmp_path, after)
    shared = study_sharing.read_shared_study(tmp_path, after["study_uuid"], digest, region=region)
    assert shared["tuning_options"] == controls.to_dict()
    assert not {"execution_id", "attempt", "stop_acknowledged", "stop_requested"} & shared.keys()


@pytest.mark.parametrize(
    "revision", [None, "95a8ebaa", "67ba3746", "ae20b3e9", "dirty"]
)
def test_legacy_compatibility_and_no_evidence_backfill(revision):
    study = optuna.create_study()
    current = {"commit": "1" * 40, "dirty": False}
    old = (
        current
        if revision is None
        else {"commit": revision, "dirty": revision == "dirty"}
    )
    attrs = {
        "region": "daejeon",
        "n_trials": 2,
        "target_basis": "recorded",
        "code_version": old,
        "local_only": True,
    }
    _configure(study, attrs, resume=False)
    study.tell(study.ask(), 1.0)
    before = study.user_attrs
    request = {
        **attrs,
        "max_minutes": 60,
        "target_boundaries": ["new"],
        "code_version": current,
        "target_policy": "A",
        "target_policy_version": "v1",
    }
    del request["local_only"]
    if revision:
        with pytest.raises(ValueError, match="code_version"):
            _configure(study, request, resume=True)
        assert study.user_attrs == before
    else:
        _configure(study, request, resume=True)
        assert study.user_attrs["resume_code_version"] == current
    assert saved_tuning_options(study.user_attrs).version == 1
    assert "target_policy" not in study.user_attrs
    assert "target_boundaries" not in study.user_attrs
    assert "tuning_options" not in study.user_attrs
    assert study.user_attrs["local_only"] and study.user_attrs["code_version"] == old


@pytest.mark.parametrize(
    "version",
    [None, {}, {"commit": None, "dirty": None}, {"commit": "1" * 40, "dirty": True}],
)
def test_legacy_unverifiable_revision_cannot_mix_trials(version):
    study = optuna.create_study()
    attrs = {"n_trials": 1}
    if version is not None:
        attrs["code_version"] = version
    _configure(study, attrs, resume=False)
    study.tell(study.ask(), 1.0)
    before = study.user_attrs
    with pytest.raises(ValueError, match="code_version"):
        _configure(study, {**attrs, "n_trials": 2}, resume=True)
    assert study.user_attrs == before and len(study.trials) == 1


def test_v1_manifest_and_digest_are_unchanged(tmp_path):
    report = completed()
    before = deepcopy(report)
    digest = study_sharing.publish_study(tmp_path, report)
    folder = tmp_path / "tuning_studies" / report["study_uuid"] / digest
    manifest = json.loads((folder / "study.json").read_bytes())
    assert manifest["format_version"] == 1
    assert manifest["study"] == {k: v for k, v in before.items() if k != "trials"}
    shared = study_sharing.read_shared_study(tmp_path, report["study_uuid"], digest)
    assert study_sharing.study_snapshot_digest(shared) == digest
    assert report == before and trial_origin(report, 0) == trial_origin(shared, 0)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("pruning", [False, True])
def test_cli_to_prefect_request_and_workflow_round_trip(tmp_path, monkeypatch, early, pruning):
    flow = Mock(return_value={})
    monkeypatch.setattr(tuning_pipeline, "tuning_workflow", flow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune",
            "--preset",
            FAST,
            "--profile",
            "features-base",
            "--train-months",
            "2024-01",
            "--validation-start",
            "2024-02",
            "--validation-end",
            "2024-02",
            "--selection-metric",
            "mse",
            *(["--early-stopping", "--early-stopping-patience", "7"] if early else []),
            *(["--pruning", "--pruning-min-references", "4"] if pruning else []),
            "--no-mlflow",
        ],
    )
    tuning.main()
    request = flow.call_args.kwargs["request"]
    assert request["selection_metric"] == "mse"
    assert (request["n_trials"], request["sampler"], request["seed"]) == (5, "tpe", 42)
    state = TrainingSettingsState()
    state.set_preset({"preset": FAST})
    if early:
        state.early.enabled = True
        state.early.values["patience"] = "7"
    if pruning:
        state.pruning.enabled = True
        state.pruning.minimum = "4"
    assert request["tuning_options"] == state.tuning_options("mse")
    assert request["space"] == state.tuning_space().to_dict()
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-01",),
            "2024-02",
            "2024-02",
            (),
            True,
            tuning_options=request["tuning_options"],
            selection_metric="mse",
        ),
    )
    saved = job.experiment().request
    assert saved.tuning_options == request["tuning_options"]
    assert saved.tuning_space == request["space"] and saved.tuning_trials == 5
    legacy = saved.to_record()
    del legacy["tuning_options"]
    assert "tuning_options" not in WorkflowRequest(**legacy).to_record()


@pytest.mark.parametrize("extra", [["--space", "data.json"], ["--resume", "study"]])
def test_cli_rejects_overrides(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["tune", "--preset", FAST, *extra])
    with pytest.raises(SystemExit) as exc:
        tuning.main()
    assert exc.value.code == 2


def test_same_revision_legacy_sqlite_resume_keeps_snapshot(tmp_path, monkeypatch):
    datasets, _ = make_training_fixture(tmp_path)
    selection = Selection("features-base", ("2024-01",), "2024-02", "2024-02")
    space = build_tuning_space(
        "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
    )

    def run(**kwargs):
        return tuning.tune_model_c(
            datasets,
            selection,
            space,
            storage_dir=tmp_path / "db",
            study_name="legacy",
            **kwargs,
        )

    def write_legacy(study, metadata, resume):
        # Construct a fresh pre-options record at creation, never edit an existing DB.
        assert not resume
        attrs = {
            k: v
            for k, v in metadata.items()
            if k not in {"tuning_options", "max_minutes"}
        }
        _configure(study, attrs, resume=False)

    with monkeypatch.context() as legacy:
        legacy.setattr(tuning_storage, "_configure", write_legacy)
        original = tuning.study_summary(run(n_trials=1))
    assert "max_minutes" not in original and "tuning_options" not in original
    digest = study_sharing.publish_study(tmp_path, original)
    with pytest.raises(ValueError, match="tuning_options"):
        run(resume=True, tuning_options={"preset": FAST})
    restored = tuning.study_summary(run(resume=True))
    assert study_sharing.publish_study(tmp_path, restored) == digest
    assert trial_origin(restored, 0) == trial_origin(original, 0)
    assert restored["resume_code_version"] == original["code_version"]
    more = tuning.study_summary(run(resume=True, n_trials=2))
    assert len(more["trials"]) == 2 and more["trials"][0] == original["trials"][0]
    assert more["study_uuid"] == original["study_uuid"]
    assert "tuning_options" not in more


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("pruning", [False, True])
def test_fast_workflow_cli_records_effective_budget_and_options(
    tmp_path, monkeypatch, capsys, early, pruning
):
    from ai_backend.flows import training_pipeline

    execute = Mock(return_value="out")
    monkeypatch.setattr(training_pipeline, "execute_workflow", execute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pipeline",
            "--workflow-dir",
            str(tmp_path / "jobs"),
            "--drive-root",
            str(tmp_path),
            "--train-months",
            "2025-06",
            "--validation-start",
            "2025-07",
            "--validation-end",
            "2025-07",
            "--preset",
            FAST,
            "--max-minutes",
            "120",
            "--tpe-startup-trials",
            "0",
            *(["--early-stopping", "--early-stopping-min-delta", "0.25"] if early else []),
            *(["--pruning", "--pruning-min-references", "5"] if pruning else []),
            "--selection-metric",
            "rmse",
        ],
    )
    training_pipeline.main()
    [job] = execute.call_args.args
    request = job.experiment().request
    if early:
        assert request.tuning_options["early_stopping"]["min_delta"] == 0.25
    if pruning:
        assert request.tuning_options["pruning"]["min_references"] == 5
    if early or pruning:
        assert request.tuning_options["monitor"]["selection_metric"] == "rmse"
    assert request.tuning_trials == 5
    assert request.tuning_options["tpe_startup_trials"] == 0
    assert request.tuning_space["ranges"]["rounds"]["high"] == 300
    assert request.selection_metric == "rmse"
    assert "9,000회" in capsys.readouterr().out


def test_fast_rejects_excessive_threads_and_keeps_explicit_null():
    controls = resolve_tuning_options(
        "lightgbm", {"preset": FAST, "tpe_startup_trials": None}
    )
    assert controls.tpe_startup_trials is None
    with pytest.raises(ValueError, match="4스레드"):
        controls.space("lightgbm", {"fixed_settings": {"num_threads": 5}})


def test_runtime_metadata_never_changes_search_identity_or_shared_settings(tmp_path):
    controls = resolve_tuning_options("catboost").to_dict()
    report = {
        **completed(),
        "tuning_options": controls,
        "sampler": "tpe",
        "seed": 42,
        "search_space": build_tuning_space(
            "catboost",
            objectives=["Huber"],
            ranges={"rounds": [1, 2], "delta": [1.5, 2.0]},
            fixed_settings={"thread_count": 1},
        ).to_dict(),
    }
    for trial in report["trials"]:
        trial["params"].update(objective="Huber", delta=1 + trial["score"])
    runtime = {
        "execution_id": "first",
        "attempt": 1,
        "seq": 2,
        "stage": "prepare",
        "on_progress": "callback",
        "runtime": "private",
        "stop_requested": True,
        "stop_acknowledged": False,
        "elapsed_s": 99,
        "eta_low_s": 3,
        "pid": 13,
        "peak_rss_bytes": 1024,
        "prefect_flow_run_id": "flow",
        "mlflow_run_id": "mlflow",
    }
    for key, value in runtime.items():
        with pytest.raises(ValueError):
            resolve_tuning_options("catboost", {key: value})
        with pytest.raises(ValueError):
            tuning_space_from_config("catboost", {key: value})
    study = optuna.create_study()
    config = {
        k: report[k]
        for k in (
            "algorithm",
            "n_trials",
            "tuning_options",
            "search_space",
            "sampler",
            "seed",
        )
    }
    config["code_version"] = {"commit": "1" * 40, "dirty": False}
    _configure(study, config, resume=False)
    study.tell(study.ask(), 1.0)
    digest = study_sharing.study_snapshot_digest(report)
    original = trial_origin(report, 0)
    for execution, attempt in (("first", 1), ("first", 2), ("second", 1)):
        runtime.update(execution_id=execution, attempt=attempt)
        for key, value in runtime.items():
            study.set_user_attr(key, value)
        _configure(study, config, resume=True)
        current = {**deepcopy(report), **runtime}
        current["trials"][0].update(runtime)
        assert study_sharing.publish_study(tmp_path, current) == digest
        assert trial_origin(current, 0) == original
        assert not runtime.keys() & original["training_settings"].keys()
        assert "tuning_options" not in original["training_settings"]
        for key in ("tuning_options", "search_space"):
            assert study.user_attrs[key] == report[key]
            assert not runtime.keys() & report[key].keys()
    shared = study_sharing.read_shared_study(tmp_path, report["study_uuid"], digest)
    assert shared == {**report, "share_digest": digest}
    with pytest.raises(ValueError, match="search_space"):
        _configure(study, {**config, "search_space": {}}, resume=True)
    with pytest.raises(ValueError, match="seed"):
        _configure(study, {**config, "seed": 43}, resume=True)
