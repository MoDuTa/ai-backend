"""한 월별 학습셋에서 피처 묶음만 바꾸는 실험 생성·등록 검증."""

import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_training_workflow import write_workflow_inputs

from ai_backend.flows import training_pipeline, workflow_state
from ai_backend.flows.feature_experiments import (
    enqueue_feature_experiments,
    plan_feature_experiments,
)
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_runner import QueueResult, run_queue
from ai_backend.flows.workflow_state import WorkflowRecord, WorkflowRequest
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import (
    EXPERIMENT,
    import_run,
    read_run_export,
    tracking_client,
)
from ai_backend.training.study_sharing import read_shared_study


@pytest.fixture
def base(tmp_path):
    return WorkflowRequest(
        drive=str(tmp_path),
        datasets=str(tmp_path / "sets"),
        models=str(tmp_path / "models"),
        tracking=str(tmp_path / "tracking"),
        training=("2025-06",),
        start="2025-07",
        end="2025-07",
        features=("weekend", "month", "season", "weather"),
        training_features=("season", "month", "weekend"),
        prepare_missing=False,
        max_minutes=120,
        settings={"num_threads": 1},
        rounds=1,
        operator_id="tester",
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize(
    "mode, expected",
    [
        (
            "drop-one",
            [("month", "season", "weekend"), ("month", "weekend"), ("month", "season")],
        ),
        ("add-one", [("month",), ("month", "season"), ("month", "weekend")]),
        (
            "all",
            [
                ("month",),
                ("month", "season"),
                ("month", "weekend"),
                ("month", "season", "weekend"),
            ],
        ),
    ],
)
def test_preview_and_registration_reuse_profile_and_periods(
    tmp_path, base, region, mode, expected
):
    root = tmp_path / "jobs"
    if region == "daejeon":
        base = replace(base, region=region, target_policy="C", station_identity=True)
    plans = plan_feature_experiments(
        root,
        base,
        mode=mode,
        vary=("weekend", "season"),
        title="달력",
        description="피처 실험",
    )
    assert not root.exists()
    assert [p.spec.request.training_features for p in plans] == expected
    assert len({p.spec.title for p in plans}) == len(expected)
    assert len({p.spec.group_id for p in plans}) == 1
    assert len({p.job.model_id for p in plans}) == len(expected)
    queue = WorkflowQueue(root)
    entries = enqueue_feature_experiments(queue, plans)
    assert queue.entries(region=region, group_id=plans[0].spec.group_id) == entries
    for entry, plan in zip(entries, plans, strict=True):
        spec = plan.job.experiment()
        assert entry.title == spec.title == plan.spec.title
        assert entry.workflow_id == plan.job.id
        assert spec.description == "피처 실험"
        assert spec.request.profile == base.profile
        assert tuple(spec.request.features) == base.features
        assert spec.request.training_features == plan.spec.request.training_features
        assert spec.request.months() == base.months()
        assert spec.request.target_policy == base.target_policy
        assert spec.request.settings == base.with_resolved_settings().settings
        assert spec.request.operator_id == base.operator_id
    with queue.claim_next() as first:
        assert first == plans[0].job
        assert queue.planned_features() == ("month", "season", "weekend")
        assert first.complete("ok")


def test_all_subsets_include_base_and_check_limit_before_writing(
    tmp_path, base, monkeypatch
):
    root = tmp_path / "jobs"
    keys = ("weekend", "month", "season", "weather", "bus", "subway")
    request = replace(base, features=keys, training_features=None)
    reads = []

    def custom(root, keys):
        reads.append(keys)
        return {}

    monkeypatch.setattr(workflow_state, "load_custom_features", custom)
    plans = plan_feature_experiments(root, request, mode="all", title="가" * 80)
    assert reads == [keys]
    assert len({p.spec.request.training_features for p in plans}) == 64
    assert plans[0].spec.request.training_features == ()
    assert plans[-1].spec.request.training_features == tuple(sorted(keys))
    assert len({p.spec.title for p in plans if len(p.spec.title) <= 80}) == 64
    with pytest.raises(ValueError, match="64"):
        plan_feature_experiments(
            root, replace(request, features=(*keys, "capacity")), mode="all"
        )
    assert reads == [keys] and not root.exists()


@pytest.mark.parametrize("vary", [(), ("month", "month"), ("weather",), ("unknown",)])
def test_reject_invalid_candidates(tmp_path, base, vary):
    root = tmp_path / "jobs"
    with pytest.raises(ValueError, match="피처"):
        plan_feature_experiments(root, base, mode="drop-one", vary=vary)
    assert not root.exists()


def test_cli_preview_then_enqueue_without_running(tmp_path, monkeypatch, capsys):
    root = tmp_path / "jobs"
    args = [
        "pipeline",
        "--workflow-dir",
        str(root),
        "--drive-root",
        str(tmp_path),
        "--train-months",
        "2025-06",
        "--validation-start",
        "2025-07",
        "--validation-end",
        "2025-07",
        "--features",
        "month",
        "season",
        "weekend",
        "--feature-mode",
        "all",
        "--vary-features",
        "season",
        "weekend",
        "--group-id",
        "calendar",
        "--max-minutes",
        "120",
    ]
    monkeypatch.setattr(
        training_pipeline, "execute_workflow", lambda *_: pytest.fail("즉시 실행")
    )
    monkeypatch.setattr(sys, "argv", args)
    training_pipeline.main()
    assert "실험 4개 · 모델 24개" in capsys.readouterr().out
    assert not root.exists()
    monkeypatch.setattr(sys, "argv", [*args, "--enqueue"])
    training_pipeline.main()
    assert len(WorkflowQueue(root).entries(group_id="calendar")) == 4
    for flags in (
        ["--resume", "old", "--feature-mode", "all"],
        ["--vary-features", "month"],
    ):
        monkeypatch.setattr(sys, "argv", ["pipeline", *flags])
        with pytest.raises(SystemExit, match="2"):
            training_pipeline.main()


@pytest.mark.parametrize("group", [False, True])
def test_cli_registers_only_in_requested_region(tmp_path, monkeypatch, group):
    queue = WorkflowQueue(tmp_path / "jobs")
    (queue.root / "regions" / "daejeon").mkdir(parents=True)
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES ('daejeon', '.group-broken', '{}')")
    args = [
        "pipeline", "--workflow-dir", str(queue.root), "--drive-root", str(tmp_path),
        "--train-months", "2025-06", "--validation-start", "2025-07",
        "--validation-end", "2025-07", "--features", "month", "season", "--enqueue",
    ]
    if group:
        args.extend(["--feature-mode", "all", "--vary-features", "season"])
    monkeypatch.setattr(sys, "argv", args)
    training_pipeline.main()
    assert len(queue.entries(region="seoul")) == (2 if group else 1)
    with queue._transaction(write=False) as db:
        assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == "daejeon"


def test_failed_write_cannot_enqueue_partial_group(tmp_path, base, monkeypatch):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="drop-one")
    write = WorkflowRecord.write

    def fail_second(job, data):
        if job.id == plans[1].job.id:
            raise OSError("두 번째 실험 저장 실패")
        write(job, data)

    monkeypatch.setattr(WorkflowRecord, "write", fail_second)
    with pytest.raises(OSError, match="저장 실패"):
        enqueue_feature_experiments(queue, plans)
    assert not queue.entries()
    assert not list(queue.root.glob("workflow-*"))
    assert not list(queue.root.glob(".group-*"))


@pytest.mark.parametrize("failure", ["rename", "database"])
def test_group_registration_rolls_back_moved_folders(tmp_path, base, monkeypatch, failure):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="drop-one")
    existing = queue.root / "workflow-existing"
    existing.mkdir()
    original = Path.rename

    def rename(source, target):
        if target == plans[1].job.path.parent:
            raise OSError("이동 실패")
        return original(source, target)

    def reject(jobs):
        assert all(job.path.exists() for job in jobs)
        raise sqlite3.OperationalError("등록 실패")

    with monkeypatch.context() as patch:
        if failure == "rename":
            patch.setattr(Path, "rename", rename)
        else:
            patch.setattr(queue, "_register", reject)
        with pytest.raises((OSError, sqlite3.OperationalError), match="실패"):
            enqueue_feature_experiments(queue, plans)
    assert not queue.entries()
    assert list(queue.root.glob("workflow-*")) == [existing]
    assert not list(queue.root.glob(".group-*"))
    assert len(enqueue_feature_experiments(queue, plans)) == len(plans)


def test_registration_blocks_execution_until_after_rollback(tmp_path, base, monkeypatch):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="drop-one")
    first = plans[0].job
    monkeypatch.setattr(workflow_state, "sleep", lambda _: None)
    monkeypatch.setattr(training_pipeline, "use_configured_api", lambda: True)
    monkeypatch.setattr(training_pipeline, "training_workflow", lambda *_: pytest.fail("등록 중 실행"))

    def attempt_start():
        assert first.path.is_file()
        with pytest.raises(FileExistsError):
            training_pipeline.execute_workflow(first)
        assert first.read()["attempt"] == 0

    original = Path.replace

    def rollback(target, source):
        if target == first.path.parent:
            attempt_start()
        return original(target, source)

    def fail_registration(jobs):
        attempt_start()
        with pytest.raises(FileExistsError):
            WorkflowQueue(queue.root).enqueue(first)
        raise sqlite3.OperationalError("등록 실패")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", rollback)
        patch.setattr(queue, "_register", fail_registration)
        with pytest.raises(sqlite3.OperationalError, match="등록 실패"):
            enqueue_feature_experiments(queue, plans)
    assert not first.path.exists() and not queue.entries()
    assert len(enqueue_feature_experiments(queue, plans)) == len(plans)


def test_reject_mixed_duplicate_or_repeated_group_before_write(tmp_path, base):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="all")
    for mixed in (
        (plans[0], plans[0]),
        (plans[0], replace(plans[1], spec=replace(plans[1].spec, group_id="other"))),
    ):
        with pytest.raises(ValueError, match="실험 그룹"):
            enqueue_feature_experiments(queue, mixed)
    assert not list(queue.root.glob("workflow-*"))
    saved = enqueue_feature_experiments(queue, plans)
    with pytest.raises(FileExistsError, match="이미 저장"):
        enqueue_feature_experiments(queue, plans)
    assert queue.entries() == saved


def test_tuning_uses_independent_studies_and_rejects_empty_combinations(tmp_path, base):
    root = tmp_path / "jobs"
    trial = replace(
        base, training_features=None, settings=None, rounds=None, tuning_trials=3
    )
    plans = plan_feature_experiments(root, trial, mode="all", vary=("month",))
    assert len(plans) == 2 and all(p.spec.request.tuning_trials == 3 for p in plans)
    assert plans[0].job.id != plans[1].job.id
    with pytest.raises(ValueError, match="한 개 이상"):
        plan_feature_experiments(
            root, replace(base, training_features=()), mode="add-one"
        )
    assert not root.exists()


@pytest.mark.parametrize("tuned", [True, False])
def test_prefect_runs_generated_variants_on_one_dataset(
    tmp_path, base, monkeypatch, tuned
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    request = replace(
        base,
        drive=str(drive),
        features=("month", "season", "weekend"),
        training_features=("month", "season"),
        prepare_missing=True,
        training=("2024-05",),
        start="2024-06",
        end="2024-06",
        max_minutes=30,
    )
    if tuned:
        request = replace(
            request,
            settings=None,
            rounds=None,
            tuning_trials=1,
            tuning_space={
                "ranges": {"rounds": [1, 2]},
                "fixed_settings": {"num_threads": 1},
            },
        )
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, request, mode="all", vary=("season",))
    enqueue_feature_experiments(queue, plans)
    with prefect_test_harness():
        assert run_queue(queue) == QueueResult(completed=2, failed=0, stopped=False)
    runs = [read_model_run(request.model_root / p.job.model_id, "로컬") for p in plans]
    assert runs[0].manifest["datasets"] == runs[1].manifest["datasets"]
    assert runs[0].training_features == ("month",)
    assert runs[1].training_features == ("month", "season")
    assert "season" not in runs[0].columns and "season" in runs[1].columns
    assert all("is_weekend" not in run.columns for run in runs)
    tracking = tracking_client(Path(request.tracking))
    experiment = tracking.get_experiment_by_name(EXPERIMENT)
    history = tracking.search_runs([experiment.experiment_id])
    studies = set()
    for plan, model in zip(plans, runs, strict=True):
        link = plan.job.experiment_link
        assert model.manifest["workflow_experiment"] == link
        shared = (
            request.horizon.model_root(drive) / "v3" / request.algorithm / plan.job.model_id
        )
        tags = read_run_export(shared)["tags"]
        matching = [
            r.data.tags
            for r in history
            if r.data.tags.get("moduta.experiment_id") == link["experiment_id"]
        ]
        assert {r["moduta.run_kind"] for r in matching} == (
            {"training", "tuning_study", "tuning_trial"} if tuned else {"training"}
        )
        restored = import_run(shared, tmp_path / "pc2")
        restored_tags = tracking_client(tmp_path / "pc2").get_run(restored).data.tags
        for saved in [*matching, tags, restored_tags]:
            assert saved["moduta.group_id"] == link["group_id"]
            assert saved["moduta.experiment_id"] == link["experiment_id"]
            assert json.loads(saved["moduta.training_features"]) == list(
                model.training_features
            )
        if tuned:
            origin = model.manifest["tuning_origin"]
            study = read_shared_study(
                drive, origin["study_uuid"], origin["share_digest"]
            )
            studies.add(study["study_uuid"])
            for data in (study, origin):
                assert data["training_features"] == list(model.training_features)
                assert data["feature_columns"] == list(model.columns)
                assert data["workflow_experiment"] == link
    assert len(studies) == (2 if tuned else 0)
    metrics = shared / "artifacts/metrics.json"
    wrong = json.loads(metrics.read_bytes())
    wrong["workflow_experiment"]["group_id"] = "other"
    metrics.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="실험 그룹"):
        import_run(shared, tmp_path / "pc2")


@pytest.mark.parametrize("failure", ["forget", "restore"])
def test_failed_rollback_keeps_group_until_withdrawal(tmp_path, base, monkeypatch, failure):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="drop-one")

    def locked(*_):
        raise sqlite3.OperationalError("database is locked")

    original = Path.replace

    def restore(target, source):
        if target == plans[0].job.path.parent:
            raise PermissionError("반환 실패")
        return original(target, source)

    with monkeypatch.context() as patch:
        patch.setattr(queue, "_register", locked)
        if failure == "forget":
            patch.setattr(queue, "_forget_group", locked)
        else:
            patch.setattr(Path, "replace", restore)
        with pytest.raises((sqlite3.OperationalError, PermissionError)):
            enqueue_feature_experiments(queue, plans)

    assert len(list(queue.root.rglob("workflow.json"))) == len(plans)
    assert len(list(queue.root.glob(".group-*/.rollback"))) == 1
    restarted = WorkflowQueue(queue.root)
    restarted.recover()
    assert not restarted.entries()
    assert not list(queue.root.glob(".group-*"))
    assert not list(queue.root.glob("workflow-*"))
    assert len(enqueue_feature_experiments(restarted, plans)) == len(plans)


@pytest.mark.parametrize("interruption", ["none", "restore", "forget"])
def test_rollback_marker_failure_does_not_revive_rejected_group(
    tmp_path, base, monkeypatch, interruption
):
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_feature_experiments(queue.root, base, mode="drop-one")
    original = Path.replace

    def fail_marker(target, source):
        if source.name == ".rollback":
            raise OSError("철회 표식 실패")
        if interruption == "restore" and target == plans[0].job.path.parent:
            raise PermissionError("반환 실패")
        return original(target, source)

    def reject(*_):
        raise sqlite3.OperationalError("등록 실패")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "_register", reject)
        patch.setattr(Path, "replace", fail_marker)
        if interruption == "forget":
            patch.setattr(queue, "_forget_group", reject)
        with pytest.raises((sqlite3.OperationalError, PermissionError), match="등록 실패|반환 실패"):
            enqueue_feature_experiments(queue, plans)

    expected = 0 if interruption == "none" else len(plans)
    assert len(list(queue.root.rglob("workflow.json"))) == expected
    assert not queue.dashboard_entries()
    reopened = WorkflowQueue(queue.root)
    with reopened.claim_next() as selected:
        assert selected is None
    with reopened._transaction(write=False) as db:
        assert not db.execute("SELECT * FROM group_withdrawals").fetchall()
    assert not list(queue.root.glob(".group-*"))
    assert len(enqueue_feature_experiments(reopened, plans)) == len(plans)
