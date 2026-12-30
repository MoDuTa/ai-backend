"""공통 월별 파일에서 일반 학습, Prefect, Optuna가 동일한 열을 사용하는지 검증한다."""

from dataclasses import replace
from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_regional_workflow import request_for
from test_unified import with_weather

from ai_backend.flows.training_pipeline import execute_workflow
from ai_backend.flows.workflow_state import create_workflow
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tuning_context import TuningContext


@pytest.mark.parametrize(
    ("choice", "prune"),
    [("A", False), ("C", False), ("T02", False), ("C", True), ("T02", True)],
)
def test_unified_tune_resume(monthly, tmp_path, monkeypatch, choice, prune):
    from test_target_bundle import seoul_plan
    from test_unified import identity_inputs

    import ai_backend.flows.training_pipeline as pipeline
    from ai_backend.features.target_bundle import policy_for
    from ai_backend.preprocessing.rental_status import build_rental_status

    if choice == "T02":
        plan = replace(seoul_plan(tmp_path), include_estimated_zeros=True)
        train, valid = "2024-01", "2024-02"
        for month in (train, valid):
            build_rental_status(plan.drive, month)
    else:
        if choice == "C":
            identity_inputs(monthly)
        plan = replace(
            with_weather(monthly), station_identity=choice == "C", target_policy=choice
        )
        train, valid = "2025-06", "2025-07"
    for month in (train, valid):
        plan.generate(month)
    selection = Selection(
        plan.profile, (train,), valid, valid, policy=choice,
        seoul_weight=0.3 if choice == "T02" else 1.0,
    )
    groups = ("month",) if choice == "T02" else ("month", "weather")
    model = read_model_run(
        train_model_c(
            plan.datasets,
            tmp_path / "reference",
            selection,
            region=plan.region,
            settings={"rounds": 2, "num_threads": 1},
            training_features=groups,
        ),
        "로컬",
    )
    request = replace(
        request_for(tmp_path),
        unified_revision=1,
        region=plan.region,
        training=(train,),
        start=valid,
        end=valid,
        station_identity=plan.station_identity,
        target_policy=plan.target_policy,
        include_estimated_zeros=plan.include_estimated_zeros,
        seoul_weight=selection.seoul_weight,
        training_features=groups,
        rounds=None,
        settings=None,
        tuning_trials=1,
        tuning_options={"pruning": {}} if prune else None,
        tuning_space={
            "ranges": {"rounds": [1, 2]},
            "fixed_settings": {"num_threads": 1},
        },
    )
    job = create_workflow(tmp_path / "jobs", request)
    assert job.read()["request"]["pinned_datasets"]
    with prefect_test_harness():
        with monkeypatch.context() as patch:

            def interrupted(*args):
                raise ValueError("게시 중단")

            patch.setattr(pipeline, "publish_study", interrupted)
            with pytest.raises(RuntimeError, match="게시 중단"):
                execute_workflow(job)
        output = Path(execute_workflow(job))
    run = read_model_run(output, "공유")
    study = TuningContext(plan.region).local(
        job.path.parent / "studies", job.read()["steps"]["tune"]["study_id"]
    )
    assert policy_for(study.user_attrs) == policy_for(run.manifest) == choice
    assert policy_for(run.manifest["tuning_origin"]) == choice
    if prune:
        origin = run.manifest["tuning_origin"]
        assert origin["tuning_options"]["pruning"]["min_references"] == 3
        assert origin["monitor_metadata"] == study.user_attrs["monitor_metadata"]
        assert origin["estimated_weight"] == study.user_attrs["estimated_weight"]
        assert "best_rounds_by_target" not in origin
        assert study.trials[0].user_attrs["pruning_steps"][0]["reference_count"] == 0
    if choice == "T02":
        assert study.user_attrs["estimated_weight"] == run.manifest["estimated_weight"] == 0.3
        assert run.manifest["tuning_origin"]["estimated_weight"] == 0.3
    assert job.experiment().request.monthly.selected_policy == choice
    if choice == "C":
        with pytest.raises(ValueError, match="고정한 정답"):
            replace(job.experiment().request, target_policy="B")
    assert run.training_features == model.training_features == groups
    assert run.columns == model.columns == tuple(study.user_attrs["feature_columns"])
    assert job.read()["steps"]["tune"]["status"] == "reused"
    assert len(study.trials) == 1


def test_first_workflow_pins_after_quality(monthly, tmp_path):
    plan = with_weather(monthly)
    request = replace(request_for(tmp_path), unified_revision=1)
    job = create_workflow(tmp_path / "jobs", request)
    assert "training_features" not in job.read()["request"]
    with prefect_test_harness():
        result = Path(execute_workflow(job))
    stored = job.experiment().request
    run = read_model_run(result, "공유")
    report = stored.coverage()
    assert stored.profile == plan.profile
    assert stored.pinned_datasets == report.datasets
    assert (
        run.training_features
        == stored.training_features
        == tuple(sorted(report.automatic))
    )
    assert "weather" not in run.training_features and "month" in run.training_features
    with pytest.raises(ValueError, match="판본"):
        replace(stored, pinned_datasets={"2025-06": "다른 ID"}).coverage()


@pytest.mark.parametrize("tune", [False, True], ids=["fit", "resume"])
def test_private_month(monthly, tmp_path, monkeypatch, tune):
    import json

    from ai_backend.flows import training_pipeline

    plan = with_weather(monthly)
    plan.generate("2025-06")
    path = plan.folder("2025-06") / "manifest.json"
    info = json.loads(path.read_bytes())
    path.write_text(json.dumps({**info, "local_only": True}), encoding="utf8")
    request = replace(
        request_for(tmp_path), unified_revision=1, training_features=("month",)
    )
    if tune:
        request = replace(
            request, rounds=None, settings=None, tuning_trials=1,
            tuning_space={
                "ranges": {"rounds": [1, 2]},
                "fixed_settings": {"num_threads": 1},
            },
        )
    job = create_workflow(tmp_path / "jobs", request)

    def unexpected_share(*args, **kwargs):
        raise AssertionError("로컬 전용 모델 또는 Study 공유 시도")

    monkeypatch.setattr(training_pipeline, "publish_run", unexpected_share)
    monkeypatch.setattr(training_pipeline, "publish_study", unexpected_share)
    monkeypatch.setattr(TuningContext, "shared", unexpected_share)
    with prefect_test_harness():
        if tune:
            def interrupt(*args, **kwargs):
                raise ValueError("Trial 선택 후 중단")

            with monkeypatch.context() as patch:
                patch.setattr(training_pipeline, "train_model_c", interrupt)
                with pytest.raises(RuntimeError, match="Trial 선택 후 중단"):
                    execute_workflow(job)
            pinned = job.read()["steps"]["tune"]["tuning_origin"]
            assert pinned["local_only"] and pinned["share_digest"]
        result = Path(execute_workflow(job))
    steps = job.read()["steps"]
    assert "로컬 전용" in steps["share:2025-06"]["message"]
    assert "로컬 전용" not in steps["share:2025-07"]["message"]
    assert result == request.model_root / job.model_id
    manifest = read_model_run(result, "로컬").manifest
    assert manifest["local_only"] is True
    if tune:
        assert manifest["tuning_origin"] == pinned
        assert steps["tune"]["status"] == "reused"
        study = TuningContext(plan.region).local(job.path.parent / "studies", pinned["study_id"])
        assert len(study.trials) == 1


def _monthly_request(tmp_path, plan, month, valid):
    return replace(
        request_for(tmp_path),
        region=plan.region,
        datasets=str(plan.datasets),
        training=(month,),
        start=valid,
        end=valid,
        unified_revision=plan.unified_revision,
        target_policy=plan.target_policy,
        station_identity=plan.station_identity,
        include_estimated_zeros=plan.include_estimated_zeros,
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_recorded_workflow_ignores_estimate_missing_reason(tmp_path, region, request):
    import json

    from test_target_bundle import seoul_plan
    from test_unified import identity_inputs

    import ai_backend.flows.training_pipeline as pipeline
    from ai_backend.features.data_versions import checksum
    from ai_backend.features.dataset_sharing import publish_monthly_dataset
    from ai_backend.features.target_bundle import ESTIMATED
    from ai_backend.preprocessing.rental_status import build_rental_status

    if region == "seoul":
        plan = seoul_plan(tmp_path)
        month, valid = "2024-01", "2024-02"
    else:
        monthly_plan = request.getfixturevalue("monthly")
        trips = identity_inputs(monthly_plan)
        month, valid = "2025-06", "2025-07"
        current = trips / f"{month}.parquet"
        payload = current.read_bytes()
        current.unlink()
        (trips / "2025-05.parquet").unlink()
        plan = replace(monthly_plan, station_identity=True, unified_revision=1)

    plan.generate(month)
    recorded = plan.verify(month)
    shared = plan.publish(month, recorded)
    before = {p: checksum(p) for p in shared.iterdir()}

    # 일부 근거를 추가해도 여전히 추정 정답을 만들 수 없는 두 번째 PC다.
    if region == "seoul":
        build_rental_status(plan.drive, month)
    else:
        current.write_bytes(payload)
    peer = replace(plan, datasets=tmp_path / "peer")
    config = _monthly_request(tmp_path, peer, month, valid)
    job = create_workflow(tmp_path / "jobs", config)
    pipeline.generate_month.fn(job, config, month)
    assert pipeline.verify_month.fn(job, config, month) == recorded

    def reason(folder):
        manifest = json.loads((folder / "manifest.json").read_bytes())
        return manifest["target_files"][ESTIMATED]["reason"]

    assert reason(shared) != reason(peer.folder(month))
    pipeline.share_month.fn(job, config, month, recorded)
    assert job.read()["steps"][f"share:{month}"]["status"] == "completed"
    # 정책을 지정하지 않은 수동 게시는 전체 판본을 비교한다.
    with pytest.raises(FileExistsError):
        publish_monthly_dataset(peer.folder(month), peer.datasets, peer.drive, region=region)
    assert {p: checksum(p) for p in shared.iterdir()} == before


def _interrupt_local_append(plan, extra, month, stage):
    from shutil import copyfile, copytree

    from test_target_bundle import reencode_estimate

    from ai_backend.features import target_bundle, unified
    from ai_backend.features.data_versions import checksum

    folder = plan.folder(month)
    writer = replace(plan, datasets=plan.datasets.with_name("writer"))
    source = writer.folder(month)
    copytree(folder, source)
    writer.generate(month)
    reader = replace(extra, datasets=writer.datasets)
    original_id = reader.verify(month)
    digest = reencode_estimate(source)
    assert reader.verify(month) != original_id
    assert writer.verify(month) == plan.verify(month)

    # 유효하지만 해시가 다른 추정본을 설치한 뒤 명세 교체 전에 종료된 상태다.
    copyfile(source / target_bundle.ESTIMATED, folder / target_bundle.ESTIMATED)
    if stage == "quality":
        updated = source / "quality.json"
        manifest = (folder / "manifest.json").read_bytes()
        backup = unified.quality_backup(folder, manifest, checksum(updated), local=True)
        copyfile(folder / "quality.json", backup)
        copyfile(updated, folder / "quality.json")
    return digest


@pytest.mark.parametrize("policy", ["T02", "B", "C"])
@pytest.mark.parametrize("stage", ["recorded", "target", "quality"])
def test_recorded_workflow_reuses_local_month(tmp_path, policy, stage, request):
    from test_target_bundle import fixed_files, seoul_plan
    from test_unified import identity_inputs

    import ai_backend.flows.training_pipeline as pipeline
    from ai_backend.features import target_bundle
    from ai_backend.features.data_versions import checksum
    from ai_backend.preprocessing.rental_status import build_rental_status

    if policy == "T02":
        plan = seoul_plan(tmp_path)
        extra = replace(plan, include_estimated_zeros=True)
        month, valid = "2024-01", "2024-02"
    else:
        base = request.getfixturevalue("monthly")
        prior = identity_inputs(base) / "2025-05.parquet"
        payload = prior.read_bytes()
        prior.unlink()
        plan = replace(base, station_identity=True, unified_revision=1)
        extra = replace(plan, target_policy=policy)
        month, valid = "2025-06", "2025-07"

    plan.generate(month)
    recorded = plan.verify(month)
    folder = plan.folder(month)
    manifest = (folder / "manifest.json").read_bytes()
    quality = folder / "quality.json"
    original = quality.read_bytes()
    fixed = fixed_files([folder])
    if policy == "T02":
        for key in (month, valid):
            build_rental_status(plan.drive, key)
    else:
        prior.write_bytes(payload)

    estimated = folder / target_bundle.ESTIMATED
    if stage != "recorded":
        digest = _interrupt_local_append(plan, extra, month, stage)

    config = _monthly_request(tmp_path, plan, month, valid)
    job = create_workflow(tmp_path / "jobs", config)
    pipeline.generate_month.fn(job, config, month)
    assert job.read()["steps"][f"dataset:{month}"]["status"] == "reused"
    assert pipeline.verify_month.fn(job, config, month) == recorded
    assert (folder / "manifest.json").read_bytes() == manifest
    assert quality.read_bytes() == original
    assert fixed_files([folder]) == fixed

    # 추정 정책은 보완을 계속 수행하되 다른 판본을 덮어쓰지 않는다.
    estimate_request = _monthly_request(tmp_path, extra, month, valid)
    next_job = create_workflow(tmp_path / "estimate", estimate_request)
    if stage == "recorded":
        assert not estimated.exists()
        pipeline.generate_month.fn(next_job, estimate_request, month)
        assert pipeline.verify_month.fn(next_job, estimate_request, month) != recorded
    else:
        assert checksum(estimated) == digest
        with pytest.raises(FileExistsError, match="다른 판본"):
            pipeline.generate_month.fn(next_job, estimate_request, month)
        assert checksum(estimated) == digest
    assert plan.verify(month) == recorded
    assert fixed_files([folder]) == fixed


def test_repair_keeps_recorded_bundle_when_estimates_become_available(tmp_path):
    from test_target_bundle import fixed_files, seoul_plan

    import ai_backend.flows.training_pipeline as pipeline
    from ai_backend.preprocessing.rental_status import build_rental_status

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    request = replace(
        request_for(tmp_path),
        region="seoul",
        training=(month,),
        target_policy=None,
        station_identity=None,
        start="2024-02",
        end="2024-02",
        unified_revision=1,
    )
    job = create_workflow(tmp_path / "jobs", request)
    pipeline.generate_month.fn(job, request, month)
    folder = plan.folder(month)
    pinned = fixed_files((folder,))
    manifest = (folder / "manifest.json").read_bytes()
    original_id = plan.verify(month)
    quality = folder / "quality.json"
    quality.unlink()
    assert pipeline.verify_month.fn(job, request, month) == original_id
    for m in (month, "2024-02"):
        build_rental_status(plan.drive, m)
    quality.unlink()
    with pytest.raises(ValueError, match="복구 결과"):
        pipeline.verify_month.fn(job, request, month)
    assert not quality.exists()
    assert fixed_files((folder,)) == pinned
    assert (folder / "manifest.json").read_bytes() == manifest
