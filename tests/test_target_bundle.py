"""공통 피처와 분리한 월별 정답 저장·선택·판본 검증."""

import json
from dataclasses import replace
from datetime import date

import duckdb
import pandas as pd
import pytest
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_rental_status import END, STEP, event, fixture, save
from test_unified import identity_inputs

from ai_backend.features import target_bundle as bundle
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.registry import RENTAL_COUNTS
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.preprocessing.rental_status import build_rental_status
from ai_backend.training import daejeon_policy
from ai_backend.training.daejeon_targets import merge_windows
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.feature_coverage import period_report
from ai_backend.training.model_c_data import stage_month
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON
from ai_backend.training.resource_estimate import EstimateInput, estimate
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.ui.training_months import study_dataset_location


def fixed_files(roots):
    return {
        p: (checksum(p), p.stat().st_mtime_ns)
        for root in roots
        for p in (root / "features.parquet", root / bundle.RECORDED)
    }


def append_and_check(plan, month, extra, prepare):
    from shutil import copytree

    from ai_backend.flows.monthly_pipeline import verified_dataset_id

    plan.generate(month)
    before = plan.verify(month)
    roots = (plan.folder(month), plan.publish(month, before))
    pinned = fixed_files(roots)
    old = json.loads((roots[1] / "manifest.json").read_bytes())
    recorded_pc = replace(plan, datasets=plan.datasets.parent / "recorded")
    copytree(roots[0], recorded_pc.folder(month))
    assert all(not (p / bundle.ESTIMATED).exists() for p in roots)
    with pytest.raises(ValueError, match=month):
        extra.verify(month)
    prepare()
    extra.generate(month)
    # 기록 정책은 기존 공유 월의 보완을 시작하지 않는다.
    assert plan.publish(month, before) == roots[1]
    assert not (roots[1] / bundle.ESTIMATED).exists()
    extra.publish(month, extra.verify(month))
    # 추정 근거가 없는 PC가 공유할 때 기존 완료본을 내려쓰지 않는다.
    shared = roots[1]
    snapshot = {p: (checksum(p), p.stat().st_mtime_ns) for p in shared.iterdir()}
    assert recorded_pc.publish(month, recorded_pc.verify(month)) == shared
    assert snapshot == {p: (checksum(p), p.stat().st_mtime_ns) for p in shared.iterdir()}
    assert not (recorded_pc.folder(month) / bundle.ESTIMATED).exists()
    # 검증이 명세를 읽은 직후 다른 PC에서 보완을 완료하고 백업을 정리했다.
    assert verified_dataset_id(shared, old, plan.selected_policy) == before
    with pytest.raises(ValueError, match="품질표"):
        verified_dataset_id(shared, old, extra.selected_policy)
    assert not old["target_files"][bundle.ESTIMATED]["ready"]
    assert fixed_files(roots) == pinned
    assert before == plan.verify(month)
    for p in roots:
        assert len(list(p.glob("*.parquet"))) == 3
        assert (p / bundle.ESTIMATED).is_file()
    check_estimate_conflict(plan, month, shared, before)
    (shared / bundle.ESTIMATED).write_bytes(b"broken")
    for pc in (recorded_pc, plan):
        with pytest.raises((ValueError, OSError)):
            pc.publish(month, before)


def reencode_estimate(shared):
    import pyarrow.parquet as pq

    path = shared / "manifest.json"
    info = json.loads(path.read_bytes())
    estimated = shared / bundle.ESTIMATED
    pq.write_table(pq.read_table(estimated), estimated, compression="gzip")
    digest = checksum(estimated)
    assert digest != info["target_files"][bundle.ESTIMATED]["sha256"]
    quality = shared / "quality.json"
    report = json.loads(quality.read_bytes())
    for data in (info, report):
        data["target_files"][bundle.ESTIMATED]["sha256"] = digest
    quality.write_text(json.dumps(report), encoding="utf8")
    info["quality_sha256"] = checksum(quality)
    path.write_text(json.dumps(info), encoding="utf8")
    return digest


def check_estimate_conflict(plan, month, shared, recorded_id):
    from ai_backend.features.dataset_sharing import publish_monthly_dataset
    from ai_backend.flows.monthly_pipeline import verified_dataset_id

    # 두 PC가 모두 추정 정답을 갖지만 추정 근거의 판본만 다른 경우다.
    path = shared / "manifest.json"
    info = json.loads(path.read_bytes())
    source = info["target_files"][bundle.ESTIMATED]["sources"][0]
    source["sha256"] = "0" * 64
    path.write_text(json.dumps(info), encoding="utf8")
    snapshot = {p: (checksum(p), p.stat().st_mtime_ns) for p in shared.iterdir()}
    assert plan.publish(month, recorded_id) == shared
    for policy in bundle.policies(plan.region)[1:]:
        with pytest.raises(FileExistsError):
            publish_monthly_dataset(
                plan.folder(month), plan.datasets, plan.drive,
                region=plan.region, selected_policy=policy,
            )
    with pytest.raises(FileExistsError):
        publish_monthly_dataset(plan.folder(month), plan.datasets, plan.drive, region=plan.region)
    assert snapshot == {p: (checksum(p), p.stat().st_mtime_ns) for p in shared.iterdir()}

    # 추정 파일 자체의 해시가 다른 정상 판본도 기록본만 재사용한다.
    digest = reencode_estimate(shared)
    info = json.loads(path.read_bytes())
    estimated = shared / bundle.ESTIMATED
    assert verified_dataset_id(shared, info, plan.selected_policy) == recorded_id
    assert plan.publish(month, recorded_id) == shared
    assert checksum(estimated) == digest

    path.write_text(json.dumps({**info, "local_only": True}), encoding="utf8")
    with pytest.raises(ValueError, match="로컬 전용"):
        plan.publish(month, recorded_id)
    # 기록본의 입력 판본까지 다르면 기록 정책에서도 재사용할 수 없다.
    path.write_text(json.dumps({**info, "source_versions": []}), encoding="utf8")
    with pytest.raises(FileExistsError):
        plan.publish(month, recorded_id)
    path.write_text(json.dumps(info), encoding="utf8")


def seoul_plan(tmp_path):
    drive = tmp_path / "drive"
    fixture(drive)
    save(
        drive / RENTAL_COUNTS / "2024-02.parquet",
        [event(END + i * STEP, "202") for i in range(18)],
    )
    return MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)


def test_seoul_append(tmp_path):
    plan = seoul_plan(tmp_path)
    extra = replace(plan, include_estimated_zeros=True)
    assert extra.profile == plan.profile
    append_and_check(
        plan,
        "2024-01",
        extra,
        lambda: [build_rental_status(plan.drive, m) for m in ("2024-01", "2024-02")],
    )
    info = json.loads((plan.folder("2024-01") / "manifest.json").read_bytes())
    assert info["available_policies"] == ["T01", "T02"]
    assert bundle.choose(info, "T02")["target_policy_version"] == "v2"
    assert extra.verify("2024-01") != plan.verify("2024-01")


def test_daejeon_append(monthly):
    trips = identity_inputs(monthly)
    prior = trips / "2025-05.parquet"
    payload = prior.read_bytes()
    prior.unlink()
    plan = replace(monthly, station_identity=True, unified_revision=1)
    extra = replace(plan, target_policy="C")
    append_and_check(plan, "2025-06", extra, lambda: prior.write_bytes(payload))
    assert extra.verify("2025-06") == replace(plan, target_policy="B").verify("2025-06")


def test_period_refreshes_only_the_same_recorded_bundle(tmp_path, monkeypatch):
    from ai_backend.features.unified import read_coverage, read_coverage_snapshot
    from ai_backend.flows import monthly_pipeline
    from ai_backend.training import feature_coverage

    plan = seoul_plan(tmp_path)
    training, validation = "2024-01", "2024-02"
    plan.generate(training)
    folder = plan.folder(training)
    old = json.loads((folder / "manifest.json").read_bytes())
    extra = replace(plan, include_estimated_zeros=True)
    for month in (training, validation):
        build_rental_status(plan.drive, month)
    for month in (training, validation):
        extra.generate(month)
    # 목록이 명세를 읽은 직후 게시자가 품질표와 명세 교체를 완료한 경우다.
    read = feature_coverage.read_report

    def stale_once(path, **kwargs):
        if path == folder / "manifest.json":
            return old
        return read(path, **kwargs)

    monkeypatch.setattr(feature_coverage, "read_report", stale_once)
    report = period_report(folder.parent, (training,), (validation,), "T02")
    assert report.datasets[training] == extra.verify(training)
    monkeypatch.setattr(monthly_pipeline, "read_report", stale_once)
    assert plan.verify(training) == old["dataset_id"]
    assert plan.generate(training, reuse=True) is None
    for changes in ({"feature_id": "0" * 64}, {"local_only": True}):
        with pytest.raises(ValueError, match="품질표"):
            monthly_pipeline.verified_dataset_id(folder, {**old, **changes}, "T01")
    assert old["available_policies"] == ["T01"]
    with pytest.raises(ValueError, match="품질표"):
        read_coverage(folder, old)
    with pytest.raises(ValueError, match="품질표"):
        read_coverage_snapshot(folder, {**old, "feature_id": "0" * 64})
    with pytest.raises(ValueError, match="품질표"):
        read_coverage_snapshot(folder, {**old, "local_only": True})


def test_missing_validation_and_corruption(tmp_path):
    plan = seoul_plan(tmp_path)
    plan.generate("2024-02")
    for m in ("2024-01", "2024-02"):
        build_rental_status(plan.drive, m)
    plan.generate("2024-01")
    root = plan.output / plan.profile
    with pytest.raises(ValueError, match="2024-02.*판정표"):
        period_report(root, ("2024-01",), ("2024-02",), "T02")
    assert period_report(root, ("2024-01",), ("2024-02",), "T01")
    (plan.folder("2024-02") / "features.parquet").write_bytes(b"broken")
    with pytest.raises((ValueError, OSError), match="피처|Parquet"):
        plan.generate("2024-02")
    assert not (plan.folder("2024-02") / bundle.ESTIMATED).exists()


def test_dynamic_weights(tmp_path):
    start, end = date(2025, 6, 1), date(2025, 7, 1)
    feature = tmp_path / "features.parquet"
    recorded, estimated = tmp_path / bundle.RECORDED, tmp_path / bundle.ESTIMATED
    with duckdb.connect() as db:
        db.execute("""CREATE TEMP TABLE eligible_slots AS
            SELECT 'ST0003' AS station_no, DATE '2025-06-01' + i*INTERVAL '10 minutes' AS t,
                   r AS rentals, r AS returns, r=0 AS estimated
            FROM (VALUES (0,1),(1,0),(2,2),(3,0),(4,0),(5,1),(6,1),(7,1)) v(i,r)""")
        db.sql(
            "SELECT station_no, t AS prediction_at_kst FROM eligible_slots"
        ).write_parquet(str(feature))
        db.sql("""SELECT station_no, t AS prediction_at_kst, 3 AS target_rental_0_30,
                 3 AS target_return_0_30, NULL::BIGINT AS target_rental_30_60,
                 NULL::BIGINT AS target_return_30_60 FROM eligible_slots WHERE minute(t)=50""").write_parquet(
            str(recorded)
        )
        temp = tmp_path / "v3.parquet"
        merge_windows(db, recorded, temp, start, end, "B", horizon=DEFAULT_HORIZON)
        db.sql(
            "SELECT * EXCLUDE(weight_0_30, weight_30_60) FROM read_parquet(?)",
            params=[str(temp)],
        ).write_parquet(str(estimated))
        meta = {
            "region": "daejeon",
            "month": "2025-06",
            "unified_schema": {"version": 2},
            "feature_id": checksum(feature),
            "station_identity": {"version": "station_rekey_v1"},
        }
        meta["target_files"] = {
            bundle.ESTIMATED: {
                "ready": True,
                "sha256": checksum(estimated),
                "target_rows": len(pd.read_parquet(estimated)),
                "rules": {p: bundle.rule(meta, p) for p in ("B", "C")},
            }
        }
        (tmp_path / "manifest.json").write_text(json.dumps(meta))
        for policy, weight in (("B", 1), ("C", 0.5)):
            output = tmp_path / f"{policy}.parquet"
            stage_month(
                db,
                (feature, estimated),
                output,
                "2025-06",
                end,
                ("station_no",),
                region="daejeon",
                policy=policy,
            )
            rows = pd.read_parquet(output).set_index("prediction_at_kst")
            first = rows.loc["2025-06-01 00:00"]
            assert first.target_rental_0_30 == 3
            assert first.estimated_slots_0_30 == 1 and first.estimated_slots_30_60 == 2
            assert first.weight_0_30 == first.weight_30_60 == weight
            assert rows.loc["2025-06-01 00:50"].weight_0_30 == 1
            assert pd.isna(rows.loc["2025-06-01 00:50"].weight_30_60)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_policy_models(tmp_path, region, request, monkeypatch):
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    if region == "seoul":
        plan = seoul_plan(tmp_path)
        train, valid = "2024-01", "2024-02"
        for month in (train, valid):
            build_rental_status(plan.drive, month)
    else:
        plan = request.getfixturevalue("monthly")
        identity_inputs(plan)
        plan = replace(plan, station_identity=True, unified_revision=1)
        train, valid = "2025-06", "2025-07"
    for m in (train, valid):
        plan.generate(m)
    sources = output_profiles(plan.output, region=region)[plan.profile]
    estimates, datasets = {}, {}
    for policy in bundle.policies(region):
        selected = Selection(plan.profile, (train,), valid, valid, policy=policy)
        if policy == "T02":
            selected = replace(selected, seoul_weight=0.4)
        report = period_report(plan.output / plan.profile, (train,), (valid,), policy)
        estimates[policy] = estimate(
            EstimateInput(
                plan.output / plan.profile,
                tmp_path,
                (train,),
                (valid,),
                DEFAULT_HORIZON,
                "lightgbm",
                ((),),
                policy,
            )
        )
        folder = train_model_c(
            plan.datasets,
            tmp_path / "models",
            selected,
            region=region,
            settings={"rounds": 2, "num_threads": 1},
            training_features=(),
            expected_datasets=report.datasets,
        )
        run = read_model_run(folder, "로컬")
        assert bundle.policy_for(run.manifest) == policy
        if policy == "T02":
            assert run.manifest["estimated_weight"] == 0.4
            assert evaluate_saved_model(run, plan.datasets, valid, valid)["estimated_weight"] == 0.4
        assert study_dataset_location(run.manifest, {"local": sources}) == "local"
        datasets[policy] = run.manifest["datasets"]
        assert {row["selected_policy"] for row in datasets[policy]} == {policy}
        assert not any(
            name.startswith(("last_estimate_", "weight_", "estimated_slots_"))
            for name in run.columns
        )
        assert (
            evaluate_saved_model(run, plan.datasets, valid, valid)["target_basis"]
            == run.manifest["target_basis"]
        )
        if region == "daejeon":
            assert run.manifest["target_basis"] == daejeon_policy.BASES[policy]
    assert len({refs[0]["feature_id"] for refs in datasets.values()}) == 1
    if region == "daejeon":
        assert datasets["B"][0]["target_sha256"] == datasets["C"][0]["target_sha256"]
        assert estimates["C"].matrix > estimates["B"].matrix


@pytest.mark.parametrize("private_base", [False, True])
def test_prebuilt_120_append(monthly, private_base):
    from test_daejeon_training import metadata

    from ai_backend.features.daejeon_monthly import source_path, target_path
    from ai_backend.training.prediction_horizons import PredictionHorizon

    month = "2025-06"
    trips = identity_inputs(monthly)
    plan = replace(
        monthly,
        station_identity=True,
        unified_revision=1,
        horizon=PredictionHorizon(120),
    )
    baseline = replace(plan, datasets=monthly.datasets.parent / "baseline")
    baseline.generate(month)
    path = target_path(monthly.drive, month, plan.horizon)
    path.parent.mkdir(parents=True)
    path.write_bytes((baseline.folder(month) / bundle.RECORDED).read_bytes())
    metadata(
        path.with_name("manifest.json"),
        month=month,
        target_basis=daejeon_policy.BASES["A"],
        max_minutes=120,
        gap_policy="within_split",
        sha256=checksum(path),
    )
    metadata(
        path.parents[1] / "manifest.json",
        outputs={month: {"sha256": checksum(path)}},
        identity_sha256=checksum(source_path(monthly.drive, "station_identity", month)),
    )
    current = trips / f"{month}.parquet"
    payload = current.read_bytes()
    current.unlink()
    if private_base:
        plan.generate(month)
        direct = replace(plan, datasets=monthly.drive / "direct")
        direct.generate(month)
        original = fixed_files([direct.folder(month)])
        current.write_bytes(payload)
        receipt = source_path(monthly.drive, "targets", month).with_name(
            "manifest.json"
        )
        metadata(receipt, **json.loads(receipt.read_bytes()), local_only=True)
        with pytest.raises(ValueError, match="로컬 전용"):
            replace(direct, target_policy="B").generate(month)
        assert fixed_files([direct.folder(month)]) == original
        assert not (direct.folder(month) / bundle.ESTIMATED).exists()
        extra = replace(plan, target_policy="B")
        extra.generate(month)
        info = json.loads((extra.folder(month) / "manifest.json").read_bytes())
        assert info["local_only"]
        proof = extra.verify(month)
        with pytest.raises(ValueError, match="로컬 전용"):
            extra.publish(month, proof)
        return
    append_and_check(
        plan,
        month,
        replace(plan, target_policy="B"),
        lambda: current.write_bytes(payload),
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_switch_cache_and_fit_identity(monthly, region, tmp_path, monkeypatch):
    from ai_backend.training import model_c_preparation as preparation
    from ai_backend.training.model_artifacts import fit_identity
    from ai_backend.training.queue_staging import queue_staging
    from ai_backend.training.run_history import dataset_reference

    if region == "daejeon":
        identity_inputs(monthly)
        plan = replace(monthly, station_identity=True, unified_revision=1)
        train, valid = "2025-06", "2025-07"
        first, second = "B", "C"
    else:
        plan = seoul_plan(tmp_path)
        train, valid = "2024-01", "2024-02"
        for m in (train, valid):
            build_rental_status(plan.drive, m)
        first, second = "T01", "T02"
    for m in (train, valid):
        plan.generate(m)
    sources = output_profiles(plan.output, region=region)[plan.profile]
    staged, identities = [], []
    original = preparation.stage_month

    def trace(*args, **kwargs):
        staged.append(kwargs["policy"])
        return original(*args, **kwargs)

    monkeypatch.setattr(preparation, "stage_month", trace)
    with queue_staging():
        for policy in (first, first, second, first):
            with preparation.prepare_model_c_data(
                plan.output,
                plan.profile,
                sources,
                (train,),
                (valid,),
                threads=1,
                region=region,
                training_features=(),
                policy=policy,
            ) as data:
                identities.append(
                    fit_identity(
                        {
                            "datasets": [
                                dataset_reference(item) for item in data.inputs
                            ],
                            "target_basis": data.target_basis,
                        }
                    )
                )
    assert staged == [first, first, second, second, first, first]
    assert identities[0] == identities[1] == identities[3] != identities[2]


@pytest.mark.parametrize(("region", "policy"), [("seoul", "T02"), ("daejeon", "C")])
def test_cli_selection(tmp_path, monkeypatch, region, policy):
    import sys

    from ai_backend.flows import tuning_pipeline
    from ai_backend.training import train_model_c as training
    from ai_backend.training import tune_model_c as tuning

    seen = []

    def capture(root, selection, **options):
        seen.append((selection.policy, tuple(options["training_features"])))
        return {}

    monkeypatch.setattr(
        training,
        "train_model_c",
        lambda root, models, selection, **opts: capture(root, selection, **opts),
    )
    monkeypatch.setattr(
        tuning_pipeline,
        "run_tuning_flow",
        lambda root, selection, space, **opts: capture(root, selection, **opts),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "--region",
            region,
            "--profile",
            "features-unified2-example",
            "--train-months",
            "2025-06",
            "--validation-start",
            "2025-07",
            "--validation-end",
            "2025-07",
            "--target-policy",
            policy,
            "--training-features",
            "month",
        ],
    )
    training.main()
    tuning.main()
    assert seen == [(policy, ("month",))] * 2
    config = tmp_path / "trial.json"
    config.write_text(
        json.dumps(
            {
                "region": region,
                "training_settings": {"rounds": 2},
                "tuning_validation_months": ["2025-07"],
                "training_features": ["month"],
                "target_choice": policy,
            }
        )
    )
    monkeypatch.setattr(sys, "argv", sys.argv[:-4] + ["--settings", str(config)])
    training.main()
    assert seen == [(policy, ("month",))] * 3
    sys.argv.extend(["--target-policy", "B" if region == "daejeon" else "T01"])
    with pytest.raises(SystemExit) as error:
        training.main()
    assert error.value.code == 1 and len(seen) == 3


@pytest.mark.parametrize("after_quality", [False, True])
def test_interrupted_append_keeps_recorded_month(tmp_path, monkeypatch, after_quality):
    from pathlib import Path

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    folder = plan.folder(month)
    first = plan.verify(month)
    originals = {path: checksum(path) for path in folder.iterdir()}
    for m in (month, "2024-02"):
        build_rental_status(plan.drive, m)
    original_replace = Path.replace

    def interrupt(source, destination):
        if not after_quality and destination == folder / "manifest.json":
            raise PermissionError("명세 쓰기 중단")
        result = original_replace(source, destination)
        if after_quality and source.name == "quality.json":
            raise KeyboardInterrupt("품질표 교체 직후")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt if after_quality else PermissionError):
            plan.generate(month)
    assert {p: checksum(p) for p in folder.iterdir()} == originals
    assert plan.verify(month) == first
    plan.generate(month)
    assert plan.verify(month) == first


def test_rules_cannot_swap_weight_or_region(monthly, tmp_path):
    from test_regional_workflow import request_for

    identity_inputs(monthly)
    plan = replace(monthly, station_identity=True, unified_revision=1)
    month = "2025-06"
    plan.generate(month)
    folder = plan.folder(month)
    manifest = folder / "manifest.json"
    info = json.loads(manifest.read_bytes())
    with pytest.raises(ValueError, match="지역"):
        bundle.choose(info, "T02")
    rules = info["target_files"][bundle.ESTIMATED]["rules"]
    request = replace(request_for(tmp_path), unified_revision=1, target_policy="B")
    invalid = {**request.pinned_policy, "estimated_weight": True}
    with pytest.raises(ValueError, match="가중치"):
        replace(request, pinned_policy=invalid)
    with pytest.raises(ValueError, match="가중치"):
        bundle.policy_for({**info, **rules["B"], "profile": plan.profile, "estimated_weight": True})
    rules["B"]["estimated_weight"] = True
    with pytest.raises(ValueError, match="판본"):
        bundle.choose(info, "B")
    rules["B"]["estimated_weight"] = 1.0
    rules["C"]["estimated_weight"] = 1
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="판본"):
        replace(plan, target_policy="C").verify(month)
    with pytest.raises(ValueError, match="단일 정답"):
        bundle.choose({"target_basis": daejeon_policy.BASES["A"]}, "B")


def test_legacy_month_without_manifest_keeps_parquet_estimate(tmp_path):
    from ai_backend.features.unified import validate_manifest
    from ai_backend.training.resource_estimate import EstimateInput, estimate

    month = "2024-01"
    folder = tmp_path / month
    folder.mkdir()
    pd.DataFrame({"station_no": [1, 2]}).to_parquet(folder / "features.parquet", index=False)
    pd.DataFrame({k: [0] for k in DEFAULT_HORIZON.target_columns}).to_parquet(
        folder / bundle.LEGACY, index=False
    )
    request = EstimateInput(
        tmp_path, tmp_path / "models", (month,), (), DEFAULT_HORIZON, "lightgbm", (None,)
    )
    result = estimate(request)
    assert result.upper_bound and result.rows == 1
    validate_manifest({}, "legacy")
    with pytest.raises(ValueError):
        validate_manifest({}, "features-unified2-invalid-r1")


def test_invalid_bundle_manifest_stops_reuse_and_publication(tmp_path):
    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    proof = plan.verify(month)
    manifest = plan.folder(month) / "manifest.json"
    original = json.loads(manifest.read_bytes())
    from ai_backend.features.dataset_catalog import profile_label, training_entries

    assert "확인" in profile_label("features-unified")
    missing_source = json.loads(manifest.read_bytes())
    del missing_source["target_files"][bundle.RECORDED]["sources"]
    for damaged in (
        {k: v for k, v in original.items() if k != "target_files"},
        {k: v for k, v in original.items() if k != "quality_sha256"},
        {**original, "target_files": {bundle.ESTIMATED: None}},
        {**original, "feature_groups": None},
        {k: v for k, v in original.items() if k != "feature_id"},
        missing_source,
    ):
        manifest.write_text(json.dumps(damaged), encoding="utf8")
        assert training_entries(plan.output)
        with pytest.raises(ValueError):
            plan.verify(month)
        with pytest.raises(ValueError):
            plan.generate(month, reuse=True)
        with pytest.raises(ValueError):
            plan.publish(month, proof)


def test_status_corruption_is_not_missing(tmp_path):
    plan = seoul_plan(tmp_path)
    table = build_rental_status(plan.drive, "2024-01")
    table.write_bytes(b"broken")
    with pytest.raises(ValueError, match="판정표 읽기"):
        plan.generate("2024-01")
    assert not plan.folder("2024-01").exists()


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("stage", ["target", "quality", "completed"])
def test_recorded_share_during_estimate_append(tmp_path, monkeypatch, request, region, stage):
    from pathlib import Path
    from shutil import copytree

    from ai_backend.features.dataset_sharing import publish_monthly_dataset

    if region == "seoul":
        plan = seoul_plan(tmp_path)
        month = "2024-01"
        writer = replace(plan, include_estimated_zeros=True)
    else:
        monthly_plan = request.getfixturevalue("monthly")
        prior = identity_inputs(monthly_plan) / "2025-05.parquet"
        payload = prior.read_bytes()
        prior.unlink()
        month = "2025-06"
        plan = replace(monthly_plan, station_identity=True, unified_revision=1)
        writer = replace(plan, target_policy="B")

    plan.generate(month)
    recorded = plan.verify(month)
    shared = plan.publish(month, recorded)
    if region == "seoul":
        for key in (month, "2024-02"):
            build_rental_status(plan.drive, key)
    else:
        prior.write_bytes(payload)
    writer.generate(month)
    proof = writer.verify(month)
    peer = replace(plan, datasets=tmp_path / "peer")
    copytree(plan.folder(month), peer.folder(month))
    reencode_estimate(peer.folder(month))
    assert peer.verify(month) == recorded

    def snapshot():
        return {p: (checksum(p), p.stat().st_mtime_ns) for p in shared.iterdir()}

    if stage == "completed":
        # 기존 명세를 읽은 직후 다른 PC가 추정 정답 게시를 완료한다.
        read = Path.read_bytes
        before = {}

        def finish_after_read(path):
            data = read(path)
            if path == shared / "manifest.json":
                patch.setattr(Path, "read_bytes", read)
                writer.publish(month, proof)
                before.update(snapshot())
            return data

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", finish_after_read)
            assert peer.publish(month, recorded) == shared
        assert before and snapshot() == before
        return

    original_replace = Path.replace
    stop_before = shared / ("quality.json" if stage == "target" else "manifest.json")

    def interrupt(source, destination):
        if destination == stop_before:
            raise KeyboardInterrupt
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            writer.publish(month, proof)
    before = snapshot()
    assert shared / bundle.ESTIMATED in before
    assert peer.publish(month, recorded) == shared
    with pytest.raises((ValueError, FileExistsError), match="판본"):
        publish_monthly_dataset(peer.folder(month), peer.datasets, peer.drive, region=region)
    assert snapshot() == before
    assert writer.publish(month, proof) == shared
    assert peer.publish(month, recorded) == shared


@pytest.mark.parametrize("quality_installed", [False, True])
def test_drive_append_recovers_same_version_only(tmp_path, quality_installed):
    from shutil import copyfile

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    shared = plan.publish(month, plan.verify(month))
    fixed = fixed_files([shared])
    original = (shared / "manifest.json").read_bytes()
    for m in (month, "2024-02"):
        build_rental_status(plan.drive, m)
    extra = replace(plan, include_estimated_zeros=True)
    extra.generate(month)
    proof = extra.verify(month)
    local = plan.folder(month)

    if not quality_installed:
        report = shared / "quality.json"
        saved = report.read_bytes()
        data = json.loads(saved)
        data["group_coverage"]["month"]["valid"] = 0
        report.write_text(json.dumps(data), encoding="utf8")
        (shared / "manifest.json").write_text(
            json.dumps({**json.loads(original), "quality_sha256": checksum(report)}),
            encoding="utf8",
        )
        with pytest.raises(FileExistsError):
            plan.publish(month, plan.verify(month))
        with pytest.raises(ValueError, match="품질"):
            extra.publish(month, proof)
        assert not (shared / bundle.ESTIMATED).exists()
        report.write_bytes(saved)
        (shared / "manifest.json").write_bytes(original)

    # 프로세스가 추정 파일 또는 품질표까지 게시한 뒤 종료된 상태를 만든다.
    target = shared / bundle.ESTIMATED
    target.write_bytes(b"another version")
    if quality_installed:
        copyfile(local / "quality.json", shared / "quality.json")
    with pytest.raises(ValueError if quality_installed else FileExistsError):
        extra.publish(month, proof)
    assert target.read_bytes() == b"another version"
    assert (shared / "manifest.json").read_bytes() == original

    copyfile(local / bundle.ESTIMATED, target)
    stamp = target.stat().st_mtime_ns
    quality = shared / "quality.json"
    correct = quality.read_bytes()
    quality.write_bytes(b"unrelated quality")
    with pytest.raises(ValueError, match="품질표"):
        extra.publish(month, proof)
    assert quality.read_bytes() == b"unrelated quality"
    assert (shared / "manifest.json").read_bytes() == original
    quality.write_bytes(correct)
    assert extra.publish(month, proof) == shared
    assert target.stat().st_mtime_ns == stamp
    assert fixed_files([shared]) == fixed
    for name in ("quality.json", "manifest.json", bundle.ESTIMATED):
        assert checksum(shared / name) == checksum(local / name)
    assert extra.publish(month, proof) == shared


def test_drive_append_rechecks_source_before_copy(tmp_path, monkeypatch):
    from ai_backend.features import dataset_sharing

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    shared = plan.publish(month, plan.verify(month))
    before = {p: checksum(p) for p in shared.iterdir()}
    for key in (month, "2024-02"):
        build_rental_status(plan.drive, key)
    extra = replace(plan, include_estimated_zeros=True)
    extra.generate(month)
    proof = extra.verify(month)
    check = dataset_sharing.check_dataset

    def change_after_check(folder, manifest):
        check(folder, manifest)
        if folder == plan.folder(month):
            (folder / "manifest.json").write_text(
                json.dumps({**manifest, "local_only": True}), encoding="utf8"
            )

    monkeypatch.setattr(dataset_sharing, "check_dataset", change_after_check)
    with pytest.raises(ValueError, match="공유 중 학습셋 파일이 변경"):
        extra.publish(month, proof)
    assert {p: checksum(p) for p in shared.iterdir()} == before


def test_drive_append_serializes_publishers_and_resumes_after_cancel(tmp_path, monkeypatch):
    from pathlib import Path

    from ai_backend.flows.monthly_pipeline import verified_dataset_id

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    recorded = plan.verify(month)
    shared = plan.publish(month, recorded)
    fixed = fixed_files([shared])
    for key in (month, "2024-02"):
        build_rental_status(plan.drive, key)
    extra = replace(plan, include_estimated_zeros=True)
    extra.generate(month)
    proof = extra.verify(month)
    original_replace = Path.replace

    def cancel_at_manifest(source, destination):
        if destination == shared / "manifest.json":
            # 첫 게시자가 품질표를 교체한 동안 다른 게시자가 명세 교체를 시도한다.
            with monkeypatch.context() as nested:
                nested.setattr(Path, "replace", original_replace)
                with pytest.raises(FileExistsError, match="게시 중"):
                    extra.publish(month, proof)
            raise KeyboardInterrupt
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", cancel_at_manifest)
        with pytest.raises(KeyboardInterrupt):
            extra.publish(month, proof)
    manifest = json.loads((shared / "manifest.json").read_bytes())
    assert verified_dataset_id(shared, manifest, "T01") == recorded
    assert not manifest["target_files"][bundle.ESTIMATED]["ready"]
    target = shared / bundle.ESTIMATED
    stamp = target.stat().st_mtime_ns
    assert extra.publish(month, proof) == shared
    assert target.stat().st_mtime_ns == stamp
    complete = json.loads((shared / "manifest.json").read_bytes())
    assert verified_dataset_id(shared, complete, "T01") == recorded
    assert verified_dataset_id(shared, complete, "T02") == proof
    assert fixed_files([shared]) == fixed
    assert not list(shared.glob(".share-*.bak"))


def test_drive_interruption_keeps_recorded_period_readable(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copytree

    from ai_backend.features.dataset_sharing import publish_monthly_dataset
    from ai_backend.flows.monthly_pipeline import verified_dataset_id

    plan = seoul_plan(tmp_path)
    month, validation = "2024-01", "2024-02"
    plan.generate(validation)
    plan.publish(validation, plan.verify(validation))
    plan.generate(month)
    recorded = plan.verify(month)
    shared = plan.publish(month, recorded)
    for key in (month, validation):
        build_rental_status(plan.drive, key)
    extra = replace(plan, include_estimated_zeros=True)
    extra.generate(month)
    estimated = extra.verify(month)
    second_drive = tmp_path / "second"
    interrupted = second_drive / shared.relative_to(plan.drive)
    original_replace = Path.replace

    def snapshot(source, destination):
        if destination == shared / "manifest.json":
            copytree(shared.parent, interrupted.parent)
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", snapshot)
        extra.publish(month, estimated)
    assert not list(shared.glob(".share-*.bak"))
    (backup,) = interrupted.glob(".share-*.bak")
    manifest = json.loads((interrupted / "manifest.json").read_bytes())
    fixed = fixed_files([interrupted])
    before = {p: checksum(p) for p in interrupted.iterdir() if p.is_file()}
    assert verified_dataset_id(interrupted, manifest, "T01") == recorded
    report = period_report(interrupted.parent, (month,), (validation,), "T01")
    assert report.datasets[month] == recorded
    with pytest.raises(ValueError, match=month):
        verified_dataset_id(interrupted, manifest, "T02")
    assert before == {p: checksum(p) for p in interrupted.iterdir() if p.is_file()}

    original = backup.read_bytes()
    backup.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="품질표"):
        publish_monthly_dataset(
            plan.folder(month), plan.datasets, second_drive,
            expected_id=recorded, selected_policy="T01",
        )
    with pytest.raises(ValueError, match="품질표"):
        verified_dataset_id(interrupted, manifest, "T01")
    backup.write_bytes(original)
    assert publish_monthly_dataset(
        plan.folder(month), plan.datasets, second_drive,
        expected_id=estimated, selected_policy="T02",
    ) == interrupted
    assert not backup.exists()
    assert fixed_files([interrupted]) == fixed
    complete = json.loads((interrupted / "manifest.json").read_bytes())
    assert verified_dataset_id(interrupted, complete, "T02") == estimated
    assert verified_dataset_id(interrupted, complete, "T01") == recorded


def test_local_append_recovers_after_process_exit(tmp_path, monkeypatch):
    from contextvars import Context
    from pathlib import Path
    from shutil import copytree

    from ai_backend.local_job import local_job

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    plan.generate(month)
    folder = plan.folder(month)
    recorded = plan.verify(month)
    for m in (month, "2024-02"):
        build_rental_status(plan.drive, m)
    retry = replace(plan, datasets=tmp_path / "restart")
    interrupted = retry.folder(month)
    original_replace = Path.replace

    def snapshot(source, destination):
        if destination == folder / "manifest.json":
            # 별도 사본에는 롤백이나 finally가 실행되지 않은 강제 종료 시점이 남는다.
            copytree(folder, interrupted)
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", snapshot)
        plan.generate(month)
    fixed = fixed_files([interrupted])
    quality = interrupted / "quality.json"
    expected = quality.read_bytes()
    quality.write_bytes(b"unrelated damage")
    with pytest.raises(ValueError, match="품질표"):
        retry.generate(month)
    assert quality.read_bytes() == b"unrelated damage"
    quality.write_bytes(expected)
    # 다른 세션이 명세 교체 직전이면 복구가 진행 중인 품질표를 되돌리면 안 된다.
    with local_job(), pytest.raises(FileExistsError, match="작업"):
        Context().run(retry.generate, month)
    assert quality.read_bytes() == expected
    retry.generate(month)
    assert retry.verify(month) == recorded
    assert replace(retry, include_estimated_zeros=True).verify(month) == replace(
        plan, include_estimated_zeros=True
    ).verify(month)
    assert fixed_files([interrupted]) == fixed
    assert not list(interrupted.glob(".append-*.bak"))
