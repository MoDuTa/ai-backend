"""서울·대전 실제 학습과 Optuna의 기간 근거가 같은 표본을 가리키는지 확인한다."""

import json
from contextlib import nullcontext
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_prediction_horizons import EXPECTED, make_month

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.rebalancing.evaluation.periods import PeriodConflict, check_model_period
from ai_backend.training import train_model_c as model_training
from ai_backend.training.build_targets import (
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.daejeon_policy import BASES, metadata
from ai_backend.training.evaluate_model_c import snapshot_model
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.period_evidence import (
    KST,
    add_optuna_boundaries,
    optuna_period_evidence,
)
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import TrackedRun, read_run_export, tracking_client
from ai_backend.training.study_sharing import publish_study, read_shared_study
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tune_model_c import study_summary, tune_model_c
from ai_backend.training.tuning_origin import trial_origin
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.ui.training_settings_state import TrainingSettingsState

HORIZON = PredictionHorizon(120)


def make_inputs(root, region, *extra):
    for day in (datetime(2025, 6, 30, 21), datetime(2025, 7, 31, 21), *extra):
        features, targets = make_month(root, day, EXPECTED)
        if region == DAEJEON:
            for path in features, targets:
                table = pq.read_table(path).to_pydict()
                table["station_no"] = ["ST0001"] * len(table["station_no"])
                pq.write_table(pa.table(table), path)
        info = {
            "region": region,
            "month": day.strftime("%Y-%m"),
            "max_minutes": 120,
            "target_basis": RECORDED_TARGET_BASIS,
            "target_columns": list(HORIZON.target_columns),
            "target_windows": ["0_30", "30_60", "60_120"],
        }
        if region == DAEJEON:
            info.update(metadata(RECORDED_TARGET_BASIS))
        targets.with_name("manifest.json").write_text(
            json.dumps(info), encoding="utf-8"
        )


def fit_copy_in_process(data, target, algorithm, rounds, params, progress, artifacts):
    # 설정 복사 반복에서는 타깃마다 새 Python 프로세스를 띄우는 비용만 줄인다.
    assert algorithm == "lightgbm"
    artifacts.save(
        target,
        model_training.fit_lightgbm_regressor(data, target, rounds, params, progress),
    )


def refit_saved(tmp_path, model, month):
    state = TrainingSettingsState()
    state.load_model(model)
    source = state.copied_model
    path = train_model_c(
        tmp_path / "sets",
        tmp_path / "models",
        Selection("features-base", ("2025-06",), month, month, 120),
        region=model.region,
        settings=state.resolved(),
        tuning_validation_months=source.optuna_months,
        copied_validation_months=source.validation_months,
        copied_optuna_evidence=source.optuna_evidence,
    )
    return read_model_run(path, "local")


def test_ordinary_settings_copy_keeps_exclusion_without_requiring_study(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(model_training, "tracked_run", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(model_training, "_fit_in_worker", fit_copy_in_process)
    make_inputs(tmp_path / "sets", SEOUL, datetime(2025, 8, 31, 21))
    path = train_model_c(
        tmp_path / "sets",
        tmp_path / "models",
        Selection("features-base", ("2025-06",), "2025-08", "2025-08", 120),
        rounds=1,
    )
    model = read_model_run(path, "local")
    for _ in range(2):
        model = refit_saved(tmp_path, model, "2025-07")
        record = {**model.manifest, "tuning_months": model.tuning_validation_months}
        assert "2025-08" in record["copied_validation_months"]
        assert "2025-08" in model.tuning_validation_months
        with pytest.raises(PeriodConflict, match="2025-08"):
            check_model_period(record, date(2025, 8, 1), "본 실험")
        assert not check_model_period(record, date(2099, 1, 1), "본 실험")
    # 출처가 사라진 구판은 Optuna 근거가 없는 것으로 계속 보수적으로 판정한다.
    del record["copied_validation_months"]
    assert "120분 Optuna 학습 정답 경계" in check_model_period(
        record, date(2099, 1, 1), "본 실험"
    )


def test_model_available_only_after_tracking_and_publication(tmp_path, monkeypatch):
    clock = datetime(2025, 8, 1, 23, 57, 58, tzinfo=KST)
    first_day = date(2025, 8, 2)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.astimezone(tz)

    finish = TrackedRun.finish
    publish = model_training.ModelArtifacts.publish

    def slow_finish(self, folder, *args, **kwargs):
        nonlocal clock
        finish(self, folder, *args, **kwargs)
        assert self.client.get_run(self.id).info.status == "RUNNING"
        clock += timedelta(seconds=5)

    def delayed_publish(self, destination):
        nonlocal clock
        clock += timedelta(seconds=2)
        publish(self, destination)
        assert not (destination / "run.json").exists()
        pending = json.loads((destination / "manifest.json").read_bytes())
        assert "artifact_available_at" not in pending["period_evidence"]
        assert "모델 사용 가능 시각" in check_model_period(
            pending, first_day, "본 실험", lead_minutes=2
        )

    monkeypatch.setattr(model_training, "datetime", Clock)
    monkeypatch.setattr(model_training, "_fit_in_worker", fit_copy_in_process)
    monkeypatch.setattr(TrackedRun, "finish", slow_finish)
    monkeypatch.setattr(model_training.ModelArtifacts, "publish", delayed_publish)
    make_inputs(tmp_path / "sets", SEOUL)
    tracking = tmp_path / "tracking"
    path = train_model_c(
        tmp_path / "sets",
        tmp_path / "models",
        Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120),
        rounds=1,
        tracking_dir=tracking,
        require_tracking=True,
    )
    manifest = json.loads((path / "manifest.json").read_bytes())
    evidence = manifest["period_evidence"]
    assert evidence["artifact_available_at"] == "2025-08-01T23:58:05+09:00"
    assert "available_at" not in evidence
    assert check_model_period(manifest, first_day, "본 실험", lead_minutes=2) == [
        "모델 사용 가능 시각"
    ]
    assert not check_model_period(manifest, first_day, "본 실험", lead_minutes=0)
    assert not check_model_period(
        manifest, first_day, "회고 T", lead_minutes=2, retrospective=True
    )
    with pytest.raises(PeriodConflict):
        check_model_period(manifest, date(2025, 7, 31), "회고 T", retrospective=True)
    with pytest.raises(PeriodConflict):
        check_model_period(
            {
                **manifest,
                "period_evidence": {
                    **evidence,
                    "available_at": evidence["artifact_available_at"],
                },
            },
            first_day,
            "회고 T",
            lead_minutes=2,
            retrospective=True,
        )
    client = tracking_client(tracking)
    assert client.get_run(manifest["mlflow_run_id"]).info.status == "FINISHED"
    assert read_run_export(path)["info"]["status"] == "FINISHED"
    logged = client.download_artifacts(manifest["mlflow_run_id"], "manifest.json")
    assert Path(logged).read_bytes() == (path / "manifest.json").read_bytes()


@pytest.mark.parametrize("region", [SEOUL, DAEJEON])
def test_study_and_saved_model_record_actual_boundaries(tmp_path, monkeypatch, region):
    monkeypatch.setattr(model_training, "tracked_run", lambda *a, **kw: nullcontext())
    datasets = tmp_path / "sets"
    make_inputs(datasets, region, datetime(2025, 8, 31, 21))
    choice = Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120)
    space = build_tuning_space(
        "lightgbm", ranges={}, fixed_settings={"rounds": 1, "num_threads": 1}
    )
    events = []
    study = tune_model_c(
        datasets, choice, space, region=region, n_trials=1, on_progress=events.append
    )
    assert events[-1].model_count == 6 and events[-1].region == region
    assert events[-1].study_uuid == study.user_attrs["study_uuid"]
    report = study_summary(study)
    drive = tmp_path / "drive"
    drive.mkdir()
    digest = publish_study(drive, report)
    shared = read_shared_study(drive, report["study_uuid"], digest, region=region)
    origin = trial_origin(shared, shared["ranking"][0]["trial"])
    assert origin["target_boundaries"] == report["target_boundaries"]
    assert {"execution_id", "updated_at_utc", "artifact_available_at"}.isdisjoint(
        shared
    )
    started = datetime.now(KST)
    fitted = train_model_c(
        datasets,
        tmp_path / "models",
        choice,
        region=region,
        tracking_dir=tmp_path / "tracking",
        settings=origin["training_settings"],
        **(
            {"tuning_origin": origin, "source_study": shared}
            if region == SEOUL
            else {
                "tuning_validation_months": ("2025-07",),
                "copied_optuna_evidence": optuna_period_evidence(shared),
            }
        ),
    )
    manifest = json.loads((fitted / "manifest.json").read_bytes())
    evidence = manifest["period_evidence"]
    finished = datetime.fromisoformat(evidence["artifact_available_at"])
    assert started <= finished <= datetime.now(KST)
    assert "available_at" not in evidence
    rows = {
        row["partition"]: row for row in evidence["targets"] if row["minutes"] == 120
    }
    assert len(evidence["targets"]) == 12
    for split in ("training", "optuna_training"):
        assert rows[split]["prediction_at"] == "2025-06-30T22:00:00+09:00"
        assert (
            rows[split]["target_end"]
            == rows[split]["split_end"]
            == "2025-07-01T00:00:00+09:00"
        )
    for split in ("validation", "optuna_validation"):
        assert rows[split]["prediction_at"] == "2025-07-31T22:00:00+09:00"
        assert (
            rows[split]["target_end"]
            == rows[split]["split_end"]
            == "2025-08-01T00:00:00+09:00"
        )

    record = {**manifest, "tuning_months": manifest["tuning_validation_months"]}
    assert check_model_period(record, date(2025, 8, 2), "본 실험") == [
        "모델 사용 가능 시각"
    ]
    future = max(finished.date(), date(2025, 8, 2)) + timedelta(days=2)
    assert not check_model_period(record, future, "본 실험", lead_minutes=2)
    selected = read_model_run(fitted, "local")
    monkeypatch.setattr(model_training, "_fit_in_worker", fit_copy_in_process)
    # Study는 7월에 검증했다. 새 모델의 8월 검증이 Study의 종료일을 밀면 안 된다.
    refit = refit_saved(tmp_path, selected, "2025-08")
    refit = refit_saved(tmp_path, refit, "2025-07")
    assert refit.tuning_validation_months == ("2025-07", "2025-08")
    assert refit.manifest["copied_validation_months"] == ["2025-08"]
    copied_rows = refit.manifest["period_evidence"]["targets"]
    assert [r for r in copied_rows if r["partition"].startswith("optuna_")] == [
        r for r in evidence["targets"] if r["partition"].startswith("optuna_")
    ]
    assert not check_model_period(
        {**refit.manifest, "tuning_months": refit.tuning_validation_months},
        future,
        "본 실험",
    )
    changed = {
        **evidence,
        "artifact_available_at": future.isoformat() + "T00:00:00+09:00",
    }
    (fitted / "manifest.json").write_text(
        json.dumps({**manifest, "period_evidence": changed}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="모델 파일이 변경됐습니다"):
        snapshot_model(selected, tmp_path / "snapshot")
    evidence["targets"].remove(rows["optuna_validation"])
    assert check_model_period(record, future, "본 실험") == [
        "120분 Optuna 검증 정답 경계"
    ]
    rows["optuna_training"]["target_end"] = "2025-07-01T00:10:00+09:00"
    with pytest.raises(ValueError, match="정답 종료 시각"):
        check_model_period(record, future, "본 실험")


def test_generated_boundaries_keep_partial_evidence_and_cutoff_checks():
    row = {
        "partition": "training",
        "kind": "transactions",
        "minutes": 120,
        "prediction_at": "2025-06-30T22:00:00+09:00",
        "split_end": "2025-07-01T00:00:00+09:00",
    }
    evidence = {
        "schema_version": 1,
        "artifact_available_at": "2025-07-01T00:00:00+09:00",
        "targets": [row],
    }
    record = {"training_months": ["2025-06"], "period_evidence": evidence}
    missing = check_model_period(record, date(2025, 7, 2), "검증")
    assert {"targets[0].target_end", "120분 학습 정답 경계"} <= set(missing)
    # 종료 시각 증빙이 누락돼도 예측 시각과 120분으로 마감 침범을 알 수 있다.
    with pytest.raises(PeriodConflict, match="분할 경계"):
        check_model_period(record, date(2025, 7, 1), "검증", lead_minutes=2)


@pytest.mark.parametrize(
    "partition, field",
    [
        ("training", "training_months"),
        ("validation", "validation_months"),
        ("optuna_training", "optuna_training_months"),
        ("optuna_validation", "tuning_months"),
    ],
)
def test_generated_boundaries_reject_gap_in_each_partition(partition, field):
    row = {
        "partition": partition,
        "kind": "transactions",
        "minutes": 120,
        "prediction_at": "2025-05-31T22:10:00+09:00",
        "target_end": "2025-06-01T00:10:00+09:00",
        "split_end": "2025-09-15T00:00:00+09:00",
    }
    evidence = {"schema_version": 1, "targets": [row]}
    record = {"training_months": ["2025-04"], "period_evidence": evidence}
    group = evidence if field == "optuna_training_months" else record
    group[field] = ["2025-05", "2025-07"]
    with pytest.raises(PeriodConflict, match="split_end"):
        check_model_period(record, date(2025, 9, 2), "검증")
    # split_end가 빠졌어도 실제 정답 종료가 6월을 침범한 사실은 확인할 수 있다.
    del row["split_end"]
    with pytest.raises(PeriodConflict, match="분할 경계"):
        check_model_period(record, date(2025, 9, 2), "검증")


def test_contiguous_months_use_partition_end_not_observation_cutoff():
    row = {
        "partition": "training",
        "kind": "transactions",
        "minutes": 120,
        "prediction_at": "2025-05-31T22:10:00+09:00",
        "target_end": "2025-06-01T00:10:00+09:00",
        "split_end": "2025-07-01T00:00:00+09:00",
    }
    record = {
        "training_months": ["2025-05", "2025-06"],
        "period_evidence": {"schema_version": 1, "targets": [row]},
    }
    missing = check_model_period(record, date(2025, 7, 1), "검증", lead_minutes=2)
    assert "120분 학습 정답 경계" in missing  # 마지막 6월 표본은 아직 없음
    row.update(
        prediction_at="2025-06-30T21:50:00+09:00",
        target_end="2025-06-30T23:50:00+09:00",
    )
    missing = check_model_period(record, date(2025, 7, 1), "검증", lead_minutes=2)
    assert "120분 학습 정답 경계" not in missing
    row.update(
        prediction_at="2025-06-30T22:00:00+09:00",
        target_end="2025-07-01T00:00:00+09:00",
    )
    with pytest.raises(PeriodConflict, match="분할 경계"):
        check_model_period(record, date(2025, 7, 1), "검증", lead_minutes=2)


def test_cli_checks_study_months_before_loading_training_data(
    tmp_path, monkeypatch, capsys
):
    import sys

    study = {
        "max_minutes": 120,
        "training_months": ["2025-06"],
        "validation_months": ["2025-07"],
        "target_boundaries": [],
    }
    evidence = optuna_period_evidence(study)
    payload = {
        "training_settings": {},
        "tuning_validation_months": ["2025-07", "2025-08"],
        "optuna_period_evidence": evidence,
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model_c",
            "--settings",
            str(path),
            "--max-minutes",
            "120",
            "--profile",
            "features-base",
            "--train-months",
            "2025-06",
            "--validation-start",
            "2025-07",
            "--validation-end",
            "2025-07",
        ],
    )
    monkeypatch.setattr(
        model_training, "train_model_c", lambda *a, **k: pytest.fail("학습 진입")
    )
    with pytest.raises(SystemExit) as exc:
        model_training.main()
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "Study 검증 월(2025-07)" in error
    assert "tuning_validation_months(2025-07, 2025-08)" in error
    with pytest.raises(ValueError, match="Study 검증 월"):
        add_optuna_boundaries([], evidence, ("2025-08",))
    payload["tuning_validation_months"] = ["2025-07"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert model_training.load_refit_config(path)[1] == ("2025-07",)


def test_legacy_settings_check_recorded_validation_boundary():
    row = {
        "partition": "validation",
        "kind": "transactions",
        "minutes": 120,
        "prediction_at": "2025-07-31T22:00:00+09:00",
        "target_end": "2025-08-01T00:00:00+09:00",
        "split_end": "2025-08-01T00:00:00+09:00",
    }
    old = {"training_months": ["2025-06"], "targets": [row]}
    saved = add_optuna_boundaries([], old, ("2025-07",))
    assert saved["targets"][0]["partition"] == "optuna_validation"
    with pytest.raises(ValueError, match="검증 월 2025-07.*2025-07, 2025-08"):
        add_optuna_boundaries([], old, ("2025-07", "2025-08"))


def test_seoul_attests_only_estimates_retained_after_masking(tmp_path):
    sources = {
        "2025-06": make_month(tmp_path, datetime(2025, 6, 30, 21), EXPECTED),
        "2025-07": make_month(tmp_path, datetime(2025, 7, 1, 21), EXPECTED),
    }
    for month, (_, target) in sources.items():
        target.with_name("manifest.json").write_text(
            json.dumps({"target_basis": ESTIMATED_TARGET_BASIS}), encoding="utf-8"
        )
        data = pq.read_table(target).to_pydict()
        for lo, hi in HORIZON.intervals:
            data[f"last_estimate_{lo}_{hi}"] = pa.array(
                [None] * 18, type=pa.timestamp("us")
            )
        # 직후 4주 내 근거가 확인될 수 없는 표본은 마스킹한다. 오래된 표식의
        # 경우에도 데이터 파일에 없는 실제 공개 시각을 기록하지 않는다.
        stamp = (
            datetime(2025, 6, 30, 22)
            if month == "2025-06"
            else datetime(2025, 7, 1, 22)
        )
        data["last_estimate_60_120"] = [stamp, *([None] * 17)]
        pq.write_table(pa.table(data), target)
    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2025-06",),
        ("2025-07",),
        threads=1,
        horizon=HORIZON,
    ) as prepared:
        # 추정 시각은 정답 근거 집계에만 쓰고 모델 입력에는 노출하지 않는다.
        assert not any(name.startswith("last_estimate_") for name in prepared.columns)
        rows = [row for row in prepared.target_boundaries if row["minutes"] == 120]
    assert "include_estimated_zeros" not in rows[0]
    assert rows[1]["include_estimated_zeros"]
    assert "estimated_zero" not in rows[1]


@pytest.mark.parametrize("policy", ["B", "C"])
@pytest.mark.parametrize("minute, retained", [(0, True), (10, False)])
def test_daejeon_estimated_slots_follow_120m_split_boundary(
    tmp_path, policy, minute, retained
):
    make_inputs(tmp_path, DAEJEON)
    sources = {}
    basis = BASES[policy]
    for month in ("2025-06", "2025-07"):
        folder = tmp_path / "features-base" / month
        target = folder / "targets.parquet"
        sources[month] = (folder / "features.parquet", target)
        manifest = folder / "manifest.json"
        info = json.loads(manifest.read_bytes())
        info.update(metadata(basis), target_basis=basis, include_estimated_zeros=True)
        manifest.write_text(json.dumps(info), encoding="utf-8")

        # 월말 22:00 표본은 자정에 끝나고, 22:10 표본은 다음 분할로 넘어간다.
        data = pq.read_table(target).to_pydict()
        times = data["prediction_at_kst"]
        for lo, hi in HORIZON.intervals:
            slots = [
                int(hi == 120 and t.hour == 22 and t.minute == minute) for t in times
            ]
            data[f"estimated_slots_{lo}_{hi}"] = slots
            data[f"weight_{lo}_{hi}"] = [
                info["estimated_weight"] if count else 1.0 for count in slots
            ]
        pq.write_table(pa.table(data), target)

    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2025-06",),
        ("2025-07",),
        threads=1,
        region=DAEJEON,
        horizon=HORIZON,
    ) as prepared:
        assert not any(
            name.startswith(("estimated_slots_", "weight_"))
            for name in prepared.columns
        )
        rows = [row for row in prepared.target_boundaries if row["minutes"] == 120]
    assert {row["partition"] for row in rows} == {"training", "validation"}
    for row in rows:
        assert row["target_end"] == row["split_end"]
        assert row.get("include_estimated_zeros", False) is retained


@pytest.mark.parametrize("region", [SEOUL, DAEJEON])
def test_retrospective_t_requires_each_month_and_recognizes_verified_empty_month(
    tmp_path, monkeypatch, region
):
    import duckdb

    from ai_backend.rebalancing.evaluation.periods import InsufficientInput
    from ai_backend.rebalancing.evaluation.preflight import Preflight
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.training.period_evidence import target_boundaries

    monkeypatch.chdir(tmp_path)
    days = (date(2025, 4, 2),)
    training = ("2025-01", "2025-02")
    validation = ("2025-03",)
    cutoffs = dict.fromkeys(training + validation, date(2025, 3, 1))
    cutoffs["2025-03"] = date(2025, 4, 1)
    paths = {}
    with duckdb.connect() as db:
        for month, point in zip(training + validation, (None, 1, 2), strict=True):
            path = tmp_path / f"{month}.parquet"
            pq.write_table(
                pa.table(
                    {
                        "prediction_at_kst": [
                            datetime.fromisoformat(f"{month}-15T18:00:00")
                        ],
                        "target_rental_60_120": pa.array([point], type=pa.int32()),
                        "target_return_60_120": pa.array([point], type=pa.int32()),
                    }
                ),
                path,
            )
            paths[month] = path
        rows = target_boundaries(
            db, paths, cutoffs, training, ((60, 120),), estimates=None
        )

    assert rows[0]["empty_month"] == "2025-01" and "target_end" not in rows[0]
    metadata = {
        "training_months": training,
        "validation_months": validation,
        "period_evidence": {"schema_version": 1, "targets": rows[1:]},
    }
    area = get_region(region)
    warning = "120분 학습 정답 경계 (2025-01)"
    with (
        pytest.raises(InsufficientInput, match="2025-01"),
        Preflight(area, days, "training", "main", "main", lead_minutes=2) as audit,
    ):
        audit.model(metadata, days[0], "T 학습일", retrospective=True)
    with Preflight(
        area, days, "training", "development", "dev", lead_minutes=2
    ) as audit:
        audit.model(metadata, days[0], "T 학습일", retrospective=True)
    assert json.loads(audit.path.read_bytes())["model_missing"] == [warning]

    metadata["period_evidence"]["targets"] = rows
    with Preflight(area, days, "training", "main", "complete", lead_minutes=2) as audit:
        audit.model(metadata, days[0], "T 학습일", retrospective=True)
    assert not audit.report["model_missing"]

    optuna = add_optuna_boundaries(
        [], {"training_months": list(training), "targets": rows}, validation
    )
    assert optuna["targets"][0] == {**rows[0], "partition": "optuna_training"}
    metadata.update(tuning_months=validation)
    metadata["period_evidence"] = {
        **optuna,
        "targets": rows + optuna["targets"][1:],
    }
    assert check_model_period(metadata, days[0], "회고 T", retrospective=True) == [
        "120분 Optuna 학습 정답 경계 (2025-01)"
    ]
