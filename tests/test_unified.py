"""공통 학습셋 회귀 검사. 모든 파일은 임시 Drive에서 생성한다."""

import gzip
import json
from dataclasses import replace
from time import perf_counter

import duckdb
import pandas as pd
import psutil
import pyarrow.parquet as pq
import pytest
from test_daejeon_context import annual
from test_daejeon_training import metadata
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_monthly_feature_selection import write_fixture, write_rentals
from test_regional_workflow import request_for

from ai_backend.features.daejeon_monthly import source_path
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles, profile_groups
from ai_backend.features.registry import HOLIDAY_FILES, WEATHER_FILES
from ai_backend.flows.feature_experiments import plan_feature_experiments
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.flows.workflow_state import WorkflowRequest, prepare_workflow_request
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.feature_coverage import period_report
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.train_model_c import Selection, train_model_c


def build(plan, months):
    sources = {}
    seconds = 0
    for month in months:
        plan.prepare(month)
        before = perf_counter()
        plan.generate(month)
        seconds += perf_counter() - before
        folder = plan.folder(month)
        sources[month] = (
            folder / "features.parquet",
            folder / "targets_recorded.parquet",
        )
        assert plan.verify(month)
        plan.publish(month, plan.verify(month))
        assert duckdb.sql(
            "select count(*), count(distinct (station_no,prediction_at_kst)) from read_parquet(?)",
            params=[str(sources[month][0])],
        ).fetchall()[0] == (
            plan_rows := pq.read_metadata(sources[month][0]).num_rows,
            plan_rows,
        )
        assert plan.generate(month) is None
    assert profile_groups(plan.profile, sources) == plan.features
    assert len({str(pq.read_schema(f)) for f, _ in sources.values()}) == 1
    before = perf_counter()
    assert output_profiles(plan.output, region=plan.region)[plan.profile] == sources
    listing = perf_counter() - before
    before = perf_counter()
    data = period_report(plan.output / plan.profile, months[:2], months[2:])
    elapsed = perf_counter() - before
    print(
        plan.region,
        seconds,
        listing,
        elapsed,
        getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**20,
        data.groups["weather"].training.label,
        data.groups["weather"].validation.label,
    )
    return sources


def check_periods(plan, months, monkeypatch):
    folder = plan.output / plan.profile
    stamps = {p: p.stat().st_mtime_ns for p in folder.glob("*/*")}

    def unexpected(*args):
        pytest.fail("기간 집계가 Parquet을 읽었습니다.")

    with monkeypatch.context() as patch:
        patch.setattr(pq, "read_schema", unexpected)
        patch.setattr(pq, "read_metadata", unexpected)
        a, b, c = months
        both = period_report(folder, (a, b), (c,))
        second = period_report(folder, (b,), (c,))
        first = period_report(folder, (a,), (c,))
        absent = period_report(folder, (b,), (a,))
    assert [m.month for m in both.monthly] == [a, b, c]
    assert [m.role for m in both.monthly] == ["학습", "학습", "검증"]
    assert both.monthly[0].groups["weather"] == 0
    assert all(m.targets for m in both.monthly)
    assert first.groups["weather"].status == "학습 불가"
    assert both.groups["weather"].training.missing_months == (a,)
    assert "weather" not in first.selectable
    assert absent.groups["weather"].status == "검증 자료 없음"
    assert "weather" in absent.selectable and "weather" not in absent.automatic
    assert both.groups["weather"].status == "일부 결측"
    assert set(second.datasets.items()) <= set(both.datasets.items())
    x, y = [
        r.groups["weather"].columns["precipitation_1h_mm"][0] for r in (both, second)
    ]
    assert x.valid == y.valid > 0 and x.rows > y.rows
    assert x.rows == first.groups["weather"].training.rows + y.rows
    assert (
        second.groups["weather"].validation.valid
        == second.groups["weather"].validation.rows
    )
    assert stamps == {p: p.stat().st_mtime_ns for p in folder.glob("*/*")}


def hours(year):
    return pd.DatetimeIndex(
        [
            f"{year}-06-01 00:00",
            *pd.date_range(f"{year}-06-30 23:00", f"{year}-07-31 22:00", freq="h"),
        ]
    )


def test_seoul(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-06")
    write_rentals(drive, "2024-07")
    with gzip.open(drive / WEATHER_FILES.format(year=2024), "wt") as f:
        print(
            "observed_at_kst,nx,ny,temperature_c,precipitation_1h_mm,relative_humidity_pct,wind_speed_ms",
            file=f,
        )
        for t in hours(2024):
            print(f"{t},60,127,8.5,0,62,1.2", file=f)
    plan = MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)
    sources = build(plan, ("2024-05", "2024-06", "2024-07"))
    check_periods(plan, tuple(sources), monkeypatch)
    assert duckdb.sql(
        "select count(bus_avg_boardings) from read_parquet(?)",
        params=[str(sources["2024-05"][0])],
    ).fetchall() == [(0,)]

    updated = replace(plan, unified_revision=2)
    updated.generate("2024-06")
    assert updated.verify("2024-06") == plan.verify("2024-06")
    assert (
        json.loads((updated.folder("2024-06") / "manifest.json").read_bytes())[
            "reused_revision"
        ]
        == 1
    )
    quality = plan.folder("2024-05") / "quality.json"
    manifest = quality.with_name("manifest.json")
    original = manifest.read_bytes()
    wrong = json.loads(quality.read_bytes())
    wrong["dataset_id"] = "another"
    quality.write_text(json.dumps(wrong))
    manifest.write_text(
        json.dumps({**json.loads(original), "quality_sha256": checksum(quality)})
    )
    with pytest.raises(ValueError, match="품질표"):
        plan.verify("2024-05")
    manifest.write_bytes(original)
    quality.write_bytes(b"{}")
    with pytest.raises(ValueError, match="미확인"):
        period_report(plan.output / plan.profile, ("2024-05",), ("2024-06",))
    with pytest.raises(ValueError, match="품질표"):
        plan.publish("2024-05", "bad")
    (drive / WEATHER_FILES.format(year=2024)).write_bytes(b"broken")
    with pytest.raises((ValueError, duckdb.Error)):
        replace(plan, unified_revision=2).generate("2024-05")
    assert not replace(plan, unified_revision=2).folder("2024-05").exists()


def with_weather(monthly):
    annual(
        monthly.drive,
        "weather_filled",
        pd.DataFrame(
            {
                "nx": 66,
                "ny": 101,
                "observed_at_kst": hours(2025),
                "temperature_c": 8.5,
                "precipitation_1h_mm": 0,
                "relative_humidity_pct": 62,
                "wind_speed_ms": 1.2,
                "precipitation_type": 0,
            }
        ),
    )
    holiday = monthly.drive / HOLIDAY_FILES.format(year=2025)
    holiday.parent.mkdir(parents=True, exist_ok=True)
    item = {"locdate": 20250601, "isHoliday": "Y", "dateName": "예시"}
    holiday.write_text(
        json.dumps({"response": {"body": {"items": {"item": item}}}}), encoding="utf8"
    )
    return replace(monthly, unified_revision=1)


def test_daejeon(monthly, tmp_path, monkeypatch):
    plan = with_weather(monthly)
    stations = source_path(plan.drive, "monthly_stations", "2025-05")
    table = pd.read_parquet(stations)
    extra = table[table.snapshot_month == "2025-05"].copy()
    extra.snapshot_month = "2025-04"
    extra.month_end_exclusive_kst = pd.Timestamp("2025-05-01")
    pd.concat([extra, table]).to_parquet(stations, index=False)
    metadata(
        stations.parent.parent / "manifest.json",
        trip_checksums={"2025-04": "apr", "2025-05": "may", "2025-06": "june"},
        outputs={"monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 8}},
    )
    target = source_path(plan.drive, "targets", "2025-05")
    target.parent.mkdir(parents=True)
    june = source_path(plan.drive, "targets", "2025-06")
    rows = pd.read_parquet(june)
    rows.prediction_at_kst -= pd.Timedelta(days=31)
    rows.to_parquet(target, index=False)
    info = json.loads(june.with_name("manifest.json").read_bytes())
    info.update(month="2025-05", sha256=checksum(target))
    target.with_name("manifest.json").write_text(json.dumps(info))
    months = ("2025-05", "2025-06", "2025-07")
    build(plan, months)
    check_periods(plan, months, monkeypatch)
    request = replace(request_for(tmp_path), unified_revision=1, training=months[:2])
    pinned = prepare_workflow_request(request)
    assert (
        "weather" not in pinned.training_features
        and "holidays" in pinned.training_features
    )
    assert WorkflowRequest(**pinned.to_record()) == pinned
    plans = plan_feature_experiments(
        tmp_path / "jobs", request, mode="all", vary=("month",)
    )
    assert len(plans) == 2 and all(
        p.spec.request.pinned_datasets == pinned.pinned_datasets for p in plans
    )
    with pytest.raises(ValueError, match="자동 조합"):
        plan_feature_experiments(
            tmp_path / "jobs",
            replace(request, training_features=("weather",)),
            mode="all",
        )


@pytest.mark.parametrize(
    "algorithm,settings",
    [
        ("lightgbm", {"rounds": 2, "num_threads": 1}),
        ("xgboost", {"rounds": 2, "nthread": 1, "max_bin": 32}),
        ("catboost", {"rounds": 2, "thread_count": 1, "depth": 3}),
        ("random_forest", {"n_estimators": 3, "n_jobs": 1, "min_samples_leaf": 2}),
    ],
)
def test_models(monthly, tmp_path, algorithm, settings):
    plan = with_weather(monthly)
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    selection = Selection(plan.profile, ("2025-06",), "2025-07", "2025-07")
    saved = train_model_c(
        plan.datasets,
        tmp_path / "models",
        selection,
        region="daejeon",
        algorithm=algorithm,
        settings=settings,
        training_features=("weather", "holidays", "precipitation"),
    )
    run = read_model_run(saved, "로컬")
    from ai_backend.ui.training_settings_state import TrainingSettingsState

    restored = TrainingSettingsState()
    restored.load_model(run)
    assert (
        restored.training_features
        == run.training_features
        == ("holidays", "precipitation", "weather")
    )
    assert restored.copied_model.validation_months == ("2025-07",)
    assert "holiday_name" in run.columns and "temperature_c" in run.columns
    assert run.manifest["training_rows"]["rental_0_30"] == 290
    report = evaluate_saved_model(run, plan.datasets, "2025-07", "2025-07")
    recorded = json.loads((saved / "metrics.json").read_bytes())
    catalog = saved_report(run)
    assert catalog["feature_columns"] == report["feature_columns"] == list(run.columns)
    assert (
        catalog["training_features"]
        == report["training_features"]
        == list(run.training_features)
    )
    assert report["selection_score"] == pytest.approx(recorded["selection_score"])
    assert catalog["selection_score"] == pytest.approx(recorded["selection_score"])
    assert set(catalog["target_averages"]["overall"]) == {"mae", "mse", "rmse"}
    for key in ("wape", "r2", "bias", "mae", "mse", "rmse"):
        assert recorded["pooled_flows"][key] is not None
    for result in (catalog, report):
        assert result["pooled_flows"] == pytest.approx(recorded["pooled_flows"])
        for key, score in recorded["overall"].items():
            assert result["overall"][key] == pytest.approx(score)
            assert result["monthly"]["2025-07"][key] == pytest.approx(score)


def test_feature_nulls_do_not_change_evaluation_population(monthly, tmp_path):
    """같은 정답에 대해 V3 전체 열과 공통 판본의 필수·부분 선택을 비교한다."""
    plan = with_weather(monthly)
    training, validation = "2025-06", "2025-07"
    weather = source_path(plan.drive, "weather_filled", training).with_name(
        "2025.parquet"
    )
    records = pd.read_parquet(weather)
    annual(
        plan.drive,
        "weather_filled",
        records.loc[records.observed_at_kst < "2025-06-30"],
    )
    for month in (training, validation):
        plan.generate(month)
        # V3 기본 학습셋과 공통 판본의 대여소·시각·정답이 동일하다.
        pd.testing.assert_frame_equal(
            pd.read_parquet(monthly.folder(month) / "targets.parquet"),
            pd.read_parquet(plan.folder(month) / "targets_recorded.parquet"),
        )
    coverage = period_report(plan.output / plan.profile, (training,), (validation,))
    assert coverage.groups["weather"].status == "검증 자료 없음"
    assert "weather" not in coverage.automatic
    assert not coverage.groups["dc"].training.valid
    assert not coverage.groups["dc"].validation.valid

    def fit(dataset, groups):
        path = train_model_c(
            dataset.datasets,
            tmp_path / "models",
            Selection(dataset.profile, (training,), validation, validation),
            region="daejeon",
            settings={"rounds": 2, "num_threads": 1},
            expected_datasets=coverage.datasets if groups is not None else None,
            training_features=groups,
        )
        model = read_model_run(path, "로컬")
        assert model.training_features == groups
        assert ("temperature_c" in model.columns) == (groups == ("weather",))
        if groups is not None:
            assert [d["sha256"] for d in model.manifest["datasets"]] == [
                coverage.datasets[training],
                coverage.datasets[validation],
            ]
        report = saved_report(model)
        assert report["selection_score"] is not None
        assert "selection_unavailable_reason" not in report
        if groups == ("weather",):
            rescored = evaluate_saved_model(
                model, dataset.datasets, validation, validation
            )
            assert rescored["pooled_flows"] == pytest.approx(report["pooled_flows"])
        return report

    # 첫날 두 대여소 288행 + 월말 첫 구간 2행, 둘째 구간 1행.
    for dataset, groups in ((monthly, None), (plan, ()), (plan, ("weather",))):
        result = fit(dataset, groups)
        for target, row in result["overall"].items():
            assert row["candidate_samples"] == 290
            assert row["samples"] == (290 if target.endswith("_0_30") else 289)
            assert result["monthly"][validation][target] == row
        assert result["pooled_flows"]["candidate_samples"] == 1160
        assert result["pooled_flows"]["samples"] == 1158


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_seoul_preserves_targets_and_requires_evidence(tmp_path, minutes):
    from ai_backend.features.registry import RENTAL_COUNTS
    from ai_backend.training.prediction_horizons import PredictionHorizon

    drive = tmp_path / "drive"
    write_fixture(drive)
    path = drive / RENTAL_COUNTS / "2024-05.parquet"
    pd.DataFrame(
        {
            "bucket_start_kst": pd.date_range(
                "2024-05-06 07:00", periods=12, freq="10min"
            ),
            "station_no": "1",
            "rental_count": 1,
            "return_count": 0,
        }
    ).to_parquet(path, index=False)
    plan = MonthlyPipeline(
        drive, tmp_path / "sets", (), "seoul", horizon=PredictionHorizon(minutes)
    )
    common = replace(plan, unified_revision=1)
    for item in (plan, common):
        item.generate("2024-05")
        assert item.verify("2024-05")
    target = pd.read_parquet(common.folder("2024-05") / "targets_recorded.parquet")
    pd.testing.assert_frame_equal(
        target, pd.read_parquet(plan.folder("2024-05") / "targets.parquet")
    )
    assert target.target_return_0_30.min() == 0
    with pytest.raises(ValueError, match="판정표"):
        replace(common, include_estimated_zeros=True).generate("2024-05")
    with pytest.raises(ValueError, match="필수 입력"):
        common.generate("2024-06")


def test_common_cli_blocks_private_custom_output_on_drive(tmp_path, monkeypatch, capsys):
    import sys

    import pyarrow as pa

    from ai_backend.features.build_monthly_dataset import main
    from ai_backend.features.custom_features import (
        CustomFeature,
        register_custom_feature,
    )

    drive = tmp_path / "drive"
    write_fixture(drive)
    name = "raw/visitors/may.parquet"
    path = drive / name
    path.parent.mkdir(parents=True)
    table = pa.table({"id": [1], "at": ["2024-05-06 07:00"], "x": [2]})
    pq.write_table(table.replace_schema_metadata({b"local_only": b"true"}), path)
    register_custom_feature(
        drive, CustomFeature("방문자", (name,), "station", ("id",), "at", ("x",), 10)
    )
    shared = drive / "sets"
    args = [
        "build", "--drive-root", str(drive), "--month", "2024-05",
        "--unified-revision", "1", "--output-dir",
    ]
    monkeypatch.setattr(sys, "argv", [*args, str(tmp_path / "other" / ".." / "drive" / "sets")])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1 and "로컬 전용" in capsys.readouterr().err
    assert not shared.exists()

    local = tmp_path / "sets"
    monkeypatch.setattr(sys, "argv", [*args, str(local)])
    main()
    manifest = next(local.glob("features-*/2024-05/manifest.json"))
    assert json.loads(manifest.read_bytes())["local_only"] is True
    pq.write_table(table, path)
    monkeypatch.setattr(sys, "argv", [*args, str(shared)])
    main()
    assert next(shared.glob("features-*/2024-05/manifest.json")).is_file()


def test_custom_columns_partial_files_and_private(tmp_path):
    from ai_backend.features.custom_features import (
        CustomFeature,
        register_custom_feature,
    )
    from ai_backend.features.unified import digest, schema_for

    drive = tmp_path / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-06")
    files = ("raw/visitors/may.csv", "raw/visitors/june.csv")
    (drive / files[0]).parent.mkdir(parents=True)
    for index, path in enumerate(files, 5):
        (drive / path).write_text(
            f"id,at,x,y\n1,2024-{index:02d}-06 07:00,0,\n", encoding="utf8"
        )
    recipe = CustomFeature("방문자", files, "station", ("id",), "at", ("x", "y"), 10)
    key = register_custom_feature(drive, recipe)

    def schema(r):
        return schema_for("seoul", {r.key: r}, False, "A", False, 60)

    assert digest(schema(recipe)) != digest(schema(replace(recipe, max_age_minutes=30)))
    (drive / files[1]).unlink()
    plan = MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)
    for month in ("2024-05", "2024-06"):
        plan.generate(month)
    report = period_report(plan.output / plan.profile, ("2024-05",), ("2024-06",))
    group = report.groups[key]
    assert group.status == "검증 자료 없음"
    x, y = recipe.output_columns
    assert group.columns[x][0].valid == 2 and group.columns[y][0].valid == 0
    assert pq.read_schema(plan.folder("2024-06") / "features.parquet").names[-2:] == [
        x,
        y,
    ]
    file = plan.folder("2024-05") / "manifest.json"
    info = json.loads(file.read_bytes())
    info["custom_features"][key]["max_age_minutes"] = 11
    file.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="사용자 피처"):
        period_report(plan.output / plan.profile, ("2024-05",), ("2024-06",))
    info["custom_features"][key]["max_age_minutes"] = 10
    info["local_only"] = True
    file.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        plan.publish("2024-05", plan.verify("2024-05"))
    (drive / files[0]).write_text(
        "id,at,x,y\n1,2024-05-06 07:00,0,\n1,2024-05-06 07:00,0,\n"
    )
    with pytest.raises(ValueError, match="중복"):
        replace(plan, unified_revision=2).generate("2024-05")
    recipe.definition(drive).write_text("{", encoding="utf8")
    with pytest.raises(ValueError, match="정의 파일"):
        replace(plan, unified_revision=2)


def test_target_precheck_and_base_only(monthly):
    from ai_backend.training.model_c_preparation import prepare_model_c_data

    plan = with_weather(monthly)
    months = ("2025-06", "2025-07")
    # 유효값이 6월 2일에만 있으면 품질표에는 값이 있지만 학습 정답과 연결되지 않는다.
    path = source_path(monthly.drive, "weather_filled", "2025-06").with_name(
        "2025.parquet"
    )
    df = pd.read_parquet(path)
    df.loc[0, "observed_at_kst"] = pd.Timestamp("2025-06-02 00:00")
    annual(monthly.drive, "weather_filled", df)
    for m in months:
        plan.generate(m)
    sources = output_profiles(plan.output, region="daejeon")[plan.profile]

    def prepare(groups):
        return prepare_model_c_data(
            plan.output,
            plan.profile,
            sources,
            months[:1],
            months[1:],
            threads=1,
            region=plan.region,
            training_features=groups,
        )

    with (
        pytest.raises(ValueError, match="target_rental_0_30 · weather"),
        prepare(("weather",)),
    ):
        pass
    with prepare(None) as full:
        assert "temperature_c" in full.columns
        assert full.training_rows["rental_0_30"] == 290
    with prepare(()) as base:
        assert "temperature_c" not in base.columns
        assert base.training_rows["rental_0_30"] == 290


def identity_inputs(monthly):
    from ai_backend.preprocessing.tashu_10min import INTERNAL

    drive = monthly.drive
    month = "2025-06"
    trips = source_path(drive, "rentals", month).parent
    trips.mkdir(parents=True)
    outputs = {}
    for m in ("2025-05", month, "2025-07"):
        p = trips / f"{m}.parquet"
        pd.DataFrame(
            {
                "station_no": "ST0003",
                "bucket_start_kst": pd.date_range(f"{m}-01", periods=12, freq="10min"),
                "rental_count": 1,
                "return_count": 1,
            }
        ).to_parquet(p, index=False)
        outputs[m] = {"sha256": checksum(p), "rows": 12}
    metadata(
        trips / "manifest.json",
        range=["2025-05", "2025-07"],
        excluded_if_either_station=sorted(INTERNAL),
        citywide_no_rentals_12h_kst_half_open=[],
        outputs=outputs,
    )
    stations = source_path(drive, "monthly_stations", month)
    hashes = {k: v["sha256"] for k, v in outputs.items()}
    report = stations.parent.parent / "manifest.json"
    metadata(
        report,
        trip_checksums=hashes,
        outputs={"monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 6}},
    )
    identity = source_path(drive, "station_identity", month)
    identity.parent.mkdir()
    table = pd.read_parquet(stations)
    table = table.copy()
    table.loc[table.snapshot_month == "2025-12", "snapshot_month"] = "2025-07"
    table.loc[table.snapshot_month == "2025-07", "month_end_exclusive_kst"] = (
        pd.Timestamp("2025-08-01")
    )
    table.to_parquet(stations, index=False)
    metadata(
        report,
        trip_checksums=hashes,
        outputs={"monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 6}},
    )
    table["model_station_id"] = table.station_no
    table["available_from_kst"] = table.month_end_exclusive_kst
    table.to_parquet(identity, index=False)
    metadata(
        identity.with_name("manifest.json"),
        source_manifest_sha256=checksum(report),
        source_sha256=checksum(stations),
        outputs={identity.name: {"sha256": checksum(identity)}},
    )
    release = identity.parent.parent / "station_rekey_v1"
    release.mkdir()
    metadata(
        release / "manifest.json",
        version=release.name,
        identity_sha256=checksum(identity),
        trip_checksums=hashes,
        outputs={},
    )
    for m in (month, "2025-07"):
        meta = source_path(drive, "targets", m).with_name("manifest.json")
        info = json.loads(meta.read_bytes())
        info["sources"] = {f"{m}.parquet": sha for m, sha in hashes.items()}
        meta.write_text(json.dumps(info))
    return trips


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_daejeon_identity_policy(monthly, policy):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    month = "2025-06"
    identity_inputs(monthly)
    plan = replace(
        monthly,
        station_identity=True,
        target_policy=policy,
        horizon=PredictionHorizon(120),
        unified_revision=1,
    )
    plan.generate(month)
    assert plan.verify(month)
    folder = plan.folder(month)
    saved = json.loads((folder / "manifest.json").read_bytes())
    assert (
        saved["target_policy"] == "A"
        and policy in saved["available_policies"]
        and saved["unified_schema"]["identity"]
    )
    assert "model_station_id" in pq.read_schema(folder / "features.parquet").names
    assert (
        "target_rental_60_120"
        in pq.read_schema(folder / "targets_recorded.parquet").names
    )
    assert len({replace(plan, target_policy=p).profile for p in ("A", "B", "C")}) == 1
    shared = plan.publish(month, plan.verify(month))
    for root in (folder, shared):
        assert sorted(p.name for p in root.glob("*.parquet")) == [
            "features.parquet",
            "targets_estimated.parquet",
            "targets_recorded.parquet",
        ]
        columns = pq.read_schema(root / "targets_estimated.parquet").names
        assert "estimated_slots_60_120" in columns
        assert not any(k.startswith("weight_") for k in columns)


def test_duplicate_transit_and_incomplete_evidence(tmp_path):
    from ai_backend.features.registry import NEARBY_TRANSIT, TARGET_EVIDENCE_FILES

    drive = tmp_path / "drive"
    write_fixture(drive)
    plan = MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)
    path = drive / NEARBY_TRANSIT / "2024.parquet"
    rows = pd.read_parquet(path)
    pd.concat([rows, rows], ignore_index=True).to_parquet(path)
    with pytest.raises(ValueError, match="승하차.*중복"):
        plan.generate("2024-05")
    rows.to_parquet(path)
    (drive / TARGET_EVIDENCE_FILES[0]).touch()
    with pytest.raises(ValueError, match="운영·수집 근거"):
        plan.generate("2024-05")
    assert not plan.folder("2024-05").exists()


def test_seoul_selected_columns_preserve_flow_samples(tmp_path, monkeypatch):
    """검증 월에 날씨가 없더라도 같은 정답으로 대여·반납을 평가한다."""
    from ai_backend.features.registry import RENTAL_COUNTS

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_fixture(drive)
    train, valid = "2024-05", "2024-06"
    legacy = MonthlyPipeline(drive, tmp_path / "sets", ("month",), "seoul")
    common = replace(legacy, features=(), unified_revision=1)
    for month in (train, valid):
        pd.DataFrame(
            {
                "station_no": "1",
                "bucket_start_kst": pd.date_range(
                    f"{month}-06 07:00", periods=24, freq="10min"
                ),
                "rental_count": [0, 1, 2, 3] * 6,
                "return_count": [1, 0, 2, 1] * 6,
            }
        ).to_parquet(drive / RENTAL_COUNTS / f"{month}.parquet", index=False)
        for plan in (legacy, common):
            plan.generate(month)
        pd.testing.assert_frame_equal(
            pd.read_parquet(legacy.folder(month) / "targets.parquet"),
            pd.read_parquet(common.folder(month) / "targets_recorded.parquet"),
        )
    coverage = period_report(common.output / common.profile, (train,), (valid,))
    assert coverage.groups["weather"].status == "검증 자료 없음"
    results = []
    # 파일 형식별 차이를 비교할 때 두 모델의 학습 피처를 같게 맞춘다.
    for plan in (legacy, common):
        model = read_model_run(
            train_model_c(
                plan.datasets,
                tmp_path / "models",
                Selection(plan.profile, (train,), valid, valid),
                settings={"rounds": 2, "num_threads": 1},
                training_features=("month",),
            ),
            "로컬",
        )
        report = saved_report(model)
        assert report["selection_score"] is not None
        assert {"temperature_c", "nx", "ny"}.isdisjoint(model.columns)
        assert report["overall"]["rental_0_30"]["samples"] > 0
        results.append((model.columns, report["pooled_flows"]))
    assert results[0][0] == results[1][0]
    assert results[0][1] == pytest.approx(results[1][1])
    # 점수 파일이 다른 입력 순서를 가리키면 카탈로그에서 비교할 수 없다.
    metrics = model.artifact_dir / "metrics.json"
    payload = json.loads(metrics.read_bytes())
    payload["feature_columns"].reverse()
    metrics.write_text(json.dumps(payload), encoding="utf-8")
    assert saved_report(model) is None


def test_schema_contract():
    from ai_backend.features.unified import schema_for

    schema = schema_for("daejeon", {}, True, "A", False, 120)
    assert len(schema["groups"]) == 17
    assert dict(schema["fields"])["model_station_id"] == "VARCHAR"
    assert not any(k.startswith("target_") for k, _ in schema["fields"])


def test_required_inputs(tmp_path):
    from ai_backend.features.monthly_inputs import find_month_inputs

    inputs = find_month_inputs(tmp_path, "2024-05", strict=True)
    with pytest.raises(ValueError, match="필수 입력"):
        inputs.select_features(("weather",), unified=True)


def test_shared_quality_guard(monthly):
    plan = replace(monthly, unified_revision=1)
    month = "2025-06"
    plan.generate(month)
    dataset = plan.verify(month)
    (plan.folder(month) / "quality.json").write_text("{}")
    with pytest.raises(ValueError, match="품질표"):
        plan.publish(month, dataset)


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "{}",
        '{"files": 1}',
        json.dumps(
            {
                "label": "잘못된 정의",
                "files": ["raw/data.csv"],
                "scope": "unknown",
                "keys": [],
                "available_column": "time",
                "values": ["value"],
                "max_age_minutes": 10,
            }
        ),
    ],
)
def test_invalid_custom_definition_blocks_unified_only(tmp_path, payload):
    from ai_backend.features.custom_features import load_custom_features
    from ai_backend.features.regions import region_root

    drive = tmp_path / "drive"
    folder = region_root(drive, "seoul") / "config/custom_features"
    folder.mkdir(parents=True)
    path = folder / "custom_1234567890abcdef.json"
    path.write_text(payload, encoding="utf8")
    assert load_custom_features(drive) == {}
    with pytest.raises(ValueError, match=path.name):
        MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)


@pytest.mark.parametrize("marker", ["estimated_slots", "last_estimate"])
def test_estimated_windows_skip_unmatched_station_batch(tmp_path, monkeypatch, marker):
    from datetime import date

    from ai_backend.features import monthly_quality
    from ai_backend.training.prediction_horizons import DEFAULT_HORIZON

    monkeypatch.setattr(monthly_quality, "station_batch_size", lambda: 1)
    features, targets = tmp_path / "features.parquet", tmp_path / "targets.parquet"
    frame = pd.DataFrame(
        {"station_no": ["a", "b"], "prediction_at_kst": pd.Timestamp("2025-06-01")}
    )
    frame.to_parquet(features, index=False)
    matched = frame.iloc[1:].copy()
    for key in DEFAULT_HORIZON.target_columns:
        matched[key] = 1
    matched[f"{marker}_0_30"] = (
        1 if marker == "estimated_slots" else pd.Timestamp("2025-06-01")
    )
    matched[f"{marker}_30_60"] = 0 if marker == "estimated_slots" else pd.NaT
    matched.to_parquet(targets, index=False)
    with duckdb.connect() as db:
        stats = monthly_quality.target_quality(
            db,
            features,
            targets,
            date(2025, 6, 1),
            date(2025, 7, 1),
            DEFAULT_HORIZON,
            2,
            estimate_marker=marker,
        )
    assert stats["matched_target_rows"] == 1
    assert stats["estimated_target_windows"] == {"0_30": 1, "30_60": 0}
