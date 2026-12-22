import json
from dataclasses import replace
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_daejeon_context import annual
from test_daejeon_training import metadata
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_monthly_feature_selection import write_fixture, write_rentals
from ai_backend.features.daejeon_monthly import source_path
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles, profile_groups
from ai_backend.features.registry import HOLIDAY_FILES, WEATHER_FILES
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.training.feature_coverage import period_report


def hours(year):
    return pd.DatetimeIndex(
        [
            f"{year}-06-01 00:00",
            *pd.date_range(f"{year}-06-30 23:00", f"{year}-07-31 22:00", freq="h"),
        ]
    )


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
    target = pd.read_parquet(common.folder("2024-05") / "targets.parquet")
    pd.testing.assert_frame_equal(
        target, pd.read_parquet(plan.folder("2024-05") / "targets.parquet")
    )
    assert target.target_return_0_30.min() == 0
    with pytest.raises(ValueError, match="판정표"):
        replace(common, include_estimated_zeros=True).generate("2024-05")
    with pytest.raises(ValueError, match="필수 입력"):
        common.generate("2024-06")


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
    with prepare(()) as base:
        assert "temperature_c" not in base.columns
        assert base.training_rows["rental_0_30"] == 290


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_daejeon_identity_policy(monthly, policy):
    from ai_backend.preprocessing.tashu_10min import INTERNAL
    from ai_backend.training.prediction_horizons import PredictionHorizon

    drive = monthly.drive
    month = "2025-06"
    trips = source_path(drive, "rentals", month).parent
    trips.mkdir(parents=True)
    outputs = {}
    for m in ("2025-05", month):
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
        range=["2025-05", month],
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
    table = table[table.snapshot_month.isin(hashes)].copy()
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
    meta = source_path(drive, "targets", month).with_name("manifest.json")
    info = json.loads(meta.read_bytes())
    info["sources"] = {f"{m}.parquet": sha for m, sha in hashes.items()}
    meta.write_text(json.dumps(info))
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
    assert saved["target_policy"] == policy and saved["unified_schema"]["identity"]
    assert "model_station_id" in pq.read_schema(folder / "features.parquet").names
    assert "target_rental_60_120" in pq.read_schema(folder / "targets.parquet").names
    assert len({replace(plan, target_policy=p).profile for p in ("A", "B", "C")}) == 3
    assert plan.publish(month, plan.verify(month)).is_dir()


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
