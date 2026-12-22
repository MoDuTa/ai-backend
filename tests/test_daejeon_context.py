import json
from datetime import date

import pandas as pd
import pytest
from test_daejeon_monthly_dc import MONTH, meta
from test_daejeon_monthly_dc import drive as drive  # noqa: PLC0414 - pytest fixture

from ai_backend.features.daejeon_context import PROFILE, annual_inputs
from ai_backend.features.daejeon_monthly import source_path
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import (
    feature_profile,
    profile_keys,
    profile_label,
)
from ai_backend.features.monthly_inputs import find_month_inputs
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    DAEJEON_PROFILE_BASIS,
    GROUP_OUTPUT_COLUMNS,
    HOLIDAY_FILES,
)
from ai_backend.flows.monthly_pipeline import MonthlyPipeline


def test_regional_profiles_keep_their_own_weather_and_target_rules():
    groups = ("pressure", "weather")
    seoul = feature_profile(groups, region="seoul", include_estimated_zeros=True)
    daejeon = feature_profile(groups, region="daejeon", station_identity=True, target_policy="C")
    assert seoul.endswith("-wx2-pa1-estimated_zero_v2")
    assert daejeon.endswith("-id_v1-daejeon_c_v1")
    assert "-wx2" not in daejeon and "-pa1" not in daejeon
    assert set(profile_keys(seoul)) == set(profile_keys(daejeon)) == set(groups)
    assert feature_profile(groups, station_identity=True, target_policy="C") == daejeon


def test_full_profile_round_trip():
    groups = tuple(DAEJEON_LABELS)

    def name(keys):
        return feature_profile(
            keys, region="daejeon", station_identity=True, target_policy="C"
        )

    profile = name(groups)
    assert len(profile) < 80 and profile == name(groups[::-1])
    assert set(profile_keys(profile)) == set(groups)
    label = profile_label(profile, region="daejeon")
    assert all(value in label for value in DAEJEON_LABELS.values())
    assert label.endswith("정답 C")
    assert "평소 이용량 B" in label
    assert "평소 이용량 A" in profile_label(
        "features-profile_avg-id_v1", region="daejeon"
    )
    assert name(("profile_avg",)).startswith("features-dj3-")
    assert "평소 이용량 B v2" in label
    old = profile.replace("features-dj3-", "features-dj2-")
    assert profile_keys(old) == profile_keys(profile)
    assert "평소 이용량 B v1" in profile_label(old, region="daejeon")
    assert "60~120분" not in profile_label(old, region="daejeon")
    assert name(("dc",)) == "features-dc-id_v1-daejeon_c_v1"
    assert len({name(tuple(k for k in groups if k != omit)) for omit in groups}) == len(
        groups
    )


def annual(root, key, df, year="2025"):
    path = source_path(root, key, MONTH).with_name(year + ".parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    meta(
        path.with_name("manifest.json"),
        station_id=133,
        outputs={
            p.name: {"sha256": checksum(p)} for p in path.parent.glob("*.parquet")
        },
    )
    return path


def test_annual_boundary_and_bad_pressure(drive):
    key = "asos_pressure_hourly"
    df = pd.DataFrame({"station_id": [133], "observed_at_kst": [pd.Timestamp("2025-01-01")],
                           "pressure_status": ["normal"], "sea_level_pressure_hpa": [1000]})
    prev = annual(drive, key, df.assign(observed_at_kst=pd.Timestamp("2024-12-31 23:00")), "2024")
    now = annual(drive, key, df)
    assert annual_inputs(drive, date(2025, 1, 1), key)[:2] == (prev, now)
    receipt = now.with_name("manifest.json")
    info = json.loads(receipt.read_bytes())
    info["station_id"] = 108
    receipt.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="관측 지점"):
        annual_inputs(drive, date(2025, 1, 1), key)
    inputs = find_month_inputs(drive, MONTH, region="daejeon")
    assert "pressure" not in inputs.files
    assert "recent_usage" in inputs.files


def test_month_context(drive, tmp_path):
    stations = source_path(drive, "monthly_stations", MONTH)
    receipt = stations.parent.parent / "manifest.json"
    versions = json.loads(receipt.read_bytes())
    versions["trip_checksums"][MONTH] = "current"
    meta(receipt, **versions)
    identity = source_path(drive, "station_identity", MONTH)
    identity.parent.mkdir()
    ids = pd.read_parquet(stations)
    ids["model_station_id"] = "DJ_" + ids.station_no
    ids["available_from_kst"] = ids.month_end_exclusive_kst
    ids.to_parquet(identity, index=False)
    meta(
        identity.with_name("manifest.json"),
        source_manifest_sha256=checksum(receipt),
        source_sha256=checksum(stations),
        outputs={identity.name: {"sha256": checksum(identity)}},
    )
    version = identity.parent.parent / "station_rekey_v1"
    version.mkdir()
    meta(
        version / "manifest.json",
        version="station_rekey_v1",
        identity_sha256=checksum(identity),
        trip_checksums=versions["trip_checksums"],
        outputs={},
    )
    path = source_path(drive, "profile_b_v2", MONTH)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {
        c: 0.5 if "ratio" in c else 2 if "sample_count" in c else i + 1
        for key in PROFILE
        for i, c in enumerate(GROUP_OUTPUT_COLUMNS[key])
    }
    pd.DataFrame(
        [dict(station_no="ST0004", weekday=2, slot_10min=43, **values)]
    ).to_parquet(path, index=False)
    info = {
        "region": "daejeon",
        "start": "2025-03-01",
        "end_exclusive": "2025-04-01",
        "basis": DAEJEON_PROFILE_BASIS,
        "v4_sources": {"2025-03": "prev"},
        "sources": {"2025-03.parquet": "prev"},
        "sha256": checksum(path),
    }

    def save():
        meta(
            path.with_name("manifest.json"),
            history_days=56,
            complete_windows_minutes_half_open=[[0, 30], [30, 60], [60, 90], [60, 120]],
            basis=DAEJEON_PROFILE_BASIS,
            identity_sha256=checksum(identity),
            zero_rule="daejeon_v4_month_end_v1",
            ratio_basis="estimated_slots_over_valid_slots",
            gap_policy="known_at_month_start",
            outputs={MONTH: info},
        )

    save()
    at = pd.to_datetime(["2025-04-01 06:00", "2025-04-01 07:00", "2025-04-01 08:00"])
    annual(
        drive,
        "weather_filled",
        pd.DataFrame(
            {
                "nx": [66, 66, 67],
                "ny": 101,
                "weather_nx": 67,
                "observed_at_kst": at,
                "temperature_c": [9, 18, 30],
                "relative_humidity_pct": 37,
                "precipitation_type": [2, 0, 0],
                "precipitation_1h_mm": [1.5, 0, 0],
                "wind_speed_ms": 2,
            }
        ),
    )
    annual(
        drive,
        "asos_pressure_hourly",
        pd.DataFrame(
            {
                "station_id": [133, 133, 133, 108],
                "observed_at_kst": [*at, at[0]],
                "pressure_status": ["normal", "unflagged", "error", "normal"],
                "sea_level_pressure_hpa": [1001, 1002, 1003, 1009],
            }
        ),
    )
    holiday = drive / HOLIDAY_FILES.format(year=2025)
    holiday.parent.mkdir(parents=True, exist_ok=True)
    item = {"locdate": 20250401, "dateName": "대체공휴일(예시)", "isHoliday": "Y"}
    holiday.write_text(
        json.dumps({"response": {"body": {"items": {"item": item}}}}), encoding="utf8"
    )
    groups = (
        "month",
        "season",
        "weekend",
        "holidays",
        "weather",
        "precipitation",
        "pressure",
        *PROFILE,
        "recent_usage",
    )
    plan = MonthlyPipeline(drive, tmp_path / "out", groups, "daejeon")
    assert plan.prepare(MONTH) == []
    plan.generate(MONTH)
    plan.verify(MONTH)
    manifest = json.loads(
        (plan.folder(MONTH) / "manifest.json").read_text(encoding="utf8")
    )
    assert manifest["pressure_release"]["station_id"] == 133
    assert "fallback" not in manifest["pressure_release"]
    assert manifest["rental_profile"]["basis"] == DAEJEON_PROFILE_BASIS
    with pytest.raises(ValueError, match="평소 이용량 B"):
        plan.matching_sources(
            MONTH, {**manifest, "rental_profile": {"basis": "recorded"}}
        )
    assert manifest["weather_lag_minutes"] == 60
    with pytest.raises(ValueError, match="공개 시차"):
        plan.matching_sources(MONTH, {**manifest, "weather_lag_minutes": 0})
    df = pd.read_parquet(plan.folder(MONTH) / "features.parquet")
    assert len(df) == 3 * 30 * 144 and "dc_rental_sum_10m" not in df
    rows = df[df.station_no == "ST0004"].set_index("prediction_at_kst")
    row = rows.loc["2025-04-01 07:10"]
    assert (row.month_of_year, row.season, row.is_weekend) == (4, 1, False)
    assert (
        row.is_holiday
        and row.is_substitute_holiday
        and row.holiday_name == item["dateName"]
    )
    assert all(row[k] == v for k, v in values.items())
    assert row.avg_rental_60_120 == 10 and row.avg_net_inflow_60_120 == 12
    assert row.sample_count_60_120 == 2 and row.estimated_zero_ratio_60_120 == 0.5
    assert manifest["rental_profile"]["complete_windows_minutes_half_open"][-1] == [
        60,
        120,
    ]
    assert plan.generate(MONTH) is None
    assert row.rental_last_10m == 0 and pd.isna(row.rental_last_60m)
    assert (
        row.temperature_c == 9
        and row.precipitation_type == 2
        and row.sea_level_pressure_hpa == 1001
    )
    assert rows.loc["2025-04-01 07:50"].temperature_c == 9
    assert rows.loc["2025-04-01 08:00"].temperature_c == 18
    assert rows.loc["2025-04-01 08:00"].sea_level_pressure_hpa == 1002
    assert pd.isna(rows.loc["2025-04-01 09:00"].sea_level_pressure_hpa)
    assert pd.isna(rows.loc["2025-04-01 09:00"].temperature_c)
    assert pd.isna(rows.loc["2025-04-01 08:00"].avg_rental_10min)
    assert rows.loc["2025-04-01 08:00"].sample_count_0_30 == 0
    assert pd.isna(rows.loc["2025-04-01 08:00"].estimated_zero_ratio_0_30)
    assert rows.loc["2025-04-01 08:00"].sample_count_60_120 == 0
    assert pd.isna(rows.loc["2025-04-01 08:00"].estimated_zero_ratio_60_120)
    assert pd.isna(rows.loc["2025-04-01 08:00"].avg_rental_60_120)
    quality = MonthlyPipeline(drive, tmp_path / "out", ("profile_quality",), "daejeon")
    quality.generate(MONTH)
    quality.verify(MONTH)
    saved = pd.read_parquet(quality.folder(MONTH) / "features.parquet")
    assert set(GROUP_OUTPUT_COLUMNS["profile_quality"]) <= set(saved)
    assert "avg_rental_0_30" not in saved
    assert "avg_rental_60_120" not in saved
    assert len(GROUP_OUTPUT_COLUMNS["profile_quality"]) == 10
    assert len(GROUP_OUTPUT_COLUMNS["profile_windows"]) == 12
    # 해시가 맞아도 v1이 섞이거나 v2의 필수 열이 없으면 해당 묶음만 비활성화한다.
    info["basis"] = "daejeon_profile_b_v1"
    save()
    assert set(PROFILE).isdisjoint(
        find_month_inputs(drive, MONTH, region="daejeon").files
    )
    info["basis"] = DAEJEON_PROFILE_BASIS
    info["end_exclusive"] = "2025-04-02"
    save()
    assert set(PROFILE).isdisjoint(
        find_month_inputs(drive, MONTH, region="daejeon").files
    )
    info["end_exclusive"] = "2025-04-01"
    pd.read_parquet(path).drop(columns="avg_return_60_120").to_parquet(
        path, index=False
    )
    info["sha256"] = checksum(path)
    save()
    invalid = find_month_inputs(drive, MONTH, region="daejeon")
    assert "avg_return_60_120" in invalid.custom_errors["profile_windows"]
    assert "recent_usage" in invalid.files


@pytest.mark.parametrize("bad", [20250230, "2025041", "2025-04-01", "202504０１"])
def test_invalid_holiday_only_disables_holidays(drive, bad):
    holiday = drive / HOLIDAY_FILES.format(year=2025)
    holiday.parent.mkdir(parents=True, exist_ok=True)
    item = {"locdate": bad, "dateName": "example", "isHoliday": "Y"}
    holiday.write_text(json.dumps({"response": {"body": {"items": {"item": item}}}}))
    inputs = find_month_inputs(drive, MONTH, region="daejeon")
    assert "holidays" in inputs.custom_errors and "holidays" not in inputs.files
    assert "recent_usage" in inputs.files


def test_annual_data_without_monthly_observations(drive):
    df = pd.DataFrame({"station_id": [133], "observed_at_kst": [pd.Timestamp("2025-01-01")],
                           "pressure_status": ["normal"], "sea_level_pressure_hpa": [1000], "nx": [67], "ny": [100]})
    annual(drive, "weather_filled", df)
    annual(drive, "asos_pressure_hourly", df)
    inputs = find_month_inputs(drive, MONTH, region="daejeon")
    for key in ("pressure", "weather", "precipitation"):
        assert key not in inputs.files and "해당 월 자료" in inputs.custom_errors[key]
    with pytest.raises(ValueError, match="기상 필수 열 누락"):
        find_month_inputs(drive, MONTH, region="daejeon", strict=True)
    annual(drive, "weather_filled", df.assign(
        temperature_c=9, relative_humidity_pct=37, wind_speed_ms=2,
        precipitation_1h_mm=0, precipitation_type=0,
    ))
    checked = find_month_inputs(drive, MONTH, region="daejeon", strict=True)
    assert "weather" not in checked.files
    assert "해당 월 자료" in checked.custom_errors["weather"]


def test_common_holidays_survive_move_and_rollback(drive, tmp_path):
    old = drive / HOLIDAY_FILES.format(year=2025)
    old.parent.mkdir(parents=True, exist_ok=True)
    item = {"locdate": 20250401, "dateName": "공휴일 예시", "isHoliday": "Y"}
    old.write_text(json.dumps({"response": {"body": {"items": {"item": item}}}}), "utf8")
    plan = MonthlyPipeline(drive, tmp_path / "before", ("holidays",), "daejeon")
    plan.generate(MONTH)
    moved = drive / "common/calendar"
    moved.parent.mkdir(exist_ok=True)
    (drive / "raw/calendar").rename(moved)
    previous = json.loads((plan.folder(MONTH) / "manifest.json").read_bytes())
    plan.matching_sources(MONTH, previous)
    current = MonthlyPipeline(drive, tmp_path / "after", ("holidays",), "daejeon")
    current.generate(MONTH)
    frame = pd.read_parquet(current.folder(MONTH) / "features.parquet")
    assert frame.loc[frame.prediction_at_kst.dt.day == 1, "is_holiday"].all()
    moved.rename(drive / "raw/calendar")
    report = json.loads((current.folder(MONTH) / "manifest.json").read_bytes())
    current.matching_sources(MONTH, report)
    old.write_text(old.read_text("utf8") + " ", "utf8")
    with pytest.raises(ValueError, match="입력 버전"):
        current.matching_sources(MONTH, report)
