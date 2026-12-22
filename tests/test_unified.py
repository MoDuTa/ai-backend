from dataclasses import replace
import pandas as pd
import pytest
from test_monthly_feature_selection import write_fixture, write_rentals
from ai_backend.flows.monthly_pipeline import MonthlyPipeline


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
