import pytest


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
