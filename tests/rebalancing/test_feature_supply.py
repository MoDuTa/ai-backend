"""학습 카탈로그와 실행기가 같은 지역별 피처 계약을 지킨다."""

import pytest

from ai_backend.features.registry import (
    DAEJEON_LABELS,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
    RL_SUPPLY,
)
from ai_backend.rebalancing.evaluation.dynamic_features import dynamic_columns
from ai_backend.rebalancing.evaluation.feature_supply import (
    column_sources,
    unsupported_columns,
)


@pytest.mark.parametrize(
    "region, labels", [("seoul", FEATURE_LABELS), ("daejeon", DAEJEON_LABELS)]
)
def test_catalog_matches_generator(region, labels):
    sources = column_sources(region)
    assert set(RL_SUPPLY[region]) == set(labels)
    for key in labels:
        for col in GROUP_OUTPUT_COLUMNS[key]:
            assert sources[col] == RL_SUPPLY[region][key]
    assert {k for k, v in sources.items() if v == "dynamic"} == dynamic_columns(region)
    forbidden = {"target_rental_0_30", "prediction_at_kst", "snapshot_month", "unknown"}
    assert unsupported_columns(region, [*sources, *forbidden]) == forbidden
    assert ("bus_avg_boardings" in sources) == (region == "seoul")
    assert ("model_station_id" in sources) == (region == "daejeon")


def test_custom_definition_roundtrip_and_cutoff(tmp_path):
    import json
    from dataclasses import replace
    from datetime import date

    import duckdb

    from ai_backend.features.custom_features import CustomFeature, stage_custom_feature
    from ai_backend.rebalancing.evaluation.feature_supply import validate_supply
    from ai_backend.rebalancing.evaluation.periods import InsufficientInput

    file = tmp_path / "sample.csv"
    file.write_text("available,x\n2025-01-01 08:28,4\n2025-01-01 08:29,9\n")
    old = CustomFeature(
        "value", ("raw/sample.csv",), "common", (), "available", ("x",), 10
    )
    assert "rl_external" not in json.loads(old.content)
    new = replace(old, rl_external=True)
    assert new.key != old.key

    def manifest(recipe):
        return {
            "custom_features": {
                recipe.key: {
                    **json.loads(recipe.content),
                    "output_columns": list(recipe.output_columns),
                }
            }
        }

    assert not unsupported_columns("seoul", new.output_columns)
    validate_supply(manifest(new), "seoul", new.output_columns)
    validate_supply(manifest(old), "seoul", ["station_no"])
    with pytest.raises(InsufficientInput, match="외부 자료"):
        validate_supply(manifest(old), "seoul", old.output_columns)
    with pytest.raises(ValueError, match="불일치"):
        validate_supply(manifest(new), "daejeon", new.output_columns)
    with pytest.raises(ValueError, match="불일치"):
        validate_supply(manifest(new), "seoul", [new.key + "_1_other"])
    with duckdb.connect() as db:
        for recipe, expected in [(new, 4), (old, 9)]:
            join, fields = stage_custom_feature(
                db, recipe, (file,), date(2025, 1, 1), date(2025, 1, 2)
            )
            assert db.sql(
                f"SELECT {fields[0]} FROM (SELECT timestamp '2025-01-01 08:30' prediction_at_kst) t {join}"
            ).fetchall() == [(expected,)]


@pytest.mark.parametrize(
    ("column", "source"),
    [
        ("bus_avg_boardings", "bus"),
        ("subway_avg_alightings", "subway"),
        ("sdot_avg_visitors", "population_sdot"),
        ("nearby_scheduled_event_count", "events"),
    ],
)
def test_external_cutoff_and_unused_columns(column, source):
    from datetime import date

    from ai_backend.rebalancing.evaluation.periods import PeriodConflict, feature_period

    day = date(2025, 7, 2)
    row = {
        "source": source,
        "event_time": "2025-06-30T12:00:00+09:00",
        "available_at": "2025-07-01T23:58:00+09:00",
    }
    manifest = {"period_evidence": {str(day): [row]}}
    assert not feature_period(manifest, day, [column], lead_minutes=2)["missing"]
    row["available_at"] = "2025-07-01T23:58:01+09:00"
    assert not feature_period(manifest, day, ["weekday"], lead_minutes=2)["missing"]
    with pytest.raises(PeriodConflict):
        feature_period(manifest, day, [column], lead_minutes=2)


def test_month_boundary_and_absent_inputs():
    from datetime import date

    from ai_backend.rebalancing.evaluation.feature_supply import validate_supply
    from ai_backend.rebalancing.evaluation.periods import (
        InsufficientInput,
        PeriodConflict,
        feature_period,
    )

    day = date(2025, 7, 1)
    data = {
        "month": "2025-07",
        "transit_history_days": 56,
        "missing_optional_groups": ["bus", "rental10"],
    }
    validate_supply(data, "seoul", ["rental_last_10m"])
    with pytest.raises(InsufficientInput, match="bus"):
        validate_supply(data, "seoul", ["bus_avg_boardings"])
    with pytest.raises(PeriodConflict, match="교통"):
        feature_period(data, day, ["subway_avg_boardings"], lead_minutes=2)
    data["sdot_history_end_exclusive"] = "2025-07-02"
    with pytest.raises(PeriodConflict, match="유동인구"):
        feature_period(data, day, ["sdot_avg_visitors"])


def test_retrospective_event_is_only_a_development_candidate(tmp_path):
    import json
    from datetime import date
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation.input_versions import check_feature_periods
    from ai_backend.rebalancing.evaluation.periods import InsufficientInput
    from ai_backend.rebalancing.regions import get_region

    month = tmp_path / "2025-07"
    month.mkdir()
    (month / "manifest.json").write_text(
        json.dumps(
            {
                "month": month.name,
                "max_minutes": 120,
                "events_retrospective": True,
            }
        ),
        encoding="utf8",
    )
    source = SimpleNamespace(
        region=get_region("seoul"),
        source=tmp_path,
        dynamic=True,
        columns=("nearby_scheduled_event_count",),
        frozen_manifests=None,
    )
    days = (date(2025, 7, 3),)
    warnings = check_feature_periods(source, days, "development", label="학습일")
    assert "회고 자료" in warnings[0]
    with pytest.raises(InsufficientInput, match="회고 자료"):
        check_feature_periods(source, days, "main", label="학습일")
    source.columns = ("weekday",)
    assert check_feature_periods(source, days, "main", label="학습일") == []
