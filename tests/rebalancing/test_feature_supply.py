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
