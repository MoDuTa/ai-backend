import json
from datetime import date

import pandas as pd
import pytest

from ai_backend.features.registry import CATALOG_SOURCES, HOLIDAY_FILES
from ai_backend.rebalancing.evaluation import condition_comparison
from ai_backend.rebalancing.evaluation.day_conditions import day_conditions


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_observed_conditions_and_weighted_denominators(tmp_path, region):
    saturday, sunday, monday = (date(2025, 1, d) for d in (4, 5, 6))
    holiday = tmp_path / HOLIDAY_FILES.format(year=2025)
    holiday.parent.mkdir(parents=True)
    holiday.write_text(
        json.dumps(
            {
                "response": {
                    "body": {
                        "items": {
                            "item": [
                                {"locdate": 20250104, "isHoliday": "Y"},
                            ]
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    frame = pd.DataFrame(
        {
            "observed_at_kst": pd.date_range("2025-01-04", periods=49, freq="h"),
            "nx": 60,
            "ny": 127,
            "precipitation_1h_mm": 0.0,
            "precipitation_type": [3] + [0] * 48,
        }
    )
    sources = CATALOG_SOURCES[region]
    weather = tmp_path / sources["weather"].pattern.replace("20??", "2025").format(
        year=2025
    )
    weather.parent.mkdir(parents=True)
    if region == "seoul":
        frame["observed_at_kst"] = frame.observed_at_kst.dt.tz_localize("Asia/Seoul")
        frame.drop(columns="precipitation_type").to_csv(weather, index=False)
        precipitation = tmp_path / sources["precipitation"].pattern.format(year=2025)
        precipitation.parent.mkdir(parents=True)
        frame.drop(columns="precipitation_1h_mm").to_csv(precipitation, index=False)
    else:
        frame.to_parquet(weather, index=False)

    assert day_conditions(tmp_path, region, {saturday, sunday, monday}) == {
        saturday: ("holiday", "wet"),
        sunday: ("weekend", "dry"),
        monday: ("weekday", "weather_unknown"),
    }
    assert day_conditions(None, region, {saturday}) == {
        saturday: ("calendar_unknown", "weather_unknown"),
    }
    cases = [
        {
            "date": str(saturday),
            "baseline": {"rental": n, "rental_failed": 1},
            "candidate": {"rental": n - 1, "rental_failed": 1},
        }
        for n in (1, 99)
    ]
    rows = {
        r["condition"]: r
        for r in condition_comparison.condition_rows(tmp_path, region, cases)
    }
    holiday_results = rows["holiday"]
    assert (holiday_results["days"], holiday_results["pairs"]) == (1, 2)
    assert holiday_results["baseline"]["rental_rate"] == 0.02
    assert holiday_results["candidate"]["rental_rate"] == 2 / 98
    assert holiday_results["baseline"]["return_rate"] is None
    assert rows["wet"]["baseline"]["rental"] == 100
    assert rows["weekend"]["pairs"] == 0


def test_batch_case_uses_common_request_denominator():
    case = condition_comparison.batch_case(
        "2025-03-01",
        {"rental": 10, "rental_baseline": 2, "rental_candidate": 1},
        {
            "D": {"approved_points": 100, "distance_m": 1_000},
            "F": {"approved_points": 200, "distance_m": 700},
        },
    )
    assert case["baseline"]["rental"] == case["candidate"]["rental"] == 10
    assert case["baseline"]["rental_failed"] == 2
    assert case["candidate"]["rental_failed"] == 1
