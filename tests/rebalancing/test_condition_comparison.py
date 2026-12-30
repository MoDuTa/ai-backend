import json
from datetime import date

import pandas as pd
import pytest

from ai_backend.features.registry import CATALOG_SOURCES, HOLIDAY_FILES
from ai_backend.rebalancing.evaluation import condition_comparison
from ai_backend.rebalancing.evaluation.day_conditions import day_conditions


@pytest.fixture
def replay_pairs(tmp_path, monkeypatch):
    """두 날짜의 쌍을 준비하고 실제 비교 조건 판정과 집계를 실행한다."""
    signature = dict.fromkeys(
        [
            "trips_sha256",
            "carry_in_sha256",
            "external_sha256",
            "returns_sha256",
            "offers_sha256",
            "center_mapping_sha256",
            "inventory",
            "limits",
            "ledger_sha256",
            "network_sha256",
            "routes",
        ],
        "same",
    )
    counts = {"attempts": 1, "failures": 0}
    report = {
        "steps": 144,
        "balance_error": 0,
        "first_rental": counts,
        "first_return": counts,
        "mileage": {"approved_points": 0},
        "reward": {"seoul": {"distance_km": 0}},
    }
    records = {}
    for day in ("2025-03-01", "2025-04-14"):
        for preset, kind in (("D", "rule"), ("F", "F")):
            key = day + preset
            (tmp_path / key).mkdir()
            records[key] = {
                "schema": 2,
                "purpose": "development",
                "day": day,
                "seed": 42,
                "minutes": 10,
                "budget": 100,
                "intercept": -1.5,
                "experiment": {},
                "signature": signature,
                "code_sha256": "code",
                "ortools": "v1",
                "forecast": {"version": "average"},
                "scenario": preset,
                "preset": preset,
                "policy": {
                    "kind": kind,
                    "run_id": "run",
                    "steps": 144,
                    "sha256": "model",
                },
            }
    monkeypatch.setattr(condition_comparison, "root", lambda region: tmp_path)
    monkeypatch.setattr(condition_comparison, "read_manifest", lambda k, r: records[k])
    monkeypatch.setattr(
        condition_comparison, "read_report", lambda k, r: (records[k], report)
    )
    return records


@pytest.mark.parametrize("field", ["code_sha256", "ortools"])
def test_replay_rejects_different_versions_between_matched_days(replay_pairs, field):
    cases, skipped = condition_comparison.replay_cases(replay_pairs, "seoul")
    assert len(cases) == 2 and not skipped
    for preset in ("D", "F"):
        replay_pairs["2025-04-14" + preset][field] = "changed"
    with pytest.raises(ValueError, match="계산 코드·OR-Tools"):
        condition_comparison.replay_cases(replay_pairs, "seoul")


def test_replay_only_records_do_not_block_current_pairs(replay_pairs):
    for preset in ("D", "F"):
        old = replay_pairs["2025-03-01" + preset]
        old["schema"] = 1
        del old["purpose"], old["experiment"]
    assert set(condition_comparison.replay_options("seoul")) == {
        "2025-04-14D",
        "2025-04-14F",
    }
    cases, skipped = condition_comparison.replay_cases(replay_pairs, "seoul")
    assert [case["date"] for case in cases] == ["2025-04-14"]
    assert len(skipped) == 2 and all("재생 전용" in why for why in skipped)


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
                        "totalCount": 1,
                        "pageNo": 1,
                        "numOfRows": 100,
                        "items": {
                            "item": [
                                {"locdate": 20250104, "isHoliday": "Y"},
                            ]
                        },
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


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize(
    "meta",
    [
        {},
        {"totalCount": 2, "pageNo": 1, "numOfRows": 1},
        {"totalCount": 1, "pageNo": 2, "numOfRows": 1},
    ],
)
def test_partial_holiday_response_preserves_only_confirmed_days(tmp_path, region, meta):
    path = tmp_path / HOLIDAY_FILES.format(year=2025)
    path.parent.mkdir(parents=True)
    item = {"locdate": 20250101, "isHoliday": "Y"}
    body = {**meta, "items": {"item": item}}
    path.write_text(json.dumps({"response": {"body": body}}), encoding="utf8")
    known, weekend, weekday = date(2025, 1, 1), date(2025, 1, 4), date(2025, 5, 5)
    result = day_conditions(tmp_path, region, {known, weekend, weekday})
    assert result[known][0] == "holiday"
    assert result[weekend][0] == result[weekday][0] == "calendar_unknown"


@pytest.mark.parametrize(
    "source,column,wet",
    [
        ("precipitation", "precipitation_type", 3),
        ("weather", "precipitation_1h_mm", 0.5),
    ],
)
def test_seoul_single_source_confirms_wet_but_never_dry(tmp_path, source, column, wet):
    pattern = CATALOG_SOURCES["seoul"][source].pattern
    path = tmp_path / pattern.format(year=2025)
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "observed_at_kst": pd.date_range("2025-01-01", periods=48, freq="h"),
            "nx": 60,
            "ny": 127,
            column: [wet] + [0] * 47,
        }
    ).to_csv(path, index=False)
    first, second = date(2025, 1, 1), date(2025, 1, 2)
    result = day_conditions(tmp_path, "seoul", {first, second})
    assert result[first][1] == "wet"
    assert result[second][1] == "weather_unknown"
