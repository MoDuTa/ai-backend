"""두 지역의 독립 정책 검증은 합성 운영일과 가상 원장만 사용한다."""

import csv
import json
from dataclasses import replace
from decimal import Decimal
from io import StringIO

import pytest

from ai_backend.rebalancing.evaluation.economics import (
    CostDay,
    compare_costs,
    costs_csv,
    costs_json,
)

FIRST = "2024-02-28"
SECOND = "2024-02-29"
EXPECTED = [(FIRST, 1, 0)]
RULE = CostDay(
    region="seoul",
    condition="fixed",
    policy_id="C",
    run_id="rule",
    day=FIRST,
    seed=1,
    input_hash="a" * 64,
    source_hash="b" * 64,
    distance_m=5_000_000,
    approved_points=200_000,
    work_seconds=100,
    settled=True,
)
LEARNED = replace(
    RULE,
    policy_id="E0-A",
    run_id="candidate",
    model_id="checkpoint-1",
    source_hash="c" * 64,
    distance_m=4_200_000,
    approved_points=300_000,
)


def compare(a=RULE, b=LEARNED, **options):
    return compare_costs([a], [b], expected=EXPECTED, **options)


def test_seoul_sensitivity_reprices_without_changing_service_verdict_or_inputs():
    rows = compare(service_result="미달")
    assert [r["rate_krw_per_km"] for r in rows] == [200, 300, 379, 450]
    assert [r["vehicle_saving_krw"] for r in rows] == [160000, 240000, 303200, 360000]
    assert [r["net_saving_krw"] for r in rows] == [60000, 140000, 203200, 260000]
    assert "결산" in rows[2]["rate_source"]
    for row in rows:
        assert row["threshold_kind"] == "최소"
        assert row["break_even_krw_per_km"] == 125
        assert row["extra_cost_krw"] == 100000
        assert row["km_saved"] == 800
        assert row["cost_result"] == "유리"
        assert row["service_result"] == "미달"
        assert row["candidate_model"] == "checkpoint-1"
        assert row["days"] == 1
        assert row["samples"] == 1
        assert row["sources"][0]["candidate_hash"] == LEARNED.source_hash
    tie, lower = compare(rates=[125, 124], rate_source="합성 시험")
    assert tie["comparison_id"] == lower["comparison_id"] == rows[0]["comparison_id"]
    assert tie["cost_result"] == "동률"
    assert lower["cost_result"] == "불리"
    assert (
        compare(b=replace(LEARNED, run_id="another"))[0]["comparison_id"]
        != tie["comparison_id"]
    )


def test_increased_distance_can_have_maximum_acceptable_cost():
    more = replace(LEARNED, distance_m=5_100_000, approved_points=170000)
    low, tie, high = compare(b=more, rates=[200, 300, 379], rate_source="합성 시험")
    assert high["threshold_kind"] == "최대"
    assert high["break_even_krw_per_km"] == 300
    assert high["net_saving_krw"] == -7900
    assert high["cost_result"] == "불리"
    assert low["net_saving_krw"] == 10000
    assert low["cost_result"] == "유리"
    assert tie["net_saving_krw"] == 0
    assert tie["cost_result"] == "동률"


@pytest.mark.parametrize(
    ("distance", "points", "kind", "verdict", "threshold"),
    [
        (0, 0, "전 구간", "동률", None),
        (0, 1, "해당 없음", "불리", None),
        (0, -1, "해당 없음", "유리", None),
        (-1, -1, "해당 없음", "유리", None),
        (1, 1, "해당 없음", "불리", None),
        (-1, 0, "최소", "유리", 0),
        (1, 0, "최대", "불리", 0),
    ],
)
def test_threshold_sign_and_zero_branches(distance, points, kind, verdict, threshold):
    candidate = replace(
        LEARNED,
        distance_m=RULE.distance_m + distance,
        approved_points=RULE.approved_points + points,
    )
    zero, paid = compare(b=candidate, rates=[0, 379], rate_source="합성 시험")
    assert paid["threshold_kind"] == kind
    assert paid["cost_result"] == verdict
    assert paid["break_even_krw_per_km"] == threshold
    if points == 0:
        assert zero["cost_result"] == "동률"


def test_millikm_redemption_exact_tie_and_no_early_rounding():
    candidate = replace(LEARNED, distance_m=RULE.distance_m - 3, approved_points=200001)
    tie, gain = compare(
        b=candidate,
        redemption_ratio=0.3,
        rates=[100, Decimal("100.001")],
        rate_source="합성 시험",
    )
    assert tie["cost_result"] == "동률"
    assert tie["break_even_krw_per_km"] == 100
    assert gain["net_saving_krw"] == 0.000003
    assert gain["cost_result"] == "유리"
    assert compare(redemption_ratio=0)[0]["extra_cost_krw"] == 0


def test_zero_base_is_not_zero_percent_and_same_policy_is_a_tie():
    no_use = replace(RULE, distance_m=0, approved_points=0, work_seconds=0)
    row = compare(no_use, no_use)[0]
    assert row["m_change_ratio"] is None
    assert row["points_change_ratio"] is None
    assert row["work_seconds_change_ratio"] is None
    assert row["net_saving_krw"] == 0


def test_daejeon_has_only_conditional_threshold_until_given_its_own_rate():
    pair = [replace(row, region="daejeon") for row in (RULE, LEARNED)]
    (row,) = compare(*pair)
    assert row["cost_result"] == "판정 보류"
    assert row["break_even_krw_per_km"] == 125
    assert row["km_saved"] == 800
    assert row["candidate_points"] == 300000
    assert (
        row["rate_krw_per_km"]
        is row["net_saving_krw"]
        is row["vehicle_saving_krw"]
        is None
    )
    with pytest.raises(ValueError, match="근거"):
        compare(*pair, rates=[379])
    (priced,) = compare(*pair, rates=[150], rate_source="대전 실험 가정")
    assert priced["comparison_id"] == row["comparison_id"]
    assert priced["net_saving_krw"] == 20000


def test_repeat_then_seed_mean_then_day_sum_and_period_threshold():
    # 1일차 시드별 거리 절감량은 (100+300)/2, 400km. 2일차는 100km.
    keys = [(FIRST, 1, 0), (FIRST, 1, 1), (FIRST, 2, 0), (SECOND, 1, 0)]
    baseline = [replace(RULE, day=d, seed=s, repeat=r) for d, s, r in keys]
    candidate = [
        replace(LEARNED, day=d, seed=s, repeat=r, distance_m=m)
        for (d, s, r), m in zip(keys, [4900000, 4700000, 4600000, 4900000], strict=True)
    ]
    rows = compare_costs(baseline, reversed(candidate), expected=keys)
    assert rows == compare_costs(reversed(baseline), candidate, expected=reversed(keys))
    row = rows[0]
    assert row["days"] == 2
    assert row["samples"] == 4
    assert row["seeds"] == [1, 2]
    assert row["baseline_m"] == 10000000
    assert row["raw_baseline_m"] == 20000000
    assert row["raw_candidate_points"] == 1200000
    assert row["candidate_points"] == 600000
    assert row["baseline_work_seconds"] == 200
    assert row["km_saved"] == 400
    assert row["break_even_krw_per_km"] == 500
    first = compare_costs(baseline[:3], candidate[:3], expected=keys[:3])[0]
    last = compare_costs(baseline[3:], candidate[3:], expected=keys[3:])[0]
    for key in ("extra_cost_krw", "km_saved", "net_saving_krw"):
        assert row[key] == first[key] + last[key]
    with pytest.raises(ValueError, match="섞였"):
        compare_costs(
            baseline,
            [*candidate[:3], replace(candidate[3], model_id="changed")],
            expected=keys,
        )


@pytest.mark.parametrize(
    "change",
    [
        {"settled": False},
        {"settled": None},
        {"region": "daejeon"},
        {"day": SECOND},
        {"condition": "monthly"},
        {"repeat": 1},
        {"seed": 99},
        {"input_hash": "f" * 64},
        {"source_hash": ""},
        {"distance_m": float("nan")},
        {"distance_m": -1},
        {"approved_points": 0.5},
        {"work_seconds": float("inf")},
        {"approved_points": True},
    ],
)
def test_invalid_or_mismatched_pair_does_not_produce_a_partial_total(change):
    with pytest.raises(ValueError):
        compare(b=replace(LEARNED, **change))


def test_reject_duplicate_or_missing_even_when_absent_from_both():
    with pytest.raises(ValueError, match="중복"):
        compare_costs([RULE, RULE], [LEARNED], expected=EXPECTED)
    with pytest.raises(ValueError, match="중복"):
        compare_costs([RULE], [LEARNED], expected=EXPECTED * 2)
    with pytest.raises(ValueError, match="누락"):
        compare_costs([RULE], [LEARNED], expected=[*EXPECTED, (SECOND, 1, 0)])


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True])
def test_invalid_money_assumptions(value):
    with pytest.raises((TypeError, ValueError)):
        compare(rates=[value], rate_source="시험")
    with pytest.raises((TypeError, ValueError)):
        compare(redemption_ratio=value)
    with pytest.raises(ValueError):
        compare(redemption_ratio=1.1)


def test_csv_and_json_retain_provenance_and_numeric_nulls():
    rows = compare(rates=[379], rate_source="=위험한 입력")
    assert json.loads(costs_json(rows)) == rows
    (row,) = csv.DictReader(StringIO(costs_csv(rows)))
    assert row["rate_source"] == "'=위험한 입력"
    assert row["net_saving_krw"] == "203200"
    assert row["sources"] and json.loads(row["sources"]) == rows[0]["sources"]
    assert row["baseline_model"] == ""
    assert row["formula_version"] == rows[0]["formula_version"]
