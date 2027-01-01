import asyncio

import pytest
from nicegui.testing.user_simulation import user_simulation

from ai_backend.ui.policy_dashboard import (
    COLORS,
    condition_data,
    plots,
    policy_dashboard,
)


def batch(region):
    result = {"summary": [], "pairs": []}
    costs = []
    for scenario in ["기본", "수락 0배"]:
        for i, name in enumerate(COLORS):
            result["summary"].append(
                {
                    "condition": scenario,
                    "policy": name,
                    "rental_rate": 0.1 * i,
                    "return_rate": None if i == 0 else 0.02,
                    "km": 2 * i,
                    "approved_points": 10 * i,
                }
            )
            if i:
                costs.append(
                    {
                        "region": region,
                        "condition": scenario,
                        "baseline_id": "B",
                        "candidate_id": name,
                        "baseline_m": 0,
                        "candidate_m": 2000 * i,
                        "baseline_points": 0,
                        "candidate_points": 10 * i,
                        "rate_krw_per_km": 379 if region == "seoul" else None,
                        "redemption_ratio": 1,
                        "provisional": scenario != "기본",
                    }
                )
        result["pairs"].append(
            {
                "condition": scenario,
                "base_condition": scenario,
                "base": "C",
                "policy": "T+E0-A",
                "rental_rate_pp": 0.5,
                "return_rate_pp": None,
                "screen": "보류",
                "reason": "표본 미달",
                "better_days": 2,
                "worse_days": 1,
                "valid_days": 4,
                "extra_seconds": 0.3,
                "approved_delta": 4,
                "km_saved": -1.2,
            }
        )
    result["pairs"].append({"condition": "수락 0배", "base_condition": "기본"})
    return {
        "region": region,
        "analysis": result,
        "costs": costs,
        "matrix": {"기본": {}, "수락 0배": {}},
    }


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_policy_charts_show_only_same_scenario_and_available_costs(region):
    data = batch(region)
    rows, pairs, _resources, prices = condition_data(data, "기본")
    assert len(rows) == 6 and len(pairs) == 1
    if region == "seoul":
        assert prices["cost-379"]["C"] == 768
    else:
        assert not prices
    assert "cost-379" not in condition_data(data, "수락 0배")[2]
    bar, points = plots(rows, prices, "return_rate", "km")
    assert bar["series"][0]["data"][0]["value"] is None
    assert len(points["series"][0]["data"]) == 5
    assert points["series"][0]["data"][0]["value"] == [2, 2]

    async def run():
        async with user_simulation(lambda: policy_dashboard(data)) as user:
            await user.open("/")
            await user.should_see("표본 미달")
            with user:
                [rate] = user.find(marker="matrix-rate").elements
                rate.set_value("return_rate")
                [scenario] = user.find(marker="matrix-condition").elements
                scenario.set_value("수락 0배")
            [resource] = user.find(marker="matrix-resource").elements
            assert "cost-379" not in resource.options

    asyncio.run(run())
