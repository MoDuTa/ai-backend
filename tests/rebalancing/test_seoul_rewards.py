"""서울 보상 진단의 경계 사례."""

from types import SimpleNamespace as Item

import pytest

from ai_backend.rebalancing.contracts import Mileage, StationAction, TruckIntervention
from ai_backend.rebalancing.evaluation.seoul_rewards import SeoulRewardAudit, shares


def test_offers_ignore_withheld():
    stations = {
        k: Item(center_id="1", capacity=10, inventory=v)
        for k, v in zip("abcd", [0, 20, 3, 0], strict=True)
    }
    decision = Item(
        observation=Item(snapshot=Item(by_station=stations)),
        actions={
            "a": StationAction(Mileage.RENTAL_100),
            "b": StationAction(Mileage.RETURN_200),
            "c": StationAction(Mileage.NONE),
            "d": StationAction(Mileage.NONE, TruckIntervention.NONE),
        },
    )
    audit = SeoulRewardAudit()
    audit.observe(
        Item(plan=Item(decision=decision, independent=Item(offers={"a", "b", "c"}))),
        None,
    )
    report = audit.summary(
        {
            "by_center": [
                {"center_id": "1", "failures": 1},
                {"center_id": "2", "failures": 0},
            ],
            "seoul": {"failures": 1},
            "weights": {"failures": 1},
        }
    )
    assert report["actions"]["no_offer_rate"] == pytest.approx(1 / 3)
    assert report["actions"]["opposite_offers"] == 2
    assert report["actions"]["truck_actions"]["0"] == 1
    assert report["centers"][1]["no_offer_rate"] is None
    assert shares({"x": 0}, {"x": 1}) == {"x": None}


def test_reward_replays_do_not_change_terms_or_weights():
    from dataclasses import asdict

    from ai_backend.rebalancing.engine.rewards import REWARD_WEIGHTS, RewardTerms
    from ai_backend.rebalancing.evaluation.seoul_rewards import crossing, rescore

    baseline = asdict(RewardTerms(failures=10))
    terms = asdict(RewardTerms(failures=9, approved_points=100000))
    scores = rescore(terms)
    assert len(scores) == 9 and scores["W0-B"] == -10
    assert scores["W4"] == -29 and scores["cost_B"] == -11
    assert crossing(baseline, terms) == pytest.approx(1e-5)
    assert crossing(baseline, baseline) is None
    assert crossing(baseline, dict(terms, failures=11)) is None
    assert (
        terms["approved_points"] == 100000
        and REWARD_WEIGHTS["approved_points"] == 0.0002
    )
    with pytest.raises(ValueError):
        rescore(dict(terms, distance_km=float("nan")))
