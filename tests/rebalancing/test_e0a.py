"""E0-A 입력 계약은 트럭·예측·배차의 상태에 의존하지 않는다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    CityBudget,
    Demand,
    InventoryRange,
    NetworkSnapshot,
    PolicyInput,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.contracts.independent import MileageView
from ai_backend.rebalancing.engine import MileageLimits, SimulationEngine
from ai_backend.rebalancing.engine.citizens import OfferNetwork, ReturnOption
from ai_backend.rebalancing.engine.network import ReturnLimit
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import E0A_COLUMNS, SlotLayout, encode_mileage

AT = datetime(2025, 1, 6, tzinfo=timezone(timedelta(hours=9)))
A = StationState("1", "c", 10, 0, True, Usage(1, 2), Usage(3, None), Usage(0, 0))
B = replace(A, station_no="2", inventory=12, recent_30m=Usage(2, 3))
CENTER = CenterState("c", 1, 2, 3, 10)
CITY = NetworkSnapshot(AT, (A, B), (CENTER,), lead_minutes=2)
LINKS = OfferNetwork(
    {
        "1": (ReturnOption.from_meters("2", 300),),
        "2": (ReturnOption.from_meters("1", 2),),
    },
    ReturnLimit.RACKS,
)
STATE = PolicyInput(CITY, {}, offer_network=LINKS)
LAYOUT = SlotLayout(("1", "2", "absent"), ("c",))
BUDGET = CityBudget(200, 50)


def view(state=STATE, budget=BUDGET):
    return MileageView.from_input(state, budget)


def test_direct_offers_require_exact_two_minute_cutoff():
    pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import MileageModel

    model = MileageModel(LAYOUT, state_width=26)
    assert model.offers(view()).keys() == {"1", "2"}
    for seconds in (0, 119, 121):
        invalid = replace(view(), cutoff=AT - timedelta(seconds=seconds))
        with pytest.raises(ValueError, match="2분"):
            model.offers(invalid)


def test_e0a_schema_usage_pairs_and_neighbors():
    city = encode_mileage(view(), LAYOUT, holidays={AT.date()})
    assert city.width == len(E0A_COLUMNS) == 26
    assert city.active.tolist() == [True, True, False]
    assert city.recent_valid[0].tolist() == [True, True, True, False, True, True]
    assert city.inactive_reason[-1] == "absent"
    rows = city.joined()
    np.testing.assert_allclose(
        rows[0],
        [
            0,
            10,
            0,
            1,
            1,
            2,
            0,
            0,
            0,
            0,
            1,
            0,
            1,
            0,
            1,
            0,
            0,
            1,
            1,
            300,
            1.2,
            0,
            np.log(3),
            np.log(4),
            0.25,
            26 / 31,
        ],
    )
    np.testing.assert_array_equal(rows[1, 22:24], [-1, -1])
    assert not rows[2].any()
    assert not encode_mileage(view(budget=None), LAYOUT).active.any()
    assert not encode_mileage(view(budget=CityBudget(0, 0)), LAYOUT).active.any()
    assert encode_mileage(view(budget=CityBudget(10, 0)), LAYOUT).active.sum() == 2


def test_nearest_three_with_valid_status_and_location_only():
    others = tuple(
        replace(B, station_no=str(i), inventory=i, operating=i != 7)
        for i in range(2, 8)
    )
    links = OfferNetwork(
        {
            "1": tuple(
                ReturnOption.from_meters(str(i), m)
                for i, m in [(5, 300), (4, 300), (3, 200), (2, 100), (6, 301), (7, 10)]
            )
        },
        ReturnLimit.RACKS,
    )
    state = replace(
        STATE, snapshot=replace(CITY, stations=(A, *others)), offer_network=links
    )
    row = encode_mileage(view(state), LAYOUT, inference=True).joined()[0]
    np.testing.assert_allclose(row[18:24], [3, 100, 0.3, 0, np.log(7), np.log(10)])
    missing = replace(
        state, offer_network=replace(links, missing_locations=frozenset({"1"}))
    )
    city = encode_mileage(view(missing), LAYOUT, inference=True)
    assert not city.joined()[0, 18:24].any() and city.missing_location[0]


def test_truck_and_forecast_cannot_affect_actor_critic():
    pytest.importorskip("gymnasium")
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.gym_env import policy_spec
    from ai_backend.rebalancing.mileage_model import JointModel, MileageModel

    model = MileageModel(LAYOUT, state_width=26)
    altered = replace(
        STATE,
        snapshot=replace(
            CITY,
            stations=(
                B,
                replace(
                    A, pending_delivery=30, in_progress=True, arrival_protected=True
                ),
            ),
            centers=(CenterState("c"),),
        ),
        complete_routes=True,
        dispatch_open=True,
        forecasts={"1": StationForecast(Demand(500, 100), Demand(5, 2))},
        ranges={"1": InventoryRange(0, 5, 10)},
    )
    base, changed = (encode_mileage(view(s), LAYOUT) for s in (STATE, altered))
    np.testing.assert_array_equal(base.joined(), changed.joined())
    assert model.offers(view()) == model.offers(view(altered))
    r1, r2 = model.active_rows(base), model.active_rows(changed)
    assert torch.equal(r1.allowed, r2.allowed)
    assert torch.equal(model.value_input(r1), model.value_input(r2))
    assert model.value_input(r1).shape == (27,)
    assert model.value(r1).item() == model.value(r2).item()
    empty = model.active_rows(encode_mileage(view(budget=None), LAYOUT))
    assert model.value_input(empty).count_nonzero() == 0
    assert policy_spec(LAYOUT, ActionSpace.MILEAGE, 26)["policy"] == "E0-A"
    with pytest.raises(ValueError):
        JointModel(LAYOUT, state_width=26)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_e0a_ppo_without_forecast(region):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.engine import CitizenResponse
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.mileage_training import PPOSettings, train_mileage

    def build(day, seed):
        return SimulationEngine(
            replace(CITY, lead_minutes=0),
            [],
            response=CitizenResponse(seed=seed, region=region),
            lead_minutes=2,
            mileage_limits=MileageLimits(city_monthly=1000),
            offer_options=LINKS.options,
        )

    env = RebalancingEnv(
        [AT.date()],
        LAYOUT,
        build,
        state_width=26,
        space=ActionSpace.MILEAGE,
        max_steps=4,
    )
    model, reports = train_mileage(
        env,
        steps=8,
        seed=10,
        settings=PPOSettings(rollout_steps=4, batch_size=2, epochs=1),
    )
    assert reports and model.city_mean.numel() == 0
    assert torch.isfinite(model.mean).all() and model.valid_count[0] > 0
    assert model.offers(view()).keys() == {"1", "2"}
