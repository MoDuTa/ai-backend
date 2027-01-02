"""트럭 전용 정책의 입력, 행동 제한과 상대 정책 독립성."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
    StationState,
    TruckIntervention,
)
from ai_backend.rebalancing.engine import SimulationEngine
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import TRUCK_WIDTH, encode_observation
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 3, 1, 8, tzinfo=timezone(timedelta(hours=9)))
T = ActionSpace.TRUCK


def state(stock=4, **changes):
    station = replace(
        StationState("a", "c", 10, stock, True, pending_delivery=0, pending_pickup=0),
        **changes,
    )
    snap = NetworkSnapshot(AT, (station,), (CenterState("c", 2, 10, 0, 20),))
    predictor = FixedDemandPredictor(StationForecast(Demand(3, 0), Demand(0, 2)))
    obs = SimulationEngine(
        snap,
        [],
        predictor=predictor,
        operating_ranges=lambda s: {"a": InventoryRange(3, 7, 9)},
    ).observe()
    return replace(
        obs, snapshot=replace(obs.snapshot, lead_minutes=2), rostered_trucks={"c": 1}
    )


def encode(obs):
    return encode_observation(obs, state_width=TRUCK_WIDTH)


def test_truck_input_and_action_ids():
    obs = state()
    city = encode(obs)
    assert city.joined().shape == (1, 57) and city.joined()[0, -1] == 1
    assert city.city_stats.size == 0
    assert T.masks(city).tolist() == [True, True, True]
    assert [T.decode(city, [i])["a"].intervention.value for i in range(3)] == [
        0,
        50,
        100,
    ]
    assert T.masks(encode(state(6))).tolist() == [True, False, True]
    assert T.decode(encode(state(7)), [0])["a"].intervention is TruckIntervention.NONE
    with pytest.raises(ValueError, match="근무 차량"):
        encode(replace(obs, rostered_trucks=None))


@pytest.mark.parametrize(
    "obs",
    [
        state(0),
        state(40),
        state(in_progress=True),
        state(pending_delivery=2),
        state(arrival_protected=True),
        replace(state(), dispatch_open=False),
        replace(state(), rostered_trucks={"c": 0}),
    ],
)
def test_forced_delegation_is_not_zero_intervention(obs):
    city = encode(obs)
    assert T.masks(city).tolist() == [True, False, False]
    assert T.decode(city, [0]) == {}
    with pytest.raises(ValueError, match="선택"):
        T.decode(city, [2])
    assert T.decode_masked(city, np.array([2])) == ({}, 1)


def truck_env(*, max_steps=5, cadence="R1"):
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.engine import CitizenResponse, Opening
    from ai_backend.rebalancing.experiment_settings import Experiment
    from ai_backend.rebalancing.fieldops.routing import Truck
    from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.observations import SlotLayout

    start = AT.replace(hour=0)
    stations = (
        StationState("a", "c", 10, 4, True),
        StationState("b", "c", 10, 9, True),
    )
    snap = NetworkSnapshot(start, stations, (CenterState("c", 1, 0, 0, 15),))

    def build(day, seed):
        depot = (37.5, 127)
        fleet = VehicleFleet(
            [Truck("v", "c", depot)],
            {"c": depot},
            {"a": (37.501, 127), "b": (37.502, 127)},
            cadence=cadence,
        )
        return SimulationEngine(
            snap,
            [],
            vehicles=fleet,
            lead_minutes=2,
            opening=Opening(assumed_receipt=True),
            response=CitizenResponse(region="daejeon", seed=seed),
            predictor=FixedDemandPredictor(StationForecast(Demand(3, 0), Demand(0, 2))),
            operating_ranges=lambda s: {k: InventoryRange(3, 7, 9) for k in ("a", "b")},
        )

    return RebalancingEnv(
        [start.date()],
        SlotLayout.union([snap]),
        build,
        space=T,
        state_width=TRUCK_WIDTH,
        experiment=Experiment(lead_minutes=2),
        max_steps=max_steps,
    )


def test_truck_batched_inference_uses_truck_schema_and_unambiguous_masks():
    from ai_backend.rebalancing.joint_policy import BatchedPolicy

    def scores(x):
        assert x.shape == (1, 57)
        return np.array([[0.0, 2.0, 1.0]])

    policy = BatchedPolicy(scores, space=T)
    assert policy.decide(state(6))["a"].intervention is TruckIntervention.FULL
    assert policy.decide(state(5))["a"].intervention is TruckIntervention.HALF
    assert policy.decide(state(0)) == {}


def test_partner_identity_and_no_silent_fallback():
    from ai_backend.rebalancing.truck_partner import MileageReference

    partner = MileageReference("fixed", 8, "a" * 64)
    assert MileageReference.parse(partner.metadata()) == partner
    assert MileageReference.parse({"policy": "C"}) is None
    for row in (None, {"policy": "F"}, {**partner.metadata(), "checksum": ""}):
        with pytest.raises(ValueError):
            MileageReference.parse(row)


def test_truck_ppo():
    env = truck_env()
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_training import PPOSettings, train_truck
    from ai_backend.rebalancing.version import execution_version

    settings = PPOSettings(rollout_steps=5, batch_size=5, epochs=2)
    model, history = train_truck(env, steps=10, settings=settings)
    assert model.city_mean.numel() == 0
    assert env.policy_spec()["version"] == 6
    assert model.width == 57 and model.space.width == 3
    assert all(len(u.actions) == 3 and np.isfinite(u.value_loss) for u in history)
    assert any(sum(u.actions) > u.forced_actions for u in history)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert (
        len(
            execution_version("seoul", "main", "average", "T")[
                "truck_intervention_options"
            ]
        )
        == 3
    )
    predictor = "model-c:model-" + "0" * 64
    version = execution_version("seoul", "main", predictor, "T")
    assert version["forecast_model_version"] == predictor
    assert version["predictor_sha256"] == "0" * 64
    assert version["model_period_mode"] == "retrospective-targets-v1"
    with pytest.raises(ValueError, match="해시"):
        execution_version("seoul", "main", predictor[:-1], "T")
    with pytest.raises(ValueError, match="과거 평균"):
        execution_version("seoul", "main", predictor, "E0-A")


@pytest.mark.parametrize(
    "cadence, steps", [("R2", 3), ("R3", 6), ("R4", 12), ("R5", 12)]
)
def test_truck_waits_for_scheduled_round(cadence, steps):
    env = truck_env(max_steps=steps + 1, cadence=cadence)
    env.reset(seed=1)
    for _ in range(steps):
        *_, info = env.step(np.zeros(2, dtype=int))
        assert info["truck_choices"] == 0
    *_, info = env.step(np.zeros(2, dtype=int))
    assert info["truck_choices"] > 0


def test_truck_ppo_excludes_intermediate_rounds():
    pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_training import PPOSettings, train_truck

    env = truck_env(max_steps=8, cadence="R4")
    _, updates = train_truck(
        env, steps=8, settings=PPOSettings(rollout_steps=8, batch_size=8, epochs=1)
    )
    assert updates and all(sum(u.actions) == u.forced_actions for u in updates)


def test_truck_gym_and_fieldops():
    env = truck_env()
    from gymnasium.utils.env_checker import check_env

    check_env(env, skip_render_check=True)
    env.reset(seed=1)
    env.step(np.zeros(2, dtype=int))
    assert env.current.joined()[:, -1].tolist() == [1, 1]
    _, _, _, _, info = env.step(np.array([1, 2]))
    assert info["truck_choices"] == 2 and info["truck_forced"] == 0
    assert info["truck_work"]["requested_delivery"] == 2
    assert info["truck_work"]["requested_pickup"] == 2


def test_truck_loss_charges_service_and_actual_work():
    from ai_backend.rebalancing.engine.rewards import RewardTerms
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

    env = truck_env()
    assert env.experiment == TRUCK_EXPERIMENT
    terms = RewardTerms(
        failures=1,
        abandonments=1,
        distance_km=5,
        handling_minutes=4,
        approved_points=200,
    )
    assert terms.score(weights=env.experiment.weights) == pytest.approx(-2.22)
    env.reset(seed=1)
    for action in ([0, 0], [1, 2], [0, 0]):
        _, score, _, _, info = env.step(np.asarray(action))
        assert score == pytest.approx(-sum(info["truck_loss_terms"].values()))
        assert info["truck_loss_terms"]["approved_points"] == 0
        assert info["truck_loss_terms"]["distance_km"] == pytest.approx(
            info["seoul"]["distance_km"] * 0.04
        )


@pytest.mark.parametrize(
    ("stock", "band"), [(1, InventoryRange(7, 7, 10)), (10, InventoryRange(1, 3, 3))]
)
def test_seoul_clamped_half_does_not_duplicate_full_action(stock, band):
    obs = replace(state(stock), ranges={"a": band})
    city = encode(obs)
    assert T.masks(city).tolist() == [True, False, True]
    with pytest.raises(ValueError, match="선택"):
        T.decode(city, [1])
    assert T.decode(city, [2])["a"].intervention.value == 100


def test_seoul_zero_observed_trucks_is_a_delegation_even_at_shift_open():
    obs = state()
    snap = replace(obs.snapshot, centers=(CenterState("c", 0, 0, 0, 0),))
    city = encode(replace(obs, snapshot=snap))
    assert T.decode(city, [0]) == {}


def test_seoul_previous_execution_can_only_replay_recorded_events():
    from ai_backend.rebalancing.evaluation.recording import _event_version
    from ai_backend.rebalancing.version import execution_version

    for name in ("E0-A", "T"):
        now = execution_version("seoul", "main", "historical", name)
        previous = {**now, "environment_version": "independent-city-v1"}
        if name == "T":
            previous.update(
                observation_schema_version="truck-57-v1",
                mask_version="truck-dispatch-v2",
            )
        assert _event_version(now, previous) == previous != now
        assert _event_version(now, {**previous, "region": "other"}) != {
            **previous,
            "region": "other",
        }
