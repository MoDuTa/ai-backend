"""마일리지 전용 PPO의 규칙 배차 위임, 시각 경계와 수치 안정성을 검증한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    Mileage,
    NetworkSnapshot,
    PolicyDecision,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import SlotLayout, encode_observation
from ai_backend.rebalancing.predictors import FixedDemandPredictor

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch", reason="uv run --locked --group rl pytest")
from ai_backend.rebalancing.gym_env import RebalancingEnv
from ai_backend.rebalancing.mileage_model import ActiveRows, MileageModel
from ai_backend.rebalancing.mileage_training import (
    PPOSettings,
    _advantages,
    _collect,
    _surrogate,
    train_mileage,
)

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
A = StationState(
    "A",
    "C",
    20,
    2,
    True,
    pending_delivery=0,
    pending_pickup=0,
    usage_history=(Usage(0, 0),) * 6,
)
B = replace(A, station_no="B", inventory=17)
C = replace(A, station_no="C", center_id="D", inventory=5)
CITY = NetworkSnapshot(
    AT, (A, B, C), (CenterState("C", 0, 0, 0, 0), CenterState("D", 0, 0, 0, 0))
)
LAYOUT = SlotLayout(("A", "B", "C", "absent"), ("C", "D"))
ZERO = Demand(0, 0)
QUICK = PPOSettings(rollout_steps=6, batch_size=3, epochs=2)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def build(day, seed, *, initial=CITY, policy=None):
    assert day == AT.date()
    return SimulationEngine(
        initial,
        [Trip("t", AT, AT + timedelta(minutes=4), "A", "B")],
        policy=policy,
        mileage_seed=seed,
        predictor=FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO)),
        operating_ranges=lambda s: dict.fromkeys(
            s.by_station, InventoryRange(5, 10, 15)
        ),
    )


def environment(space=ActionSpace.MILEAGE, factory=build):
    return RebalancingEnv([AT.date()], LAYOUT, factory, space=space, max_steps=4)


def test_train_updates_actor_and_value_replays_seed_and_hands_off_trucks():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        initial = MileageModel(LAYOUT)
    state = torch.random.get_rng_state()
    logs = []
    model, reports = train_mileage(
        environment(), steps=10, settings=QUICK, on_update=logs.append
    )
    assert torch.equal(state, torch.random.get_rng_state())
    assert logs == reports and [r.steps for r in reports] == [6, 4]
    assert sum(sum(r.actions) for r in reports) == 30
    assert all(0 <= r.clip_fraction <= 1 for r in reports)
    assert all(
        np.isfinite(
            [r.policy_loss, r.value_loss, r.joint_log_ratio_min, r.joint_log_ratio_max]
        ).all()
        for r in reports
    )
    assert not torch.equal(initial.actor[-1].weight, model.actor[-1].weight)
    assert not torch.equal(initial.critic[-1].weight, model.critic[-1].weight)
    assert model.mean[1].item() == 20  # 없는 슬롯은 표준화에서 제외한다.
    again, same = train_mileage(environment(), steps=10, settings=QUICK)
    assert same == reports and not model.training
    for key, value in model.state_dict().items():
        assert torch.equal(again.state_dict()[key], value)
    sim = build(AT.date(), 42, policy=model)
    decision = sim.plan().decision
    assert set(decision.actions) == {"A", "B", "C"}
    assert all(a.intervention is None for a in decision.actions.values())
    assert not policy_goals(decision)
    reversed_city = replace(CITY, stations=(C, B, A), centers=CITY.centers[::-1])
    assert (
        model.decide(build(AT.date(), 42, initial=reversed_city).observe())
        == decision.actions
    )


@pytest.mark.parametrize("choice", list(Mileage))
def test_each_mileage_choice_keeps_truck_delegation_and_inactive_noop(choice):
    env = environment()
    env.reset()
    model = MileageModel(LAYOUT)
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.zero_()
        model.actor[-1].bias[list(Mileage).index(choice)] = 10
    vector = model.predict(env.current)
    assert vector[-1] == 0
    obs = build(AT.date(), 1).observe()
    actions = ActionSpace.MILEAGE.decode(env.current, vector)
    assert actions == model.decide(obs)
    assert all(a.mileage is choice and a.intervention is None for a in actions.values())
    assert not policy_goals(PolicyDecision(obs, actions))


def test_center_pool_uses_only_contemporaries_at_that_center():
    model = MileageModel(LAYOUT)

    def logs(initial):
        raw = build(AT.date(), 0, initial=initial).observe()
        return model.log_probs(
            ActiveRows.from_city(encode_observation(raw, layout=LAYOUT))
        )

    scores = logs(CITY)
    changed = logs(replace(CITY, stations=(A, replace(B, inventory=5), C)))
    assert not torch.equal(scores[0], changed[0])
    torch.testing.assert_close(scores[2], changed[2])


def test_gae_bootstraps_at_truncation_but_never_carries_new_day_rewards_back():
    env = environment()
    env.reset()
    base = _collect(env, MileageModel(LAYOUT), torch.Generator().manual_seed(42))
    steps = [
        replace(base, reward=1, value=0, boundary_value=v) for v in (None, 4, 0, None)
    ]
    _, targets = _advantages(steps, 8, replace(QUICK, gamma=0.5, gae_lambda=1))
    torch.testing.assert_close(targets, torch.tensor([2.5, 3.0, 1.0, 5.0]))


def test_per_station_clipping_stays_finite_when_joint_ratio_overflows():
    ratios = torch.tensor([2.0, 0.5] * 1500)
    delta = ratios.log()
    assert torch.isinf(delta[::2].sum().exp())
    positive, count = _surrogate(delta, torch.tensor(1.0), 0.2)
    negative, _ = _surrogate(delta, torch.tensor(-1.0), 0.2)
    assert count == 3000
    assert positive.item() == pytest.approx(-0.85)
    assert negative.item() == pytest.approx(1.4)
    with pytest.raises(FloatingPointError):
        _surrogate(torch.tensor([float("nan")]), torch.tensor(1.0), 0.2)


def test_rejects_wrong_policy_and_no_usable_training_samples():
    with pytest.raises(ValueError, match="마일리지"):
        train_mileage(environment(ActionSpace.JOINT))
    closed = replace(
        CITY, stations=tuple(replace(s, operating=False) for s in CITY.stations)
    )
    env = environment(factory=lambda day, seed: build(day, seed, initial=closed))
    with pytest.raises(ValueError, match="지점"):
        train_mileage(env, steps=2)
    other = encode_observation(build(AT.date(), 0).observe())
    with pytest.raises(ValueError, match="슬롯"):
        MileageModel(LAYOUT).predict(other)
