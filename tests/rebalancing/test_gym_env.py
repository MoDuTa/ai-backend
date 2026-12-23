"""서울 전역 단일 환경의 시각 경계, 합집합, 정책 입력과 엔진 보상 검증."""

import json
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
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    ConservationError,
    MileageState,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.mileage import experiment_limits
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import SlotLayout, encode_observation
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.predictors import FixedDemandPredictor

gym = pytest.importorskip("gymnasium", reason="uv run --locked --group rl pytest")
from gymnasium.utils.env_checker import check_env

from ai_backend.rebalancing.gym_env import RebalancingEnv

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
FIRST = AT.date()
SECOND = FIRST + timedelta(days=1)
WEST = CenterState("west", 0, 0, 0, 0)
A = StationState(
    "A",
    "west",
    20,
    1,
    True,
    pending_delivery=0,
    pending_pickup=0,
    usage_history=(Usage(0, 0),) * 6,
)
B = replace(A, station_no="B", inventory=10)
C = replace(A, station_no="C", center_id="east", inventory=3)
DAYS = {
    FIRST: NetworkSnapshot(AT, (B, A), (WEST,)),
    SECOND: NetworkSnapshot(
        AT + timedelta(days=1), (C,), (replace(WEST, center_id="east"),)
    ),
}
LAYOUT = SlotLayout.union(DAYS.values())
ZERO = Demand(0, 0)
PREDICTOR = FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO))


def build(day, seed, *, predictor=PREDICTOR, **kwargs):
    trips = (
        [Trip("t", AT + timedelta(minutes=2), AT + timedelta(minutes=6), "A", "B")]
        if day == FIRST
        else []
    )
    return SimulationEngine(
        DAYS[day],
        trips,
        predictor=predictor,
        operating_ranges=lambda s: dict.fromkeys(
            s.by_station, InventoryRange(5, 10, 15)
        ),
        response=CitizenResponse(seed=seed),
        mileage_seed=seed,
        **kwargs,
    )


def environment(**kwargs):
    return RebalancingEnv(DAYS.keys(), LAYOUT, build, holidays=[SECOND], **kwargs)


@pytest.mark.parametrize("space", list(ActionSpace))
def test_gymnasium_checker_and_reproducible_reset(space):
    env = environment(space=space)
    check_env(env, skip_render_check=True)
    first, info = env.reset(seed=12)
    env.step(np.zeros(3, dtype=np.int64))
    again, other = env.reset(seed=12)
    np.testing.assert_array_equal(first, again)
    assert info == other
    assert first.dtype == np.float32 and first.shape == (3, 44)
    assert env.action_space.nvec.tolist() == [space.width] * 3


@pytest.mark.parametrize(
    ("space", "action"), [(ActionSpace.MILEAGE, 1), (ActionSpace.JOINT, 3)]
)
def test_shared_budget_observation_and_mileage_only_mask(space, action):
    def limited(day, seed):
        return build(
            day,
            seed,
            mileage_limits=experiment_limits(150),
            mileage_opening=MileageState(AT, {}),
        )

    env = RebalancingEnv([FIRST], LAYOUT, limited, space=space)
    obs, _ = env.reset(seed=7)
    np.testing.assert_array_equal(obs[:2, -2:], [[1, 1], [1, 1]])
    assert env.action_masks()[action]
    obs, _, _, _, info = env.step([action, 0, 0])
    assert info["budget_remaining"] == 50 and info["seoul"]["approved_points"] == 100
    np.testing.assert_allclose(obs[:2, -2:], [[1 / 3, 1], [1 / 3, 1]])
    allowed = env.action_masks().reshape(3, space.width)
    assert allowed[:, 0].all() and not allowed[:, action:].any()
    if space is ActionSpace.JOINT:
        assert allowed[0, :3].all()
    assert env.step([action, 0, 0])[-1]["blocked_actions"] == 1
    assert env.reset(seed=7)[0][0, -2] == 1


def test_zero_unknown_and_partial_budget():
    base = build(FIRST, 7).observe()
    unknown = encode_observation(base)
    assert unknown.mileage_available and not unknown.centers[0, -2:].any()
    empty = replace(base, budget=CityBudget(0, 0))
    assert encode_observation(empty).centers[0, -2:].tolist() == [0, 1]
    assert not encode_observation(empty).mileage_available
    assert ForecastMileage().decide(empty)["A"].mileage.value == "none"
    partial = replace(base, budget=CityBudget(150, 50, partial=True))
    assert encode_observation(partial).mileage_available
    with pytest.raises(ValueError):
        CityBudget(50, 100)


def test_dates_share_slots_holidays_and_masks_without_mutating_the_caller():
    env = environment()
    obs, info = env.reset(options={"day": FIRST})
    assert info["active"] == 2 and info["inactive"] == {"absent": 1}
    assert not obs[2].any() and obs[0, -9] == 0
    assert env.action_masks().reshape(3, 15).sum(axis=1).tolist() == [15, 5, 1]
    obs.fill(999)
    env.action_masks().fill(True)
    raw = np.array([0, 8, 1])
    _, reward, _, _, info = env.step(raw)
    assert raw.tolist() == [0, 8, 1]
    assert info["blocked_actions"] == info["total_blocked_actions"] == 2
    assert info["seoul"]["approved_points"] == 0
    assert info["seoul"] == info["by_center"]["west"]
    assert reward == -1 and info["bike_total"] == 11
    # 새 날짜에는 첫날의 차량·거래·정책 상태가 남지 않는다.
    obs, info = env.reset(options={"day": SECOND})
    assert info["total_blocked_actions"] == 0 and info["bike_total"] == 3
    assert not obs[:2].any() and obs[2, -9] == 1
    assert env.action_masks().reshape(3, 15).sum(axis=1).tolist() == [1, 1, 15]


@pytest.mark.parametrize(
    ("space", "action"), [(ActionSpace.MILEAGE, 1), (ActionSpace.JOINT, 3)]
)
def test_reward_matches_direct_engine_and_early_truncation_keeps_next_state(
    space, action
):
    env = environment(space=space, max_steps=1)
    _, start = env.reset(seed=7, options={"day": FIRST})
    obs, reward, terminated, truncated, info = env.step([action, 0, 0])
    assert truncated and not terminated and info["step"] == 1
    assert obs[0, 2] == 0 and obs[1, 2] == pytest.approx(11 / 20)
    assert info["seoul"]["approved_points"] == 100
    assert reward == pytest.approx(-1.1)
    direct = build(FIRST, start["episode_seed"])
    city = encode_observation(direct.observe(), layout=LAYOUT)
    step = direct.step(space.decode(city, [action, 0, 0]))
    assert reward == step.reward.seoul.score()
    np.testing.assert_array_equal(
        obs, encode_observation(direct.observe(), layout=LAYOUT).joined()
    )
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0, 0])


def test_terminal_does_not_read_next_day_and_rejects_steps_until_reset():
    times = []

    class TodayOnly:
        def predict(self, snapshot, *, full_plan):
            assert snapshot.at.date() == FIRST
            times.append(snapshot.at)
            return PREDICTOR.predict(snapshot, full_plan=full_plan)

    env = RebalancingEnv(
        [FIRST], LAYOUT, lambda day, seed: build(day, seed, predictor=TodayOnly())
    )
    with pytest.raises(gym.error.ResetNeeded):
        env.action_masks()
    env.reset()
    for i in range(144):
        obs, _, terminated, truncated, info = env.step([0, 0, 0])
        assert terminated == (i == 143) and not truncated
        assert info["step"] == i + 1 and info["bike_total"] == 11
        assert env.observation_space.contains(obs)
    assert not obs.any() and len(times) == 144
    assert info["at"] == (AT + timedelta(days=1)).isoformat()
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0, 0])
    env.reset()
    env.close()
    with pytest.raises(gym.error.ResetNeeded):
        env.action_masks()


def test_invalid_actions_do_not_advance_and_engine_errors_propagate(monkeypatch):
    engine = build(FIRST, 1)
    env = RebalancingEnv([FIRST], LAYOUT, lambda *_: engine)
    env.reset()
    for invalid in ([0, 0], [True, 0, 0], [0, 15, 0], [1.0, 0.0, 0.0], [-1, 0, 0]):
        with pytest.raises(ValueError):
            env.step(invalid)
    assert engine.snapshot.at == AT

    def fail(actions):
        raise ConservationError("수량 불일치")

    monkeypatch.setattr(engine, "step", fail)
    with pytest.raises(ConservationError):
        env.step([0, 0, 0])
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0, 0])


def test_slot_order_shape_and_action_contract_are_checked_before_reuse():
    env = environment()
    spec = json.loads(json.dumps(env.policy_spec()))
    env.check_policy(spec)
    for other in (
        environment(space=ActionSpace.MILEAGE),
        RebalancingEnv([FIRST], SlotLayout.union([DAYS[FIRST]]), build),
        RebalancingEnv([FIRST], SlotLayout(("B", "A", "C"), LAYOUT.center_ids), build),
    ):
        with pytest.raises(ValueError, match="정책"):
            other.check_policy(spec)
    spec["columns"].reverse()
    with pytest.raises(ValueError, match="정책"):
        env.check_policy(spec)


def test_day_constraints_and_empty_layout():
    for limit in (0, 145, True):
        with pytest.raises(ValueError):
            environment(max_steps=limit)
    with pytest.raises(ValueError):
        RebalancingEnv([FIRST], SlotLayout((), ()), build)
    with pytest.raises(ValueError):
        environment().reset(options={"day": FIRST - timedelta(days=1)})
    with pytest.raises(ValueError, match="자정"):
        RebalancingEnv([SECOND], LAYOUT, lambda *_: build(FIRST, 1)).reset()
    with pytest.raises(ValueError, match="신규"):
        RebalancingEnv([SECOND], SlotLayout.union([DAYS[FIRST]]), build).reset()
