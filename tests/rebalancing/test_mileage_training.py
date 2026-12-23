"""마일리지 전용·공동 PPO의 배차 개입, 시각 경계와 수치 안정성을 검증한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.city_value import CITY_COLUMNS, CITY_MASKS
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
from ai_backend.rebalancing.engine import CitizenResponse, SimulationEngine, Trip
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import SlotLayout, encode_observation
from ai_backend.rebalancing.predictors import FixedDemandPredictor

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch", reason="uv run --locked --group rl pytest")
from ai_backend.rebalancing.gym_env import RebalancingEnv
from ai_backend.rebalancing.mileage_model import ActiveRows, JointModel, MileageModel
from ai_backend.rebalancing.mileage_training import (
    PPOSettings,
    _advantages,
    _calibrate,
    _collect,
    _surrogate,
    train_joint,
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
        # 야간에도 전체 행동을 검증하기 위해 24시간 모의 근무표를 사용한다.
        response=CitizenResponse(region="daejeon"),
        mileage_seed=seed,
        predictor=FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO)),
        operating_ranges=lambda s: dict.fromkeys(
            s.by_station, InventoryRange(5, 10, 15)
        ),
    )


def environment(space=ActionSpace.MILEAGE, factory=build):
    return RebalancingEnv([AT.date()], LAYOUT, factory, space=space, max_steps=4)


@pytest.mark.parametrize("model_type", [MileageModel, JointModel])
def test_calibration_transforms_only_valid_quantities_and_preserves_masks(model_type):
    from ai_backend.rebalancing.observations import COLUMNS

    def factory(day, seed):
        a = replace(A, inventory=0, next_eta=AT + timedelta(minutes=30))
        b = replace(B, inventory=3)
        predictor = FixedDemandPredictor(
            StationForecast(ZERO, ZERO),
            by_station={"A": StationForecast(ZERO, ZERO, Demand(4, 0))},
        )
        return SimulationEngine(
            replace(CITY, stations=(a, b)),
            [],
            predictor=predictor,
            operating_ranges=lambda s: dict.fromkeys(
                s.by_station, InventoryRange(5, 10, 15)
            ),
        )

    model = model_type(LAYOUT)
    env = RebalancingEnv([AT.date()], LAYOUT, factory, space=model.space, max_steps=1)
    _calibrate(env, model, 42)
    rows, info = env.reset(seed=42)
    normalized = model.normalize(torch.from_numpy(rows.copy()))
    assert info["active"] == 2
    assert model.valid_count[COLUMNS.index("eta_minutes")] == 1
    assert model.valid_count[COLUMNS.index("expected_inventory_120")] == 1
    assert model.valid_count[COLUMNS.index("normal_load_ratio")] == 0
    assert model.mean[COLUMNS.index("eta_minutes")] == 0.25
    assert model.mean[COLUMNS.index("inventory")].item() == pytest.approx(
        np.log1p(3) / 2
    )
    assert model.mean[COLUMNS.index("predicted_rental_60_120")].item() == pytest.approx(
        np.log1p(4)
    )
    assert normalized[0, COLUMNS.index("inventory")].item() == pytest.approx(-1)
    assert normalized[1, COLUMNS.index("eta_minutes")] == 0
    assert normalized[1, COLUMNS.index("predicted_rental_60_120")] == 0
    assert normalized[:, COLUMNS.index("forecast_valid_120")].tolist() == [1, 0, 0, 0]
    assert not normalized[2:].any()
    assert torch.isfinite(normalized).all()


@pytest.mark.parametrize("width", [56, 77])
def test_value_inputs_match_between_independent_e_f_and_preserve_forced_context(width):
    raw = build(AT.date(), 0).observe()
    inputs = []
    for kind in (MileageModel, JointModel):
        model = kind(LAYOUT, state_width=width)
        city = encode_observation(raw, layout=LAYOUT, state_width=width)
        rows = model.active_rows(city)
        assert model.critic[0].in_features == width + len(CITY_COLUMNS) + len(
            CITY_MASKS
        )
        forced = rows.allowed.clone()
        forced[0] = False
        forced[0, 2] = True
        fixed = replace(rows, allowed=forced)
        assert model.log_probs(fixed)[0, 2].item() == 0
        torch.testing.assert_close(
            model.log_probs(rows)[1:], model.log_probs(fixed)[1:]
        )
        torch.testing.assert_close(model.value(rows), model.value(fixed))
        inputs.append(model.value_input(fixed))
        forced[0, 2] = False
        with pytest.raises(ValueError, match="허용된 행동"):
            model.log_probs(fixed)
        # 센터·지점 순서와 패딩 수만 바뀌면 ID별 행동 분포와 도시 가치는 같다.
        other_layout = SlotLayout(("C", "B", "A"), ("empty", "D", "C"))
        other = kind(other_layout, state_width=width)
        other.load_state_dict(model.state_dict())
        reordered = other.active_rows(
            encode_observation(raw, layout=other_layout, state_width=width)
        )
        torch.testing.assert_close(model.value(rows), other.value(reordered))
        torch.testing.assert_close(
            model.log_probs(rows), other.log_probs(reordered).flip(0)
        )
    torch.testing.assert_close(*inputs)
    e, f = MileageModel(LAYOUT), JointModel(LAYOUT)
    assert e.critic[0].weight.data_ptr() != f.critic[0].weight.data_ptr()


def test_city_calibration_counts_each_time_once_and_handles_unobserved_values():
    env = environment()
    model = MileageModel(LAYOUT)
    _calibrate(env, model, 42)
    assert model.valid_count[0] == 12
    assert model.city_count[CITY_COLUMNS.index("known_count")] == 4
    assert model.city_mean[CITY_COLUMNS.index("episode_steps_left")] == pytest.approx(
        142.5
    )
    before = model.city_mean.clone()
    raw = build(AT.date(), 0).observe()
    # 센터와 재고가 모두 누락되어도 시각과 도시 통계는 남는다.
    missing = replace(
        raw,
        snapshot=replace(
            raw.snapshot,
            centers=(),
            stations=tuple(
                replace(s, inventory=None, center_id=None)
                for s in raw.snapshot.stations
            ),
        ),
    )
    rows = model.active_rows(encode_observation(missing, layout=LAYOUT))
    assert not len(rows.features)
    x = model.value_input(rows)
    assert torch.isfinite(model.value(rows))
    assert not x[: model.width].any()
    assert x[model.width + CITY_COLUMNS.index("empty_ratio")] == 0
    assert x[model.width + CITY_COLUMNS.index("shortage")] == 0
    assert (
        x[model.width + len(CITY_COLUMNS) + CITY_MASKS.index("reported_centers")] == 0
    )
    torch.testing.assert_close(model.city_mean, before)


def test_city_inputs_split_stock_distributions_and_keep_actor_independent():
    model = MileageModel(LAYOUT)

    def collect(stock):
        snap = replace(
            CITY,
            stations=tuple(
                replace(s, inventory=v)
                for s, v in zip(CITY.stations, stock, strict=True)
            ),
        )
        obs = build(AT.date(), 0, initial=snap).observe()
        return model.active_rows(encode_observation(obs, layout=LAYOUT))

    balanced = collect([10, 10, 10])
    spread = collect([0, 10, 20])
    ratio = CITY_COLUMNS.index("empty_ratio")
    assert balanced.city_stats[ratio] == 0 and spread.city_stats[
        ratio
    ].item() == pytest.approx(1 / 3)
    changed = replace(balanced, city_stats=spread.city_stats)
    torch.testing.assert_close(model.log_probs(changed), model.log_probs(balanced))
    assert not torch.equal(model.value_input(changed), model.value_input(balanced))


def test_truncated_bootstrap_reads_next_city_statistics():
    env = RebalancingEnv(
        [AT.date()], LAYOUT, build, max_steps=1, space=ActionSpace.MILEAGE
    )
    env.reset(seed=42)
    model = MileageModel(LAYOUT)
    step = _collect(env, model, torch.Generator().manual_seed(42))
    following = model.active_rows(env.truncated_city)
    assert following.city_stats[-1] == 143 and step.rows.city_stats[-1] == 144
    assert step.boundary_value == pytest.approx(model.value(following).item())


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
    assert all(len(r.actions) == 5 for r in reports)
    assert all(0 <= r.clip_fraction <= 1 for r in reports)
    assert all(
        np.isfinite(
            [r.policy_loss, r.value_loss, r.joint_log_ratio_min, r.joint_log_ratio_max]
        ).all()
        for r in reports
    )
    assert not torch.equal(initial.actor[-1].weight, model.actor[-1].weight)
    assert not torch.equal(initial.critic[-1].weight, model.critic[-1].weight)
    assert model.mean[3].item() == pytest.approx(
        np.log1p(20)
    )  # 없는 슬롯은 표준화에서 제외한다.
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


def test_f_trains_all_actions_independently_of_e_and_repeats_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        initial = JointModel(LAYOUT)
    with pytest.raises(ValueError, match="공동"):
        train_joint(environment(), steps=1)
    env = environment(ActionSpace.JOINT)
    model, reports = train_joint(env, steps=10, settings=QUICK)
    assert isinstance(model, JointModel) and not model.training
    assert not torch.equal(initial.actor[-1].weight, model.actor[-1].weight)
    assert not torch.equal(initial.critic[-1].weight, model.critic[-1].weight)
    assert all(len(r.actions) == 15 and sum(r.actions) == r.steps * 3 for r in reports)
    assert all(
        np.isfinite(
            [r.policy_loss, r.value_loss, r.joint_log_ratio_min, r.joint_log_ratio_max]
        ).all()
        for r in reports
    )
    assert all(
        r.truck_work.assigned_delivery == r.truck_work.assigned_pickup == 0
        for r in reports
    )
    assert sum(r.truck_work.requested_delivery for r in reports) > 0
    assert sum(r.truck_work.requested_pickup for r in reports) > 0
    again, same = train_joint(env, steps=10, settings=QUICK)
    assert reports == same
    assert all(
        torch.equal(v, again.state_dict()[k]) for k, v in model.state_dict().items()
    )
    raw = build(AT.date(), 42).observe()
    decision = model.decide(raw)
    assert all(a.intervention is not None for a in decision.values())
    assert set(decision) == set(CITY.by_station)
    reversed_city = replace(
        CITY, stations=CITY.stations[::-1], centers=CITY.centers[::-1]
    )
    assert (
        model.decide(build(AT.date(), 42, initial=reversed_city).observe()) == decision
    )


@pytest.mark.parametrize("model_type", [MileageModel, JointModel])
def test_city_critic_uses_station_mean_not_center_mean_and_ignores_padding(model_type):
    model = model_type(SlotLayout(LAYOUT.station_ids, ("C", "D", "empty")))
    obs = encode_observation(build(AT.date(), 42).observe(), layout=model.layout)
    rows = ActiveRows.from_city(obs, model.space)
    pooled = model.value_input(rows)
    x = model.normalize(rows.features)
    torch.testing.assert_close(pooled[: model.width], x.mean(0))
    assert not torch.allclose(
        pooled[: model.width], torch.stack([x[:2].mean(0), x[2]]).mean(0)
    )
    assert model.value(rows).shape == ()
    torch.testing.assert_close(model.value(rows), model.critic(pooled).squeeze(-1))
    empty = replace(
        rows,
        features=rows.features[:0],
        centers=rows.centers[:0],
        allowed=rows.allowed[:0],
    )
    assert torch.isfinite(model.value(empty))


@pytest.mark.parametrize("choice", range(15))
def test_f_uses_same_target_mask_for_sampling_and_inference(choice):
    snapshot = replace(CITY, stations=(A, B, replace(C, inventory=10)))
    env = environment(
        ActionSpace.JOINT, lambda day, seed: build(day, seed, initial=snapshot)
    )
    env.reset()
    model = JointModel(LAYOUT)
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.zero_()
        model.actor[-1].bias[choice] = 100
    vector = model.predict(env.current)
    assert vector.tolist() == [choice, choice, choice if choice % 3 == 0 else 0, 0]
    raw = build(AT.date(), 1, initial=snapshot).observe()
    decision = model.decide(raw)
    assert decision == ActionSpace.JOINT.decode(env.current, vector)
    assert decision["A"].intervention.value == (choice % 3) * 50
    assert decision["A"].mileage is list(Mileage)[choice // 3]
    sample = _collect(env, model, torch.Generator().manual_seed(7))
    assert sample.actions[:2].tolist() == [choice, choice]
    assert sample.actions[2] % 3 == 0
    assert torch.isfinite(sample.old_log_probs).all()
    with torch.no_grad():
        current = (
            model.log_probs(sample.rows).gather(1, sample.actions[:, None]).squeeze(1)
        )
    torch.testing.assert_close(
        (current - sample.old_log_probs).exp(), torch.ones_like(current)
    )
    if choice == 7:
        assert sample.truck_work.requested_delivery == 4
        assert sample.truck_work.requested_pickup == 4
        assert sample.truck_work.completed_pickup == 0
