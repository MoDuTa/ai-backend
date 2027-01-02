"""대전 01시 정책 경계. 합성 입력과 초기 가중치의 순전파만 사용한다."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from test_tashu_operating_day import FIRST, FIXED, SPEC, limits, make
from test_truck_policy import state

from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    Mileage,
    PolicyDecision,
    TruckIntervention,
    Usage,
)
from ai_backend.rebalancing.contracts.decision import RangePlan
from ai_backend.rebalancing.contracts.independent import MileageView, SeparateDecision
from ai_backend.rebalancing.engine.citizens import OfferNetwork, ReturnOption
from ai_backend.rebalancing.engine.network import ReturnLimit
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.evaluation.independent_decisions import DecisionAudit
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.joint_policy import ActionSpace, IndependentPolicy
from ai_backend.rebalancing.observations import (
    E0A_COLUMNS,
    TRUCK_COLUMNS,
    SlotLayout,
    encode_mileage,
    encode_observation,
)
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.truck_inference import _RuleWithTruck

E = ActionSpace.MILEAGE
T = ActionSpace.TRUCK
MIN = timedelta(minutes=1)
LAYOUT = SlotLayout(("a",), ("c",))


def operating(stock=4, **changes):
    return replace(
        state(stock, **changes),
        region="daejeon",
        tashu_operating=True,
        dispatch_open=True,
    )


def truck(obs):
    return encode_observation(obs, state_width=57)


def mileage(obs):
    return encode_mileage(MileageView.from_input(obs), LAYOUT)


def at(obs, month, hour, minute=0):
    return replace(
        obs,
        snapshot=replace(
            obs.snapshot,
            at=obs.snapshot.at.replace(month=month, hour=hour, minute=minute),
        ),
    )


@pytest.mark.parametrize(
    "month,hour,minute,closed",
    [
        (11, 0, 0, False),
        (12, 0, 0, True),
        (1, 4, 50, True),
        (2, 4, 50, True),
        (2, 5, 0, False),
        (3, 0, 0, False),
        (12, 23, 50, False),
    ],
)
def test_rental_mask_uses_application_time_and_never_hides_returns(
    month, hour, minute, closed
):
    obs = at(operating(18), month, hour, minute)
    city = mileage(obs)
    assert city.width == len(E0A_COLUMNS) == 24
    assert E.masks(city).tolist() == [True, not closed, not closed, True, True]
    assert E.decode(city, [4])["a"].mileage is Mileage.RETURN_200
    assert E.masks(mileage(replace(obs, tashu_operating=False))).all()
    expected = Mileage.NONE if closed else Mileage.RENTAL_200
    assert ForecastMileage().decide(obs)["a"].mileage == expected
    assert _RuleWithTruck(lambda _: {}).evaluate(obs).offers["a"] == expected
    if closed:
        with pytest.raises(ValueError, match="선택"):
            E.decode(city, [1])
        with pytest.raises(ValueError, match="대여 중지"):
            IndependentPolicy(lambda _: {"a": Mileage.RENTAL_100}).evaluate(obs)
        assert (
            ForecastMileage().decide(at(operating(0), month, hour, minute))["a"].mileage
            == Mileage.RETURN_200
        )


@pytest.mark.parametrize(
    "stock,bounds,half,full,duplicate",
    [
        (1, (7, 7, 10), 7, 7, True),
        (10, (1, 3, 3), 3, 3, True),
        (2, (3, 6, 9), 4, 6, False),
        (5, (3, 6, 9), 6, 6, True),
        (9, (2, 4, 8), 6, 4, False),
        (1, (4, 6, 9), 4, 6, False),
    ],
)
@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_half_matches_fieldops_before_deducting_pending(
    region, stock, bounds, half, full, duplicate
):
    obs = replace(
        operating(stock),
        ranges={"a": InventoryRange(*bounds)},
        region=region,
        tashu_operating=region == "daejeon",
    )
    city = truck(obs)
    assert city.width == len(TRUCK_COLUMNS) == 57
    assert T.masks(city).tolist() == [True, not duplicate, True]
    targets = [
        policy_goals(PolicyDecision(obs, {"a": T.table[i]}))["a"].target for i in [1, 2]
    ]
    assert targets == [half, full]
    if duplicate:
        with pytest.raises(ValueError):
            T.decode(city, [1])
    if region == "daejeon" and abs(stock - bounds[1]) > 1:
        assert T.masks(truck(replace(obs, tashu_operating=False))).all()


@pytest.mark.parametrize(
    "variant,mode,reason",
    [
        (operating(7), "forced_zero", "at_target"),
        (operating(), "choice", "eligible"),
        (operating(0), "delegated", "empty"),
        (operating(40), "delegated", "emergency_pickup"),
        (operating(39), "choice", "eligible"),
        (operating(arrival_protected=True), "delegated", "protected_work"),
        (operating(in_progress=True), "delegated", "protected_work"),
        (operating(pending_pickup=1), "delegated", "protected_work"),
        (operating(next_eta=state().snapshot.at + MIN), "delegated", "protected_work"),
        (replace(operating(), dispatch_open=False), "delegated", "closed_dispatch"),
        (
            replace(operating(), dispatch_due=False, forecasts={}),
            "delegated",
            "between_rounds",
        ),
        (replace(operating(), rostered_trucks={"c": 0}), "delegated", "zero_roster"),
        (replace(operating(), rostered_trucks=None), "deferred", "missing_schedule"),
        (replace(operating(), ranges={}), "deferred", "missing_range"),
        (replace(operating(), forecasts={}), "deferred", "missing_forecast"),
        (operating(pending_delivery=None), "deferred", "missing_work"),
        (operating(None), "deferred", "missing_inventory"),
        (operating(capacity=0), "deferred", "missing_capacity"),
        (operating(operating=False), "excluded", "closed"),
    ],
)
def test_mask_decode_and_first_reason(variant, mode, reason):
    city = truck(variant)
    assert city.truck_status == ((mode, reason),)
    assert (T.masks(city).sum() > 1) == (mode == "choice")
    result = T.decode(city, [0])
    assert bool(result) == (mode in ("forced_zero", "choice"))
    if result:
        assert result["a"].intervention == TruckIntervention.NONE
    assert E.masks(mileage(variant)).sum() == (
        1 if reason in ("missing_inventory", "missing_capacity", "closed") else 5
    )


@pytest.mark.parametrize(
    "center,mode",
    [
        (CenterState("c"), "deferred"),
        (CenterState("c", 0, 0, 0, 0), "delegated"),
        (CenterState("c", 2, 30, 0, 0), "choice"),
        (
            CenterState("c", 2, 0, 0, 30, operations_at=state().snapshot.at - MIN),
            "deferred",
        ),
        (
            CenterState("c", 2, 0, 0, 30, operations_at=state().snapshot.at - 10 * MIN),
            "deferred",
        ),
    ],
)
def test_unavailable_zero_and_fully_loaded_are_distinct(center, mode):
    obs = operating()
    city = truck(replace(obs, snapshot=replace(obs.snapshot, centers=(center,))))
    assert city.truck_status[0][0] == mode
    if mode == "deferred":
        assert not city.active.any()


@pytest.mark.parametrize(
    "capacity,projected,month,hour,missing,expected",
    [
        (10, -1, 3, 0, None, Mileage.RETURN_200),
        (10, 0, 3, 0, None, Mileage.RETURN_200),
        (10, 1.99, 3, 0, None, Mileage.RETURN_100),
        (10, 2, 3, 0, None, Mileage.NONE),
        (10, 8, 3, 0, None, Mileage.NONE),
        (10, 8.01, 3, 0, None, Mileage.RENTAL_100),
        (10, 10, 3, 0, None, Mileage.RENTAL_200),
        (1, 1, 3, 0, None, Mileage.RENTAL_200),
        (2, 1, 3, 0, None, Mileage.RETURN_100),
        (3, 1.5, 3, 0, None, Mileage.RETURN_100),
        (3, 2, 3, 0, None, Mileage.RENTAL_100),
        (10, 10, 12, 0, None, Mileage.NONE),
        (10, 9, 2, 4, None, Mileage.NONE),
        (10, 10, 2, 5, None, Mileage.RENTAL_200),
        (10, 1, 1, 4, None, Mileage.RETURN_100),
        (10, 0, 1, 4, None, Mileage.RETURN_200),
        (10, 0, 3, 0, "ranges", None),
        (10, 10, 3, 0, "projections", None),
    ],
)
def test_tashu_c1_matches_p11_a(capacity, projected, month, hour, missing, expected):
    from ai_backend.rebalancing.contracts.decision import InventoryProjection
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.truck_partner import rule_name

    obs = at(operating(), month, hour)
    station = replace(obs.snapshot.stations[0], capacity=capacity)
    obs = replace(
        obs,
        snapshot=replace(obs.snapshot, stations=(station,)),
        ranges={"a": InventoryRange(0, 1, capacity)},
        projections={"a": InventoryProjection(projected, 0, 20)},
    )
    if missing:
        obs = replace(obs, **{missing: {}})
    env = RebalancingEnv(
        [FIRST.date()],
        LAYOUT,
        lambda *_: None,
        space=T,
        state_width=57,
        experiment=Experiment(lead_minutes=2),
        mileage_rule="C1",
    )
    assert env.mileage_rule == rule_name({"policy": "C"}) == "C1"
    offers = {} if expected is None else {"a": expected}
    for policy in (env._rule, ForecastMileage()):
        assert {k: a.mileage for k, a in policy.decide(obs).items()} == offers
    assert _RuleWithTruck(lambda _: {}).evaluate(obs).offers == offers
    assert (
        _RuleWithTruck(lambda _: {}, unpaid=True)
        .evaluate(obs)
        .offers.get("a", Mileage.NONE)
        == Mileage.NONE
    )


def test_conflict_is_visible_only_on_recalculation_and_valid_range():
    obs = operating()
    start = obs.snapshot.at
    plan = RangePlan(start, start + 120 * MIN, 120, 4)
    obs = replace(obs, range_plans={"a": plan})
    flag = TRUCK_COLUMNS.index("imbalance_flag")
    assert truck(obs).joined()[0, flag] == 1
    reused = replace(obs, snapshot=replace(obs.snapshot, at=start + 10 * MIN))
    assert truck(reused).joined()[0, flag] == 0
    expired = replace(obs, snapshot=replace(obs.snapshot, at=start + 120 * MIN))
    assert not truck(expired).active.any()
    assert mileage(expired).active.all()
    assert not truck(replace(obs, ranges={})).active.any()
    assert truck(replace(reused, tashu_operating=False)).joined()[0, flag] == 1


def test_actor_critic_and_decision_order_are_independent():
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import MileageModel, TruckModel

    base = operating()
    s = base.snapshot.stations[0]
    truck_input = replace(
        base,
        dispatch_open=False,
        rostered_trucks={"c": 0},
        forecasts={},
        projections={},
        ranges={},
        snapshot=replace(
            base.snapshot,
            stations=(
                replace(
                    s,
                    arrival_protected=True,
                    pending_pickup=3,
                    next_eta=base.snapshot.at + MIN,
                ),
            ),
            centers=(CenterState("c"),),
        ),
    )
    payment_input = replace(
        base,
        mileage_averages=base.forecasts,
        snapshot=replace(
            base.snapshot, stations=(replace(s, recent_10m=Usage(400, 100)),)
        ),
        offer_network=OfferNetwork(
            {"a": (ReturnOption.from_meters("b", 42),)}, ReturnLimit.UNLIMITED
        ),
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        pay = MileageModel(LAYOUT, state_width=24).eval()
        drive = TruckModel(LAYOUT, state_width=57).eval()
        for model, encode, changed in [
            (pay, mileage, truck_input),
            (drive, truck, payment_input),
        ]:
            a, b = encode(base), encode(changed)
            np.testing.assert_array_equal(a.joined(), b.joined())
            rows, other = model.active_rows(a), model.active_rows(b)
            assert torch.equal(rows.allowed, other.allowed)
            assert torch.equal(model.log_probs(rows), model.log_probs(other))
            assert torch.equal(model.value_input(rows), model.value_input(other))
            assert torch.equal(model.value(rows), model.value(other))
            np.testing.assert_array_equal(model.predict(a), model.predict(b))
        assert not np.array_equal(
            mileage(base).joined(), mileage(payment_input).joined()
        )
        assert not np.array_equal(truck(base).joined(), truck(truck_input).joined())
        calls = []

        def offers(view):
            assert not hasattr(view, "forecasts") and not hasattr(view, "budget")
            assert not hasattr(view.stations[0], "pending_delivery")
            calls.append("E")
            return pay.offers(view)

        def route(view):
            assert view.offer_network is None and not hasattr(view, "budget")
            assert view.mileage_averages is None
            calls.append("T")
            return drive.interventions(view)

        policy = IndependentPolicy(offers, route)
        combined = policy.evaluate(payment_input)
        assert replace(policy, truck_first=True).evaluate(payment_input) == combined
        assert calls == ["E", "T", "T", "E"]
        assert (
            combined.interventions
            == _RuleWithTruck(route).evaluate(base).interventions
            == _RuleWithTruck(route, True).evaluate(base).interventions
        )
        assert policy.evaluate(truck_input).offers == policy.evaluate(base).offers
        assert (
            policy.evaluate(payment_input).interventions
            == policy.evaluate(base).interventions
        )


def test_winter_logits_are_masked_before_sampling_and_greedy_choice():
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import MileageModel

    obs = at(operating(0), 1, 4, 50)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = MileageModel(LAYOUT, state_width=24).eval()
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.copy_(torch.tensor([0.0, 9.0, 10.0, 1.0, 3.0]))
        city = mileage(obs)
        rows = model.active_rows(city)
        logs = model.log_probs(rows)
        assert torch.isneginf(logs[0, 1:3]).all()
        sampled = torch.multinomial(
            logs.exp(),
            128,
            replacement=True,
            generator=torch.Generator().manual_seed(42),
        )
        assert set(sampled.flatten().tolist()) <= {0, 3, 4}
        assert model.offers(MileageView.from_input(obs)) == {"a": Mileage.RETURN_200}
        assert model.offers(MileageView.from_input(at(obs, 1, 5))) == {
            "a": Mileage.RENTAL_200
        }


def test_loss_selects_only_free_actions_without_updating_weights():
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.mileage_model import TruckModel
    from ai_backend.rebalancing.mileage_training import _normalization, _selection_masks

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = TruckModel(LAYOUT, state_width=57).eval()
        steps = []
        for obs in (
            operating(7),
            operating(0),
            replace(operating(), forecasts={}),
            operating(4),
        ):
            city = truck(obs)
            rows = model.active_rows(city)
            logs = model.log_probs(rows)
            steps.append(
                SimpleNamespace(
                    rows=rows,
                    actions=torch.zeros(len(logs), dtype=torch.long),
                    old_log_probs=logs[:, 0],
                    old_distribution=logs,
                    layout=LAYOUT,
                    active_slots=np.flatnonzero(city.active),
                    normalization=_normalization(model),
                )
            )
        masks = _selection_masks(model, steps)
        assert [m.tolist() for m in masks] == [[False], [False], [], [True]]


def test_gym_rejects_banned_actions_before_transition():
    from ai_backend.rebalancing.gym_env import RebalancingEnv

    start = FIRST.replace(month=1)

    def factory(day, seed):
        return routed_engine(
            make(at=start),
            FIXED,
            experiment=Experiment(lead_minutes=2),
            operating_day=SPEC,
            mileage_limits=limits(start),
        )[0]

    env = RebalancingEnv(
        [start.date()],
        SlotLayout(("A", "B"), ("ST1220",)),
        factory,
        space=E,
        state_width=24,
        experiment=Experiment(lead_minutes=2),
        max_steps=4,
    )
    env.reset(seed=42)
    env.step(np.array([0, 0]))
    assert (
        env.action_masks().reshape(2, 5).tolist()
        == [[True, False, False, True, True]] * 2
    )
    before = env.current
    with pytest.raises(ValueError, match="선택"):
        env.step(np.array([2, 0]))
    assert env.current is before
    assert env.step(np.array([4, 0]))[-1]["blocked_actions"] == 0


@pytest.mark.parametrize("name", ["T0", "T", "T+E0-A"])
def test_record_distinguishes_deferred_delegated_forced_and_voluntary_zero(name):
    obs = operating()
    first = obs.snapshot.stations[0]
    keys = ("zero", "forced", "empty", "unknown", "half", "missing")
    stations = tuple(
        replace(first, station_no=k, inventory=v)
        for k, v in zip(keys, [4, 7, 0, None, 4, 4], strict=True)
    )
    obs = replace(
        obs,
        snapshot=replace(obs.snapshot, stations=stations),
        range_status={},
        range_plans={},
        forecasts=dict.fromkeys(keys, obs.forecasts["a"]),
        projections=dict.fromkeys(keys, obs.projections["a"]),
        ranges=dict.fromkeys(keys, obs.ranges["a"]),
    )
    separate = SeparateDecision(
        {"forced": Mileage.NONE},
        {
            "zero": TruckIntervention.NONE,
            "forced": TruckIntervention.NONE,
            "half": TruckIntervention.HALF,
        },
    )
    audit = DecisionAudit(name)
    row = audit.record(
        SimpleNamespace(
            decision=PolicyDecision(obs, separate.actions()), independent=separate
        )
    )
    assert row["cutoff"] == obs.snapshot.observation_cutoff.isoformat()
    assert [(r["T"]["status"], r["T"]["action"]) for r in row["stations"].values()] == [
        ("voluntary_zero", 0),
        ("forced_zero", 0),
        ("delegated", None),
        ("deferred", None),
        ("intervention", 50),
        ("deferred", None),
    ]
    assert audit.summary()["components"]["T"]["counts"]["deferred"] == 2
    if name == "T+E0-A":
        assert row["stations"]["zero"]["E0-A"]["status"] == "deferred"
        assert row["stations"]["forced"]["E0-A"]["status"] == "no_offer"
    elif name == "T0":
        assert set(audit.summary()["components"]) == {"T"}


def test_versioned_policy_signatures_leave_old_masks_untouched():
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.version import execution_version

    identity = load_registered_split("daejeon", "v002").identity()
    for kind, old, new in [
        ("E0-A", "independent-station-only-v2", "tashu-mileage-calendar-v1"),
        ("T", "truck-dispatch-v2", "tashu-truck-dispatch-v2"),
    ]:
        args = ("daejeon", "development", "average", kind)
        assert execution_version(*args)["mask_version"] == old
        assert execution_version(*args, split=identity)["mask_version"] == new

    model = "model-c:model-" + "a" * 64
    for kind in ("T", "E0-A"):
        args = ("daejeon", "development", model, kind)
        assert execution_version(*args, truck_comparison=True)["policy"] == kind
        with pytest.raises(ValueError, match="과거 평균 B v2"):
            execution_version(*args, split=identity, truck_comparison=True)


def test_r1_gym_and_timeline_agree_on_forced_and_selected_zero():
    import json
    from io import StringIO

    from ai_backend.rebalancing.evaluation.recording import Recorder
    from ai_backend.rebalancing.gym_env import RebalancingEnv

    raw = make(stock=(5, 4))
    config = Experiment(lead_minutes=2)

    def engine(name, **extra):
        return routed_engine(
            raw,
            FIXED,
            experiment=config,
            operating_day=replace(SPEC, policy=name),
            mileage_limits=limits(FIRST),
            **extra,
        )

    def route(obs):
        return {key: a.intervention for key, a in T.decode(truck(obs), [0, 0]).items()}

    sim, fleet = engine(
        "T+E0-A",
        independent_policy=IndependentPolicy(
            lambda view: {
                s.station_no: Mileage.NONE
                for s in view.stations
                if s.inventory is not None
            },
            route,
        ),
    )
    stream = StringIO()
    recorder = Recorder(stream, fleet.fleet_plan.prepare(raw), fleet)
    audit = DecisionAudit("T+E0-A")
    env = RebalancingEnv(
        [FIRST.date()],
        SlotLayout(("A", "B"), ("ST1220",)),
        lambda day, seed: engine("T")[0],
        space=T,
        state_width=57,
        experiment=config,
        max_steps=39,
    )
    env.reset(seed=42)
    for i in range(38):
        result = sim.step()
        recorder(result, policy_decisions=audit.record(result.plan))
        info = env.step(np.array([0, 0]))[-1]
        if i == 0:
            assert info["truck_delegated"] == 2
    lines = stream.getvalue().splitlines()
    first_shift = json.loads(lines[-2])["policy_decisions"]["stations"]["A"]["T"]
    assert first_shift["status"] == "delegated" and first_shift["action"] is None
    assert first_shift["working"] == 0 and first_shift["rostered"] == 4
    decision = json.loads(lines[-1])["policy_decisions"]
    assert decision["at"] == (FIRST + 370 * MIN).isoformat()
    assert decision["cutoff"] == (FIRST + 368 * MIN).isoformat()
    assert [decision["stations"][k]["T"]["status"] for k in "AB"] == [
        "forced_zero",
        "voluntary_zero",
    ]
    assert (
        info["truck_forced"]
        == info["truck_choices"]
        == info["truck_voluntary_zero"]
        == 1
    )
    assert info["truck_deferred"] == info["truck_delegated"] == 0
