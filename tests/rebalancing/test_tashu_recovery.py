"""01시 운영일 통계와 형식 3 재생. 임시 합성 입력만 사용하며 학습하지 않는다."""

import json
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from test_daejeon_operating_inputs import publish
from test_tashu_operating_day import FIRST, SPEC, ZERO, limits, make, ride

from ai_backend.rebalancing.adapters import daejeon_average
from ai_backend.rebalancing.adapters.daejeon_average import AVERAGE_VERSION
from ai_backend.rebalancing.date_split import load_registered_split
from ai_backend.rebalancing.date_split_sharing import publish_date_split
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.engine.mileage import TRAINING_BUDGET_MODE, TrainingLimits
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.routing_settings import TASHU_DISPATCH

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
from ai_backend.rebalancing.gym_env import RebalancingEnv
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.mileage_model import MileageModel, TruckModel
from ai_backend.rebalancing.mileage_training import (
    PPOSettings,
    _advantages,
    _calibrate,
    _collect,
    _epoch_order,
)
from ai_backend.rebalancing.normalization_cache import NormalizationCache, _identity
from ai_backend.rebalancing.observations import SlotLayout
from ai_backend.rebalancing.policy_checkpoints import (
    CheckpointRun,
    load_recorded_policy,
)
from ai_backend.rebalancing.regions import (
    TASHU_DEPOT,
    TASHU_GATE,
    TASHU_INPUT_VERSION,
    get_region,
)
from ai_backend.rebalancing.version import check_checkpoint

MIN = timedelta(minutes=1)
LAYOUT = SlotLayout(("A", "B"), (TASHU_DEPOT,))
SETTINGS = PPOSettings()
DAYS = (FIRST.date(), FIRST.date() + timedelta(days=1))


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(tmp_path / "runs"))
    publish_date_split(tmp_path, load_registered_split("daejeon", "v002"))
    publish(tmp_path, DAYS[0])

    def rows(*args):
        return (
            (station, weekday, slot, ZERO)
            for station in LAYOUT.station_ids
            for weekday in range(1, 8)
            for slot in range(144)
        )

    # 월별 게시 근거·마감은 실제 어댑터로 검사하고 두 합성 지점의 수요만 고정한다.
    monkeypatch.setattr(daejeon_average, "_operating_rows", rows)
    old = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(old)


def build(day, seed, *, truck, walk=False):
    start = FIRST + timedelta(days=(day - FIRST.date()).days)
    trips = [ride(str(i), start + 80 * MIN) for i in range(5)]
    trips.append(
        replace(
            ride("paid", start + 120 * MIN, start + 145 * MIN),
            origin="B",
            destination="A",
        )
    )
    if walk:
        trips.append(ride("retry", start + 99 * MIN, start + 119 * MIN))
    x, y = TASHU_GATE
    data = replace(
        make(at=start, trips=tuple(trips)),
        locations={"A": (x + 0.03, y), "B": (x + 0.031 if walk else x - 0.03, y)},
    )
    a, b = data.initial.stations
    data = replace(
        data, initial=replace(data.initial, stations=(a, replace(b, capacity=8)))
    )
    forecast = daejeon_average.OperatingAverage(Path.cwd(), day)
    cap = (
        limits(start, daily=False)
        if truck
        else TrainingLimits(region="daejeon", month="2026-05")
    )
    return routed_engine(
        data,
        forecast,
        experiment=Experiment(lead_minutes=2),
        operating_day=SPEC,
        mileage_seed=seed,
        mileage_limits=cap,
        response=CitizenResponse(region="daejeon", seed=seed),
    )[0]


def setup_run(tmp_path, truck=False, *, resume=False, walk=False):
    split = load_registered_split("daejeon", "v002")
    area = get_region("daejeon")
    evidence = {
        "region": area.id,
        "input_sha256": "d" * 64,
        "preflight_sha256": "c" * 64,
    }
    if truck:
        evidence["plans"] = {m: h for m, _, h in limits(FIRST, daily=False).schedule}
    else:
        evidence["budget_mode"] = TRAINING_BUDGET_MODE
    run = CheckpointRun(
        "sample",
        TASHU_INPUT_VERSION,
        AVERAGE_VERSION,
        area.mapping_version,
        area.id,
        date_split=split,
        drive=tmp_path,
        independent=evidence,
        dispatch=TASHU_DISPATCH,
    )
    env = RebalancingEnv(
        DAYS,
        LAYOUT,
        lambda day, seed: build(day, seed, truck=truck, walk=walk),
        experiment=Experiment(lead_minutes=2),
        space=ActionSpace.TRUCK if truck else ActionSpace.MILEAGE,
        state_width=57 if truck else 24,
    )
    spec = run.prepare(env, SETTINGS, 42, resume)
    model = (TruckModel if truck else MileageModel)(LAYOUT, state_width=env.state_width)
    return run, env, spec, model


@pytest.mark.parametrize("truck", [False, True])
def test_calibration_freeze_cache_and_coverage(tmp_path, truck, monkeypatch):
    _, env, spec, model = setup_run(tmp_path, truck)
    cache = NormalizationCache(tmp_path / "local", None, "a" * 64, False, True, None)

    step = env.step
    rewards = []

    def trace(action):
        result = step(action)
        rewards.append(result[1])
        return result

    monkeypatch.setattr(env, "step", trace)

    def calculate():
        rewards.clear()
        _calibrate(env, model, 42, spec=spec)
        assert len(rewards) == 144 * len(DAYS)
        assert model.reward_scale.item() == pytest.approx(
            max(1.0, np.sqrt(np.mean(np.square(rewards))))
        )

    cache.prepare(model, spec, calculate)
    expected = {k: v.clone() for k, v in model.normalization_buffers().items()}
    assert expected["reward_scale"] >= 1
    if not truck:
        assert not expected["valid_count"][19:].any()
        assert expected["valid_count"][18] and expected["valid_count"][4]
        record = json.loads(next(cache.local.rglob("*.json")).read_text())
        assert len(record["optional_missing"]) == 5
    env.reset(seed=42)
    env.step(np.array([0, 0]))
    city = env.current
    decision = model.predict(city)
    features = model.normalize(model.active_rows(city).features)
    for use_cache in (True, False):
        model.valid_count.zero_()
        if use_cache:
            cache.prepare(model, spec, lambda: pytest.fail("cache miss"))
        else:
            calculate()
        for k, v in model.normalization_buffers().items():
            assert torch.equal(v, expected[k])
        np.testing.assert_array_equal(model.predict(city), decision)
        assert torch.equal(model.normalize(model.active_rows(city).features), features)
    for field, index, value in [
        ("valid_count", 18 if not truck else 56, 0),
        ("mean", 0, float("inf")),
        ("scale", 0, 0),
    ]:
        buf = getattr(model, field)
        buf[index] = value
        with pytest.raises(ValueError):
            model.check_training_coverage(tashu=True)
        buf.copy_(expected[field])
    bad = dict(spec, inputs={**spec["inputs"], "days": {"2026-05-31": {}}})
    with pytest.raises(ValueError, match="학습"):
        _identity(bad)
    with pytest.raises(ValueError):
        _calibrate(env, model, 42, spec=bad)


def synthetic_update(steps, width):
    from ai_backend.rebalancing.engine import RewardTerms
    from ai_backend.rebalancing.fieldops.workload import TruckWork
    from ai_backend.rebalancing.mileage_training import Update
    from ai_backend.rebalancing.ppo_objective import AdvantageStats

    # 복원용 형식만 구성한다. 실제 학습 측정값으로 사용하지 않는다.
    return Update(
        steps=steps,
        actions=(steps,) + (0,) * (width - 1),
        seoul=RewardTerms(),
        policy_loss=0.0,
        value_loss=0.0,
        clip_fraction=0.0,
        joint_log_ratio_min=0.0,
        joint_log_ratio_max=0.0,
        truck_work=TruckWork(),
        forced_actions=0,
        effective_clip_fraction=0.0,
        entropy=None,
        advantages=AdvantageStats(0, None, None, None, None, None),
        policy_epochs=(),
        terminated=steps // 144,
        truncated=0,
    )


def make_state(model, *, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS.learning_rate)
    # 미리 지정한 모멘트만 주입한다. 모델을 역전파하거나 최적화하지 않는다.
    for param in model.parameters():
        optimizer.state[param].update(
            step=torch.tensor(2.0),
            exp_avg=torch.full_like(param, 0.1),
            exp_avg_sq=torch.full_like(param, 0.25),
        )
    return optimizer, torch.Generator().manual_seed(seed)


def next_delta(optimizer):
    # 고정 합성 기울기에 대한 다음 Adam 갱신량. 파라미터와 옵티마이저를 수정하지 않는다.
    group = optimizer.param_groups[0]
    b1, b2 = group["betas"]
    for p in group["params"]:
        state = optimizer.state[p]
        step = state["step"].item() + 1
        first = (state["exp_avg"] * b1 + (1 - b1) * 0.3) / (1 - b1**step)
        second = (state["exp_avg_sq"] * b2 + (1 - b2) * 0.09) / (1 - b2**step)
        yield -group["lr"] * first / (second.sqrt() + group["eps"])


def save_sample(tmp_path, truck, n, *, walk=False):
    run, env, spec, model = setup_run(tmp_path, truck, walk=walk)
    _calibrate(env, model, 42, spec=spec)
    env.reset(seed=42)
    opt, rng = make_state(model, seed=42)
    prefix = []
    for i in range(n):
        action = np.zeros(2, dtype=np.uint8)
        if not truck and i == 12:
            action[:] = [4, 2]
        env.step(action)
        if n < 144:
            prefix.append(action)
    run.save(spec, env, model, opt, rng, prefix, [synthetic_update(n, env.space.width)])
    return run, env, spec, model, opt, rng


@pytest.mark.parametrize("truck,n", [(False, 13), (True, 37)])
def test_resume_operating_day_from_develop(tmp_path, monkeypatch, truck, n):
    from ai_backend.rebalancing import policy_checkpoints
    from ai_backend.rebalancing.resume_compatibility import normalize_resume_code

    # 저장 단계만 #177(e5c6abd3)의 지문을 사용한다. 복원은 실제 통합 코드를 읽는다.
    def develop_hash(*, training_only=False):
        if training_only:
            return "ead81cf23e4d2a6a67132010e70a2340eee64e7b10495b362455f52b3c97fd79"
        return "37b9cbfec90c8cdaf972453c62f05c926378ad73ec29e3fe2dbad9810f2e7b83"

    with monkeypatch.context() as saving:
        saving.setattr(policy_checkpoints, "_code_hash", develop_hash)
        _, reference, previous, model, _, rng = save_sample(tmp_path, truck, n)
    run, restored, current, copy = setup_run(tmp_path, truck, resume=True)
    opt = torch.optim.Adam(copy.parameters(), lr=SETTINGS.learning_rate)
    stream = torch.Generator().manual_seed(99)
    actions, updates = run.restore(current, restored, copy, opt, stream, n + 4)
    assert len(actions) == updates[0]["steps"] == n
    assert restored.date_schedule() == reference.date_schedule()
    assert torch.equal(stream.get_state(), rng.get_state())
    for _ in range(4):
        a = _collect(reference, model, rng)
        b = _collect(restored, copy, stream)
        assert torch.equal(a.actions, b.actions)
        assert (a.reward, a.value) == (b.reward, b.value)
        assert restored.replay_proof() == reference.replay_proof()

    # 자정판은 같은 열 수와 설정을 제시해도 01시 운영일로 승격할 수 없다.
    midnight = "dddda91b967e4fd38ba6105b35a29c6e7cf8deddcc4fd00f92c268a6bc6e46b9"
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code(dict(previous, training_sha256=midnight), current)
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code(previous.copy(), dict(current, training_sha256=midnight))
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code(
            previous.copy(),
            dict(
                current, date_split=load_registered_split("daejeon", "v001").identity()
            ),
        )


@pytest.mark.parametrize("truck,n", [(False, 13), (True, 13), (True, 37), (False, 144)])
def test_same_next_observation_action_update_and_spending(tmp_path, truck, n):
    run, env, _, model, opt, rng = save_sample(tmp_path, truck, n)
    loaded, manifest = load_recorded_policy(run.run_id, region="daejeon")
    from ai_backend.ui.rl_runs import read_latest

    saved = read_latest(get_region("daejeon").run_path(run.run_id), region="daejeon")
    request = saved.request(n + 4, device="cpu")
    assert (
        request.completed == n
        and request.days == DAYS
        and request.split_version == "v002"
    )
    assert request.dispatch == TASHU_DISPATCH and request.policy == (
        "T" if truck else "E0-A"
    )
    assert manifest["schema"] == 3
    assert manifest["spec"]["execution"]["normalization_version"] == "tashu-valid-v1"
    _, other, _, copy = setup_run(tmp_path, truck, resume=True)
    second = torch.optim.Adam(copy.parameters(), lr=SETTINGS.learning_rate)
    stream = torch.Generator().manual_seed(98)
    current = run.prepare(other, SETTINGS, 42, True)
    prefix, reports = run.restore(current, other, copy, second, stream, n + 4)
    assert len(prefix) == n % 144 and reports[0]["steps"] == n
    if n == 144:
        env.reset()
    if n == 13:
        assert "paid" in env._engine.mileage_state.pending
    if n == 37:
        assert env.dispatch_history.records
        assert env._engine._vehicles.pending_visits()
    assert env.date_schedule() == other.date_schedule()
    for a, b in zip(next_delta(opt), next_delta(second), strict=True):
        assert torch.equal(a, b)
    for name, expected in model.state_dict().items():
        assert torch.equal(copy.state_dict()[name], expected)
        assert torch.equal(loaded.state_dict()[name], expected)
    rows = [[], []]
    for i in range(4):
        np.testing.assert_array_equal(env.current.joined(), other.current.joined())
        np.testing.assert_array_equal(env.action_masks(), other.action_masks())
        np.testing.assert_array_equal(
            loaded.predict(env.current), copy.predict(other.current)
        )
        rows[0].append(_collect(env, model, rng, None))
        rows[1].append(_collect(other, copy, stream, None))
        a, b = rows[0][-1], rows[1][-1]
        assert (
            torch.equal(a.actions, b.actions)
            and a.reward == b.reward
            and a.value == b.value
        )
        assert env._engine.mileage_state == other._engine.mileage_state
        assert env._engine.budget == other._engine.budget
        assert env.replay_proof() == other.replay_proof()
    if n == 13:
        assert sum(
            v
            for (key, _), (_, v) in env._engine.mileage_state.paid.items()
            if key == "paid"
        ) == (300 if truck else 200)
    assert _epoch_order([1] * 4, rng, False) == _epoch_order([1] * 4, stream, False)
    assert torch.equal(rng.get_state(), stream.get_state())
    results = [
        _advantages(batch, 0.5, SETTINGS, torch.ones(4, dtype=torch.bool))
        for batch in rows
    ]
    assert all(
        torch.equal(a, b) for a, b in zip(results[0][:2], results[1][:2], strict=True)
    )


def test_monthly_capacity_plan_and_snapshot_checks():
    from ai_backend.rebalancing.engine.operating import training_basis
    from ai_backend.rebalancing.evaluation.calibrate import basis

    def signature(day, digest):
        return {
            "routes": {"schedule": {"roster": "TRK-01"}},
            "operating_day": {"start": day + "T01:00:00+09:00", "conflict": "I00"},
            "operating_basis_sha256": digest,
            "capacity_evidence": {
                "month": day[:7],
                "plan": "a" * 64,
                "snapshot": "c" * 64,
                "stations": digest,
            },
        }

    a = signature("2026-01-02", "1" * 64)
    b = signature("2026-08-01", "2" * 64)
    days = {"2026-01-02": a, "2026-08-01": b}
    assert training_basis(days) == ("TRK-01", "I00", "a" * 64)
    assert basis(a) == basis(b)
    with pytest.raises(ValueError, match="같은 월"):
        training_basis({**days, "2026-01-03": signature("2026-01-03", "2" * 64)})
    b["capacity_evidence"]["plan"] = "b" * 64
    with pytest.raises(ValueError, match="혼합"):
        training_basis(days)
    assert basis(a) != basis(b)


def test_mixed_schema_and_dispatch_rejected(tmp_path):
    _, _, spec, _ = setup_run(tmp_path, True)
    for invalid in [
        dict(spec, mileage_partner={"policy": "E0-A"}),
        dict(spec, dispatch=dict(spec["dispatch"], routing_preset="R02")),
        dict(spec, independent=dict(spec["independent"], plans={})),
        dict(
            spec, policy=dict(spec["policy"], columns=spec["policy"]["columns"][::-1])
        ),
        dict(spec, predictor_version="other"),
        dict(spec, input_version=get_region("daejeon").input_version),
    ]:
        with pytest.raises(ValueError):
            check_checkpoint({"schema": 3, "spec": invalid}, "daejeon")
    with pytest.raises(ValueError):
        check_checkpoint({"schema": 2, "spec": spec}, "daejeon")


def test_replay_detects_invisible_ledger_drift(tmp_path):
    run, _, spec, model, opt, rng = save_sample(tmp_path, False, 13)
    root = get_region("daejeon").run_path(run.run_id) / "step-000000013"
    path = root / "manifest.json"
    record = json.loads(path.read_text(encoding="utf8"))
    record["replay_proof"]["ledger"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf8")
    (root / "COMPLETE").write_text(sha256(path.read_bytes()).hexdigest())
    _, other, _, _ = setup_run(tmp_path, False, resume=True)
    with pytest.raises(ValueError, match="원장"):
        run.restore(spec, other, model, opt, rng, 14)


def test_replay_with_active_walk(tmp_path, monkeypatch):
    monkeypatch.setattr(CitizenResponse, "draw", lambda *args, **kwargs: 0.0)
    run, env, spec, model, opt, rng = save_sample(tmp_path, False, 10, walk=True)
    _, other, _, _ = setup_run(tmp_path, resume=True, walk=True)
    assert env._engine.walk_opening.rentals and env._engine.pending_choices
    run.restore(spec, other, model, opt, rng, 11)
    assert other._engine.walk_opening == env._engine.walk_opening
    for sim in (env, other):
        sim.step(np.zeros(2, dtype=int))
    assert env.replay_proof() == other.replay_proof()


def test_month_end_key_without_early_forecast(tmp_path):
    p = daejeon_average.OperatingAverage(tmp_path, DAYS[0].replace(day=31))
    original = p.training_profiles_sha256()
    receipt = (
        tmp_path
        / "regions/daejeon/processed/bike/features/rental_profile_b_v2/manifest.json"
    )
    data = json.loads(receipt.read_text())
    data["outputs"]["2026-06"]["sha256"] = "9" * 64
    receipt.write_text(json.dumps(data))
    assert p.training_profiles_sha256() != original
    assert not p.evidence and not p.decisions


@pytest.mark.parametrize("truck", [False, True])
def test_validation_step_checks_policy_file(tmp_path, truck):
    from ai_backend.ui.rl_runs import read_step

    run, *_ = save_sample(tmp_path, truck, 1)
    folder = get_region(run.region).run_path(run.run_id)
    model = read_step(folder, 1, region=run.region, verify_policy=True)
    assert model.policy == ("T" if truck else "E0-A")
    policy = folder / "step-000000001" / "policy.pt"
    policy.write_bytes(policy.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="체크섬 불일치: policy.pt"):
        read_step(folder, 1, region=run.region, verify_policy=True)


def test_resume_conditions_and_evaluation_hash(tmp_path):
    run, _, spec, model, opt, rng = save_sample(tmp_path, False, 13)
    _, other, _, _ = setup_run(tmp_path, resume=True)
    for mismatch in [
        dict(spec, training_sha256="f" * 64),
        dict(spec, dispatch=dict(spec["dispatch"], ortools_version="old")),
        dict(spec, seed=41),
        dict(spec, policy=dict(spec["policy"], station_ids=["B", "A"])),
    ]:
        with pytest.raises(ValueError, match="재개"):
            run.restore(mismatch, other, model, opt, rng, 14)
    changed = dict(spec, code_sha256="a" * 64)
    run.restore(changed, other, model, opt, rng, 14)
    assert _identity(changed) != _identity(spec)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("truck", [False, True])
def test_v001_resume_guards(tmp_path, monkeypatch, region, truck):
    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.independent_run import IndependentDays

    drive = tmp_path / "v001"
    drive.mkdir()
    request = fixture_inputs(monkeypatch, drive, region)
    area = get_region(region)
    inputs = area.inputs()
    day = request.days[0]
    evidence = {
        "region": region,
        "input_sha256": "d" * 64,
        "preflight_sha256": "c" * 64,
    }
    if not truck:
        evidence["budget_mode"] = TRAINING_BUDGET_MODE
    run = CheckpointRun(
        "v001-check",
        area.input_version,
        inputs.average_version,
        area.mapping_version,
        region,
        date_split=load_registered_split(region, "v001"),
        drive=drive,
        independent=evidence,
    )
    with DayCache(request.days) as store:
        prepared = IndependentDays(
            drive,
            area,
            request.days,
            request.purpose,
            store,
            request.experiment,
            training=not truck,
        )
        prepared.add(
            day,
            inputs.load_day(drive, day, area.directory("cache")),
            inputs.load_average(drive, day),
        )

        def setup():
            env = RebalancingEnv(
                request.days,
                store.layout,
                prepared.engine,
                space=ActionSpace.TRUCK if truck else ActionSpace.MILEAGE,
                state_width=57 if truck else 24,
                holidays=prepared.holidays,
                experiment=request.experiment,
            )
            model = (TruckModel if truck else MileageModel)(
                store.layout, state_width=env.state_width
            )
            return env, model

        env, model = setup()
        spec = run.prepare(env, SETTINGS, 42, False)
        env.reset(seed=42)
        action = np.zeros(len(store.layout.station_ids), dtype=np.uint8)
        assert not env.step(action)[-1]["blocked_actions"]
        opt, rng = make_state(model, seed=42)
        run.save(
            spec, env, model, opt, rng, [action], [synthetic_update(1, env.space.width)]
        )

        other, restored = setup()
        current = run.prepare(other, SETTINGS, 42, True)
        optimizer = torch.optim.Adam(restored.parameters())
        stream = torch.Generator().manual_seed(55)

        def restore(target):
            return run.restore(target, other, restored, optimizer, stream, 2)

        changes = {
            "training_sha256": "f" * 64,
            "predictor_version": "changed",
            "inputs": {**current["inputs"], "max_steps": 12},
            "dispatch": {**current["dispatch"], "cadence": "R5"},
        }
        if truck:
            changes["mileage_partner"] = {"policy": "E0-A"}
        for key, value in changes.items():
            with pytest.raises(ValueError, match="배차" if key == "dispatch" else key):
                restore({**current, key: value})
        prefix, _ = restore(current)
        np.testing.assert_array_equal(prefix, [action])
        np.testing.assert_array_equal(env.current.joined(), other.current.joined())
        np.testing.assert_array_equal(env.action_masks(), other.action_masks())
        assert torch.equal(rng.get_state(), stream.get_state())
        weights = restored.state_dict()
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, weights[name])
        for before, after in zip(next_delta(opt), next_delta(optimizer), strict=True):
            assert torch.equal(before, after)


def test_seoul_current_format_replay(tmp_path):
    from test_policy_checkpoints import environment

    publish_date_split(tmp_path, load_registered_split("seoul"))
    run = CheckpointRun(
        "seoul-check", "input-1", "average", "mapping-1", drive=tmp_path
    )
    env = environment()
    spec = run.prepare(env, SETTINGS, 42, False)
    model = MileageModel(env.layout)
    _calibrate(env, model, 42, spec=spec)
    opt, rng = make_state(model, seed=42)
    env.reset(seed=42)
    prefix = []
    _collect(env, model, rng, prefix)
    run.save(spec, env, model, opt, rng, prefix, [synthetic_update(1, env.space.width)])
    other = environment()
    other_model = MileageModel(other.layout)
    optimizer = torch.optim.Adam(other_model.parameters())
    stream = torch.Generator().manual_seed(55)
    run.restore(
        run.prepare(other, SETTINGS, 42, True), other, other_model, optimizer, stream, 2
    )
    assert "calendar" not in spec["execution"]
    np.testing.assert_array_equal(env.current.joined(), other.current.joined())
    assert torch.equal(
        _collect(env, model, rng, None).actions,
        _collect(other, other_model, stream, None).actions,
    )


@pytest.mark.parametrize("truck", [False, True])
def test_ledger_contract_and_missing_evidence(tmp_path, truck):
    _, _, spec, _ = setup_run(tmp_path, truck)
    days = spec["inputs"]["days"]
    first = str(DAYS[0])
    source = days[first]
    for bad in [
        dict(source, limits=dict(source["limits"], city_daily=True)),
        dict(
            source,
            operating_day=dict(
                source["operating_day"], history="U0" if truck else "U2"
            ),
        ),
        dict(source, training_ledger={}),
        dict(source, profiles_sha256=None),
        dict(source, operating_basis_sha256="b" * 64),
        dict(source, operating_day=dict(source["operating_day"], dj=7)),
        dict(source, operating_day=dict(source["operating_day"], conflict="I02")),
    ]:
        with pytest.raises(ValueError):
            check_checkpoint(
                {
                    "schema": 3,
                    "spec": dict(
                        spec, inputs=dict(spec["inputs"], days={**days, first: bad})
                    ),
                },
                "daejeon",
            )


@pytest.mark.parametrize("truck", [False, True])
def test_local_split_restored_policy_and_mask(tmp_path, truck):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ai_backend.api.independent_input import Inputs
    from ai_backend.inference.split import mileage_results
    from ai_backend.inference.split_truck import TashuComparison, truck_results
    from ai_backend.rebalancing.contracts.independent import MileageView
    from ai_backend.rebalancing.observations import encode_mileage, encode_observation

    run, _, _, original, _, _ = save_sample(tmp_path, truck, 13)
    loaded, manifest = load_recorded_policy(run.run_id, region="daejeon")
    spec = manifest["spec"]
    config = TashuComparison.from_spec(spec)
    assert config.schedule.name == "TRK-02" and config.cadence.value == "R1"
    with pytest.raises(ValueError, match="배차"):
        TashuComparison.from_spec(
            {**spec, "dispatch": {**spec["dispatch"], "cadence": "R4"}}
        )
    sim = build(FIRST.date(), 42, truck=truck)
    for _ in range(42):
        sim.step()
    state = sim.observe()
    assert state.snapshot.at.hour == 8
    inputs = Inputs(state.snapshot, {}, {}, {k: k for k in LAYOUT.station_ids})
    rt = SimpleNamespace(
        region="daejeon",
        offer_network=state.offer_network,
        average=sim._predictor,
        calendar_years={FIRST.year},
        mileage=loaded,
        truck=None,
    )
    config.check(rt, inputs)
    if truck:
        rt.truck = Mock(wraps=loaded.interventions)
        query = SimpleNamespace(
            tenant_id="002",
            bundle_version="local",
            base_time=state.snapshot.at,
            plan_type="FULL_PLAN",
            request_id="test",
            policy_seq=1,
        )
        results = truck_results(query, rt, inputs, operating=config)
        assert rt.truck.call_count == 1
        served = rt.truck.call_args.args[0]
        assert (
            served.rostered_trucks == state.rostered_trucks
            and served.dispatch_due == state.dispatch_due
        )
        assert served.ranges == state.ranges and served.projections == state.projections
        a, b = (
            encode_observation(s, layout=LAYOUT, state_width=57)
            for s in (state.truck_input(), served)
        )
        expected = original.interventions(state.truck_input())
        assert expected == loaded.interventions(served)
        assert {k for k, r in results.items() if r[0] == "T"} == set(expected)
    else:
        model = Mock(width=24)
        model.offers.side_effect = loaded.offers
        rt.mileage = model
        rows = mileage_results(rt, inputs, operating=config)
        training = MileageView.from_input(state)
        served = model.offers.call_args.args[0]
        a, b = (encode_mileage(v, LAYOUT) for v in (training, served))
        for key, offer in original.offers(training).items():
            policy, reason, value, _ = rows[key]
            assert (policy, reason) == ("E0-A", None)
            assert (value.rental_mileage, value.return_mileage) == (
                offer.rental_points,
                offer.return_points,
            )
    np.testing.assert_array_equal(a.joined(), b.joined())
    np.testing.assert_array_equal(original.space.masks(a), loaded.space.masks(b))
    assert torch.equal(
        original.normalize(torch.tensor(a.joined())),
        loaded.normalize(torch.tensor(b.joined())),
    )
    np.testing.assert_array_equal(original.predict(a), loaded.predict(b))


@pytest.mark.parametrize("width", [24, 28, 57])
def test_legacy_tensor_contract_before_restore(width):
    from ai_backend.rebalancing.policy_checkpoints import _restore_policy, _stats

    cls = TruckModel if width == 57 else MileageModel
    source = cls(LAYOUT, state_width=width)
    source.mean.fill_(0.4)
    source.scale.fill_(1.2)
    source.valid_count.fill_(123)
    manifest = {"spec": {"execution": {}}, "normalization": _stats(source)}
    weights = source.state_dict()
    target = cls(LAYOUT, state_width=width)
    _restore_policy(target, manifest, weights)
    for k, v in target.state_dict().items():
        assert torch.equal(weights[k], v)
    for invalid in (weights["mean"].double(), weights["mean"][:1], None):
        with pytest.raises(ValueError, match="텐서"):
            _restore_policy(target, manifest, {**weights, "mean": invalid})


def test_mixed_local_progress_is_not_loadable(tmp_path):
    from ai_backend.ui.rl_runs import read_latest

    run, *_ = save_sample(tmp_path, False, 1)
    folder = get_region("daejeon").run_path(run.run_id)
    step = folder / "step-000000001"
    raw = json.loads((step / "manifest.json").read_bytes())
    for bad in (
        dict(raw, steps=True),
        dict(raw, updates=[{"steps": True}]),
        dict(raw, updates=[{"steps": 2}, {"steps": -1}]),
    ):
        payload = json.dumps(bad).encode()
        (step / "manifest.json").write_bytes(payload)
        (step / "COMPLETE").write_text(sha256(payload).hexdigest(), encoding="ascii")
        with pytest.raises(ValueError):
            read_latest(folder, region="daejeon")
        with pytest.raises(ValueError):
            load_recorded_policy(run.run_id, region="daejeon")


def test_operating_partner_blocked_before_worker():
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.truck_partner import MileageReference
    from ai_backend.ui.rl_runs import RunRequest

    req = RunRequest(
        "trial",
        "T",
        DAYS[0],
        DAYS[0],
        42,
        144,
        region="daejeon",
        experiment=replace(TRUCK_EXPERIMENT, lead_minutes=2),
        mileage_partner=MileageReference("other", 144, "a" * 64),
    )
    assert req.split_version == "v001"
    with pytest.raises(ValueError, match="규칙"):
        replace(req, split_version="v002", dispatch=TASHU_DISPATCH)
    dynamic = replace(req, model_id="model-" + "a" * 64, mileage_partner=None)
    assert dynamic.mileage_rule == "C1" and not dynamic.shared_statistics_allowed
    with pytest.raises(ValueError, match="과거 평균 B v2"):
        replace(dynamic, split_version="v002", dispatch=TASHU_DISPATCH)


@pytest.mark.parametrize("truck", [False, True])
def test_operating_checkpoint_rejected_before_service_weights(tmp_path, truck):
    from types import SimpleNamespace

    from ai_backend.api.independent_artifacts import _mileage, _truck_policy

    run, env, _, _ = setup_run(tmp_path, truck)
    spec = replace(run, purpose="main").prepare(env, SETTINGS, 42, False)
    record = {"schema": 3, "local_only": False, "steps": 144, "spec": spec}
    check_checkpoint(record, "daejeon", "main")
    body = json.dumps(record).encode()
    ref = SimpleNamespace(version="test", sha256=sha256(body).hexdigest())
    release = SimpleNamespace(
        mileage=ref, truck=ref, region="daejeon", format="split-v2"
    )

    def read(key, limit):
        assert key.endswith("/manifest.json")
        return body

    with pytest.raises(ValueError, match="운영 묶음"):
        (_truck_policy if truck else _mileage)(read, release)


@pytest.mark.parametrize("truck", [False, True])
def test_operating_checkpoint_is_excluded_from_deployment(tmp_path, truck):
    from ai_backend.inference.split_package import ModelSource, _checkpoint_export
    from ai_backend.rebalancing.policy_checkpoints import _stats
    from ai_backend.ui.deployment_models import list_deployment_models

    run, env, _, model = setup_run(tmp_path, truck)
    spec = replace(run, purpose="main").prepare(env, SETTINGS, 42, False)
    kind = "T" if truck else "E0-A"
    run_id = "v002-deployment"
    folder = get_region("daejeon").run_path(run_id) / "step-000000144"
    folder.mkdir(parents=True)
    weights = folder / "policy.pt"
    torch.save(model.state_dict(), weights)
    (folder / "resume.pt").touch()
    record = {
        "schema": 3,
        "local_only": True,
        "run_id": run_id,
        "steps": 144,
        "spec": spec,
        "updates": [{"steps": 144, "actions": [1, 0, 0], "forced_actions": 0}],
        "normalization": _stats(model),
        "sha256": {"policy.pt": sha256(weights.read_bytes()).hexdigest()},
    }
    raw = json.dumps(record).encode()
    digest = sha256(raw).hexdigest()
    (folder / "manifest.json").write_bytes(raw)
    (folder / "COMPLETE").write_text(digest, encoding="ascii")

    rows, errors = list_deployment_models(tmp_path / "models", region="daejeon")
    assert not errors
    [row] = rows
    assert row.algorithm == kind
    reason = "대전 v002 운영일 정책은 현재 운영 묶음에서 지원하지 않습니다."
    assert row.blocked_reason == reason
    assert row.status == "제외"

    export = tmp_path / "package"
    with pytest.raises(ValueError, match="대전 v002 운영일 정책"):
        _checkpoint_export(ModelSource(folder, digest), export, "daejeon", kind)
    assert not export.exists()


@pytest.mark.parametrize("truck", [False, True])
def test_operating_package_cannot_replace_active_s3_release(tmp_path, memory_s3, truck):
    from io import BytesIO

    from ai_backend.inference.deployment import build_deployment_package
    from ai_backend.inference.s3_deployment import S3Deployment
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.rebalancing.policy_checkpoints import _stats

    at = FIRST.replace(hour=8)
    files = demo_files("002", "daejeon", at, with_truck=truck)
    prefix = "models/daejeon"
    old_release = json.loads(files.pop(f"{prefix}/active.json"))
    old_release.update(synthetic=False, version="v001")

    def package(release, objects):
        version = release["version"]
        inputs = {}
        for key, raw in objects.items():
            source = tmp_path / "inputs" / version / key
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(raw)
            inputs[key] = source
        return build_deployment_package(
            tmp_path / "out",
            "daejeon",
            version,
            inputs,
            release={key: value for key, value in release.items() if key != "approved"},
            approval_reference="합성 검증",
        )

    client = memory_s3(at - timedelta(days=2))
    service = S3Deployment(client, "test-only", current_slot=lambda: at)
    old_package = package(old_release, files)
    service.upload(old_package)
    assert service.activate(old_package, service.read_pointer("daejeon"), at) == "v001"
    before = service.read_pointer("daejeon")

    run, env, _, model = setup_run(tmp_path, truck)
    spec = replace(run, purpose="main").prepare(env, SETTINGS, 42, False)
    with BytesIO() as output:
        torch.save(model.state_dict(), output)
        weights = output.getvalue()
    record = {
        "schema": 3,
        "local_only": False,
        "steps": 144,
        "spec": spec,
        "updates": [{"actions": [1, 0, 0], "forced_actions": 0}],
        "normalization": _stats(model),
        "sha256": {"policy.pt": sha256(weights).hexdigest()},
    }
    check_checkpoint(record, "daejeon", "main")
    body = json.dumps(record).encode()
    kind = "truck" if truck else "mileage"
    policy = f"{prefix}/policy/{kind}/v002"
    unsupported = {
        **old_release,
        "version": "v002",
        kind: {"version": "v002", "sha256": sha256(body).hexdigest()},
    }
    # 과거에 보관됐거나 외부에서 제공된 파일 묶음을 가정한다.
    rejected = package(
        unsupported,
        {**files, f"{policy}/manifest.json": body, f"{policy}/policy.pt": weights},
    )
    service.upload(rejected)
    assert service.read_pointer("daejeon") == before
    client.objects[f"{prefix}/releases/v002/active.json"] = (
        json.dumps(unsupported).encode(),
        None,
    )
    uploaded = dict(client.objects)
    with pytest.raises(ValueError, match="대전 v002 운영일 정책"):
        service.activate(rejected, before, at)
    assert client.objects == uploaded
    with pytest.raises(ValueError, match="대전 v002 운영일 정책"):
        service.rollback("v002", before, at)
    assert client.objects == uploaded
    assert service.read_pointer("daejeon") == before


def test_cache_requires_matching_optional_evidence(tmp_path):
    from ai_backend.rebalancing.normalization_cache import _digest

    _, _, spec, model = setup_run(tmp_path)
    cache = NormalizationCache(tmp_path / "local", None, "a" * 64, False, True, None)
    model.valid_count[:19].fill_(2)
    cache.prepare(model, spec, lambda: None)
    path = next(cache.local.rglob("*.json"))
    record = json.loads(path.read_bytes())
    record["optional_missing"] = {}
    del record["sha256"]
    record["sha256"] = _digest(record)
    path.write_text(json.dumps(record), encoding="utf8")
    cache.prepare(model, spec, lambda: model.reward_scale.fill_(3))
    assert model.reward_scale.item() == 3
