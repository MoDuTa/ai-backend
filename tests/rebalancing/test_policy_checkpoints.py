"""갱신 직후 중단한 서울 E/F 정책을 새 환경에서 복원한다."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.date_split_sharing import PARQUET, publish_date_split
from ai_backend.rebalancing.engine import ReturnOption, SimulationEngine, Trip
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import SlotLayout
from ai_backend.rebalancing.predictors import FixedDemandPredictor

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
from ai_backend.rebalancing.gym_env import RebalancingEnv
from ai_backend.rebalancing.mileage_training import (
    PPOSettings,
    train_joint,
    train_mileage,
)
from ai_backend.rebalancing.policy_checkpoints import CheckpointRun, load_policy
from ai_backend.rebalancing.training_device import resolve_device

DAY = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9))).date()
SETTINGS = PPOSettings(rollout_steps=3, batch_size=2, epochs=2)
ROOT = Path("data/rebalancing_runs/example")


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    publish_date_split(tmp_path, load_registered_split("seoul"))
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield CheckpointRun(
            "example", "input-1", "predictor-1", "mapping-1", drive=tmp_path
        )
    finally:
        torch.set_num_threads(old)


def environment(
    space=ActionSpace.MILEAGE,
    *,
    center="C",
    limit=4,
    state_width=56,
    holidays=(DAY,),
    rider=None,
    history=None,
    routed=False,
    predictor=None,
    days=(DAY, DAY + timedelta(days=1)),
):
    def build(day, seed):
        at = datetime.combine(day, datetime.min.time(), timezone(timedelta(hours=9)))
        station = StationState(
            "A",
            center,
            20,
            2 + seed % 4,
            True,
            pending_delivery=0,
            pending_pickup=0,
            usage_history=(Usage(0, 0),) * 6 if history is None else history,
        )
        other = replace(station, station_no="B", inventory=16, center_id="D")
        snapshot = NetworkSnapshot(
            at, (station, other), tuple(CenterState(i, 0, 0, 0, 0) for i in ("C", "D"))
        )
        offers = None
        if state_width == 77:
            # 본 학습의 모든 선택 열에 적어도 하나의 관측 근거가 있어야 한다.
            offers = {"A": (ReturnOption.from_meters("B", 100),)}
            snapshot = replace(
                snapshot,
                stations=(
                    replace(
                        station, next_eta=at + timedelta(minutes=5), pending_delivery=1
                    ),
                    other,
                ),
                centers=(CenterState("C", 1, 1, 0, 2), CenterState("D", 0, 0, 0, 0)),
            )
        fleet = None
        if routed:
            from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
            from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet

            base = (37.55, 127.0)
            snapshot = replace(
                snapshot,
                centers=(
                    CenterState("C", 1, 8, 0, 7, 0, 0),
                    CenterState("D", 0, 0, 0, 0, 0, 0),
                ),
            )
            fleet = VehicleFleet(
                [Truck("T", "C", base, 8)],
                {"C": base, "D": base},
                {"A": base, "B": base},
                RoutingSettings(
                    split=1, service_seconds=360, full_ms=1500, partial_ms=1500
                ),
            )
        zero = Demand(0, 0)
        return SimulationEngine(
            snapshot,
            [Trip("t", at, at + timedelta(minutes=5), "A", "B")],
            vehicles=fleet,
            offer_options=offers,
            mileage_seed=seed,
            rider_ids={"t": rider} if rider is not None else None,
            predictor=predictor
            or FixedDemandPredictor(StationForecast(zero, zero, zero)),
            operating_ranges=lambda s: dict.fromkeys(
                s.by_station, InventoryRange(5, 10, 15)
            ),
        )

    return RebalancingEnv(
        days,
        SlotLayout(("A", "B", "absent"), ("C", "D")),
        build,
        space=space,
        max_steps=limit,
        state_width=state_width,
        holidays=holidays,
    )


def test_waits_for_first_active_station_before_saving(run):
    class DelayedForecast(FixedDemandPredictor):
        def predict(self, snapshot, *, full_plan):
            if snapshot.at.hour == 0:
                return {}
            return super().predict(snapshot, full_plan=full_plan)

    def sparse():
        # 최근 실적 공백은 더 이상 비활성 사유가 아니다. 필수 예측을 01시부터 제공한다.
        delayed = DelayedForecast(StationForecast(*[Demand(0, 0)] * 3))
        return environment(limit=10, history=(Usage(),) * 6, predictor=delayed)

    updates = []
    args = {"settings": SETTINGS, "checkpoint": run, "on_update": updates.append}
    with pytest.raises(ValueError, match="학습 구간"):
        train_mileage(sparse(), steps=5, **args)
    assert not updates and not list(ROOT.glob("step-*"))
    _, reports = train_mileage(sparse(), steps=9, **args)
    assert updates == [reports[-1]]
    assert len(list(ROOT.glob("step-*"))) == 1
    assert sum(r.steps for r in reports) == 9


@pytest.mark.parametrize(
    "space,train",
    [(ActionSpace.MILEAGE, train_mileage), (ActionSpace.JOINT, train_joint)],
)
@pytest.mark.parametrize(
    "limit,rollout_steps,expected_rollouts",
    [(3, 3, [3, 3, 3, 3, 2]), (4, 3, [3, 3, 3, 3, 2]), (144, 144, [144, 2])],
)
def test_resume_and_inference_match_uninterrupted(
    run, space, train, limit, rollout_steps, expected_rollouts
):
    steps = sum(expected_rollouts)
    settings = replace(SETTINGS, rollout_steps=rollout_steps, batch_size=rollout_steps)
    args = {"steps": steps, "settings": settings, "seed": 17}
    days = [DAY + timedelta(days=i) for i in range(3)]

    def tracked(trace):
        env = environment(space, limit=limit, days=days)
        reset = env.reset

        def record(**kwargs):
            obs, info = reset(**kwargs)
            if not kwargs.get("options"):
                trace.append((info["day"], info["episode_seed"]))
            return obs, info

        env.reset = record
        return env

    expected_days = []
    uninterrupted = replace(run, run_id="uninterrupted")
    expected, updates = train(tracked(expected_days), checkpoint=uninterrupted, **args)
    assert [r.steps for r in updates] == expected_rollouts
    assert len({day for day, _ in expected_days[:3]}) == min(3, len(expected_days))
    before = []
    interrupted = tracked(before)

    def interrupt(_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        train(interrupted, checkpoint=run, on_update=interrupt, **args)
    (ROOT / ".pending-crash").mkdir()
    if limit == 4:
        restored_env = environment(space, limit=limit, days=days)
        restored_model, _ = train(
            restored_env, checkpoint=run, resume=True, **{**args, "steps": 3}
        )
        saved_model = load_policy(uninterrupted.run_id, step=3)
        with torch.no_grad():
            expected_logs = saved_model.log_probs(
                saved_model.active_rows(interrupted.current)
            )
            restored_logs = restored_model.log_probs(
                restored_model.active_rows(restored_env.current)
            )
        assert torch.equal(expected_logs, restored_logs)
        assert restored_env.date_schedule() == interrupted.date_schedule()
    after = []
    env = tracked(after)
    callbacks = []
    actual, reports = train(
        env, checkpoint=run, resume=True, on_update=callbacks.append, **args
    )
    assert reports == updates and callbacks == reports[1:]
    assert before + (after[1:] if limit == 4 else after) == expected_days
    assert len(list(ROOT.glob("step-*"))) == len(expected_rollouts)
    last = f"step-{steps:09d}"
    saved = torch.load(ROOT / last / "resume.pt", weights_only=True)
    reference = torch.load(
        ROOT.with_name(uninterrupted.run_id) / last / "resume.pt", weights_only=True
    )
    assert torch.equal(saved["rng"], reference["rng"])
    assert saved["optimizer"]["param_groups"] == reference["optimizer"]["param_groups"]
    for key, entry in reference["optimizer"]["state"].items():
        for name, value in entry.items():
            assert torch.equal(saved["optimizer"]["state"][key][name], value)
    assert load_policy(run.run_id, step=rollout_steps).layout == env.layout
    state = torch.random.get_rng_state()
    restored = load_policy(run.run_id, env=env)
    assert torch.equal(state, torch.random.get_rng_state())
    assert restored.holidays == actual.holidays == {DAY}
    for k, v in expected.state_dict().items():
        assert torch.equal(v, actual.state_dict()[k])
        assert torch.equal(v, restored.state_dict()[k])
    env.reset(seed=31)
    for _ in range(min(limit, 4)):
        a = actual.predict(env.current)
        np.testing.assert_array_equal(a, restored.predict(env.current))
        assert a[-1] == 0
        assert env.step(a)[-1]["blocked_actions"] == 0
    manifest = json.loads((ROOT / last / "manifest.json").read_bytes())
    assert len(manifest["date_schedule"]["order"]) == len(days)
    assert manifest["local_only"] and manifest["spec"]["seed"] == 17
    assert manifest["normalization"]["mean"] == actual.mean.tolist()
    assert manifest["spec"]["inputs"]["days"][str(DAY)]["center_mapping_sha256"]
    assert manifest["spec"]["rewards"] == env.experiment.weights
    assert manifest["spec"]["rewards"]["failures"] == 1


def test_auto_falls_back_and_explicit_cuda_stops_before_collection(run, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="장치"):
        resolve_device("gpu")
    with pytest.raises(RuntimeError, match="rl-cuda"):
        train_mileage(environment(), checkpoint=run, steps=3, device="cuda")
    assert not ROOT.exists()

    def broken(*args, **kwargs):
        raise RuntimeError("driver error")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "ones", broken)
    assert resolve_device("cpu") == resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="driver error"):
        resolve_device("cuda")


def test_evaluation_code_only_can_change_on_resume(run, monkeypatch):
    from ai_backend.rebalancing import policy_checkpoints

    args = {"settings": SETTINGS, "checkpoint": run}
    train_mileage(environment(), steps=3, **args)
    original = policy_checkpoints._code_hash
    monkeypatch.setattr(
        policy_checkpoints,
        "_code_hash",
        lambda *, training_only=False: (
            original(training_only=True) if training_only else "1" * 64
        ),
    )
    train_mileage(environment(), steps=6, resume=True, **args)
    monkeypatch.setattr(policy_checkpoints, "_code_hash", lambda **kw: "2" * 64)
    with pytest.raises(ValueError, match="training_sha256"):
        train_mileage(environment(), steps=9, resume=True, **args)


@pytest.mark.parametrize(
    "old, verified",
    [
        (
            "8f85e26022a9649eaa450fc04e28e10795e96b7d4993198b8d633ac21fcf1fc8",
            "8dc1632d41b109c22c30dba08a851cee4059b05bf52228be1cff992789bf7966",
        ),
        (
            "16f28ba65abdeb7f5c4f3a5015df9fe2da1a9181f0a37c73500fc81961cc6dfe",
            "507ca857b5fd475d95e58b88e0c4e3291759d5e0cd652644975df99a0693e5d2",
        ),
    ],
)
def test_verified_legacy_checkpoint_resume(run, monkeypatch, old, verified):
    from ai_backend.rebalancing import policy_checkpoints

    args = {"settings": SETTINGS, "checkpoint": run}
    train_mileage(environment(), steps=3, **args)
    read = policy_checkpoints._read

    def legacy(*args, **kwargs):
        manifest, state, saved = read(*args, **kwargs)
        if kwargs.get("resume"):
            manifest["spec"].pop("training_sha256")
            manifest["spec"]["code_sha256"] = old
        return manifest, state, saved

    monkeypatch.setattr(policy_checkpoints, "_read", legacy)
    # 향후 학습 코드 변경 뒤에도 검토된 두 판본의 대응 관계만 테스트한다.
    monkeypatch.setattr(
        policy_checkpoints,
        "_code_hash",
        lambda *, training_only=False: verified if training_only else "a" * 64,
    )
    train_mileage(environment(), steps=6, resume=True, **args)
    monkeypatch.setattr(policy_checkpoints, "_code_hash", lambda **kw: "b" * 64)
    with pytest.raises(ValueError, match="호환 근거"):
        train_mileage(environment(), steps=9, resume=True, **args)


@pytest.mark.parametrize(
    "old",
    [
        "8f85e26022a9649eaa450fc04e28e10795e96b7d4993198b8d633ac21fcf1fc8",
        "70c9081383f70f69ddcaee15872251f6c0e531667279e4264ff27d8a8a7f6ffd",
    ],
)
def test_pre_t08_dispatch_cannot_resume_after_candidate_change(old):
    from ai_backend.rebalancing.resume_compatibility import normalize_resume_code

    current = {
        "code_sha256": "a" * 64,
        "training_sha256": "507ca857b5fd475d95e58b88e0c4e3291759d5e0cd652644975df99a0693e5d2",
    }
    previous = {"code_sha256": old}
    with pytest.raises(ValueError, match="보호 작업"):
        normalize_resume_code(previous, current)
    assert previous == {"code_sha256": old}


def test_unknown_legacy_code_cannot_resume():
    from ai_backend.rebalancing.resume_compatibility import normalize_resume_code

    with pytest.raises(ValueError, match="code_sha256"):
        normalize_resume_code(
            {"code_sha256": "f" * 64},
            {"code_sha256": "b" * 64, "training_sha256": "c" * 64},
        )


def test_resume_accepts_torch_build_change_but_not_version_change(run, monkeypatch):
    args = {"settings": SETTINGS, "checkpoint": run}
    monkeypatch.setattr(torch, "__version__", "2.16.0+cu132")
    train_mileage(environment(), steps=3, device="cpu", **args)
    monkeypatch.setattr(torch, "__version__", "2.16.0+cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, _ = train_mileage(environment(), steps=6, device="auto", resume=True, **args)
    record = json.loads((ROOT / "step-000000006/manifest.json").read_bytes())
    assert record["device"] == model.mean.device.type == "cpu"
    assert record["device_label"] == "CPU"
    monkeypatch.setattr(torch, "__version__", "2.15.0+cpu")
    with pytest.raises(ValueError, match="torch"):
        train_mileage(environment(), steps=9, resume=True, **args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="실제 CUDA 장치 필요")
@pytest.mark.parametrize(
    "space,train",
    [(ActionSpace.MILEAGE, train_mileage), (ActionSpace.JOINT, train_joint)],
)
def test_cuda_update_inference_and_resume_across_devices(run, space, train):
    args = {"settings": SETTINGS, "checkpoint": run}
    assert resolve_device("auto") == "cuda"
    model, _ = train(environment(space), steps=3, device="auto", **args)
    assert model.mean.is_cuda and all(p.is_cuda for p in model.parameters())
    env = environment(space)
    env.reset(seed=23)
    restored = load_policy(run.run_id, device="cuda")
    np.testing.assert_array_equal(
        restored.predict(env.current), model.predict(env.current)
    )
    assert load_policy(run.run_id).mean.device.type == "cpu"
    cpu, _ = train(environment(space), steps=6, resume=True, device="cpu", **args)
    assert not cpu.mean.is_cuda
    gpu, updates = train(
        environment(space), steps=9, resume=True, device="cuda", **args
    )
    assert gpu.mean.is_cuda and len(updates) == 3


def test_changed_training_inputs_rejected(run):
    train_mileage(environment(), checkpoint=run, steps=3, settings=SETTINGS)
    args = {"checkpoint": run, "steps": 6, "settings": SETTINGS}
    with pytest.raises(FileExistsError):
        train_mileage(environment(), **args)
    with pytest.raises(ValueError, match="환경|정책"):
        load_policy(run.run_id, env=environment(ActionSpace.JOINT))
    for field in ("input_version", "predictor_version", "mapping_version"):
        with pytest.raises(ValueError, match=field):
            train_mileage(
                environment(),
                resume=True,
                **{**args, "checkpoint": replace(run, **{field: "v2"})},
            )
    for env in (
        environment(center="D"),
        environment(limit=2),
        environment(holidays=()),
        environment(rider="new"),
    ):
        with pytest.raises(ValueError, match="재개 조건"):
            train_mileage(env, resume=True, **args)
    for change in (
        {"seed": 3},
        {"settings": replace(SETTINGS, gamma=0.5)},
        {"steps": 1},
    ):
        with pytest.raises(ValueError):
            train_mileage(environment(), resume=True, **{**args, **change})


def test_direct_checkpoint_requires_shared_dates_even_with_registered_copy(
    run, monkeypatch
):
    monkeypatch.delenv("MODUTA_DRIVE_ROOT", raising=False)
    direct = replace(run, drive=None)
    with pytest.raises(ValueError, match="MODUTA_DRIVE_ROOT"):
        direct.prepare(environment(), SETTINGS, 42, False)
    monkeypatch.setenv("MODUTA_DRIVE_ROOT", str(run.drive))
    registered = load_registered_split(run.region)
    assert (
        direct.prepare(environment(), SETTINGS, 42, False)["date_split"]
        == registered.identity()
    )
    empty = run.drive / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        replace(run, drive=empty, date_split=registered).prepare(
            environment(), SETTINGS, 42, False
        )
    assert not ROOT.exists()


def test_direct_checkpoint_rejects_different_shared_or_selected_days(run):
    registered = load_registered_split(run.region)
    other = replace(
        registered,
        days=(
            replace(registered.days[0], role=DateRole.VALIDATION),
            *registered.days[1:],
        ),
    )
    alternate = run.drive / "other"
    alternate.mkdir()
    publish_date_split(alternate, other)
    for invalid in (replace(run, drive=alternate), replace(run, date_split=other)):
        with pytest.raises(ValueError, match="내용이 다릅니다"):
            train_mileage(environment(), checkpoint=invalid, steps=3, settings=SETTINGS)
    assert not ROOT.exists()


def test_direct_resume_rechecks_shared_dates_before_updating(run):
    train_mileage(environment(), checkpoint=run, steps=3, settings=SETTINGS)
    manifest = ROOT / "step-000000003" / "manifest.json"
    original = manifest.read_bytes()
    registered = load_registered_split(run.region)
    folder = publish_date_split(run.drive, registered)
    (folder / PARQUET).write_bytes(b"broken")
    with pytest.raises(ValueError, match="체크섬"):
        train_mileage(
            environment(), checkpoint=run, steps=6, settings=SETTINGS, resume=True
        )
    assert manifest.read_bytes() == original
    assert not (ROOT / "step-000000006").exists()


def test_direct_checkpoint_training_cannot_use_a_validation_day(run):
    protected = date(2025, 3, 1)
    env = environment(days=(protected,))
    with pytest.raises(ValueError, match="validation"):
        train_mileage(env, checkpoint=run, steps=3, settings=SETTINGS)


@pytest.mark.parametrize(
    "space,train",
    [(ActionSpace.MILEAGE, train_mileage), (ActionSpace.JOINT, train_joint)],
)
def test_main_state_checkpoint_preserves_input_statistics_and_actions(
    run, space, train
):
    from ai_backend.rebalancing.evaluation.recording import _event_version
    from ai_backend.rebalancing.observations import MAIN_COLUMNS
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy

    main = replace(run, purpose="main")
    env = environment(space, state_width=77)
    model, _ = train(env, checkpoint=main, steps=3, settings=SETTINGS)
    restored, record = load_recorded_policy(run.run_id, purpose="main", env=env)
    spec = record["spec"]
    assert spec["policy"]["columns"] == list(MAIN_COLUMNS)
    assert spec["execution"]["observation_schema_version"] == "station-center-77-v1"
    assert spec["policy"]["critic"] == env.policy_spec()["critic"]
    for key in (
        "mean",
        "scale",
        "valid_count",
        "city_mean",
        "city_scale",
        "city_count",
    ):
        assert torch.equal(getattr(model, key), getattr(restored, key))
    obs = env._make_engine(DAY, 0).observe()
    assert model.decide(obs) == restored.decide(obs)
    env.reset(seed=13)
    rows = model.active_rows(env.current)
    torch.testing.assert_close(model.value(rows), restored.value(rows))
    old = {**spec["execution"], "policy_version": "shared-mlp-v2"}
    assert _event_version(spec["execution"], old) == old
    from ai_backend.rebalancing.version import check_checkpoint

    with pytest.raises(ValueError, match="실행 판본"):
        check_checkpoint(
            {**record, "spec": {**spec, "execution": old}}, spec["region"], "main"
        )
    with pytest.raises(ValueError, match="관측 열"):
        load_policy(run.run_id, purpose="main", env=environment(space))
    legacy = dict(
        spec["execution"],
        observation_schema_version="station-center-56-v4",
        normalization_version="training-log-valid-v4",
    )
    assert _event_version(spec["execution"], legacy) == legacy


def test_purpose_is_explicit_for_inference_resume_and_catalog(run):
    from ai_backend.ui.rl_runs import read_latest

    main = replace(run, purpose="main")
    with pytest.raises(ValueError, match="관측 열"):
        train_mileage(environment(), checkpoint=main, steps=3, settings=SETTINGS)
    train_mileage(
        environment(state_width=77), checkpoint=main, steps=3, settings=SETTINGS
    )
    assert read_latest(ROOT.resolve()).spec["purpose"] == "main"
    assert not load_policy(run.run_id, purpose="main").training
    with pytest.raises(ValueError, match="용도"):
        load_policy(run.run_id)
    with pytest.raises(ValueError, match="용도"):
        train_mileage(
            environment(), checkpoint=run, resume=True, steps=6, settings=SETTINGS
        )
    train_mileage(
        environment(state_width=77),
        checkpoint=main,
        resume=True,
        steps=6,
        settings=SETTINGS,
    )
    with pytest.raises(ValueError, match="용도"):
        replace(run, purpose="unknown")


def test_same_width_reordered_actions_and_stale_versions_block_loading(
    run, monkeypatch
):
    from ai_backend.rebalancing import joint_policy, version
    from ai_backend.ui.rl_runs import read_latest

    train_joint(
        environment(ActionSpace.JOINT), checkpoint=run, steps=3, settings=SETTINGS
    )
    saved = read_latest(ROOT.resolve())
    contract = saved.spec["execution"]
    assert contract["truck_intervention_options"] == [0, 50, 100]
    assert contract["mileage_amount_options"] == [
        "none",
        "rental_100",
        "rental_200",
        "return_100",
        "return_200",
    ]
    assert len(contract["predictor_sha256"]) == 64
    with monkeypatch.context() as patch:
        pay = joint_policy.MILEAGE
        patch.setattr(joint_policy, "MILEAGE", (pay[0], pay[2], pay[1], *pay[3:]))
        assert ActionSpace.JOINT.width == 15
        with pytest.raises(ValueError, match="번호표"):
            load_policy(run.run_id)
        with pytest.raises(ValueError, match="번호표"):
            read_latest(ROOT.resolve())
        with pytest.raises(ValueError, match="번호표"):
            train_joint(
                environment(ActionSpace.JOINT),
                checkpoint=run,
                steps=6,
                settings=SETTINGS,
                resume=True,
            )
    for key in (
        "ENVIRONMENT_VERSION",
        "NORMALIZATION_VERSION",
        "MASK_VERSION",
        "OBSERVATION_VERSION",
        "REWARD_VERSION",
        "ACTION_VERSION",
    ):
        with monkeypatch.context() as patch:
            patch.setattr(version, key, "changed")
            with pytest.raises(ValueError, match="판본"):
                load_policy(run.run_id)


@pytest.mark.parametrize("legacy", ["unversioned", "three_offers"])
def test_old_checkpoint_is_rejected_before_tensor_load(run, monkeypatch, legacy):
    from ai_backend.ui.rl_runs import read_latest

    train_mileage(environment(), checkpoint=run, steps=3, settings=SETTINGS)
    folder = ROOT / "step-000000003"
    record = json.loads((folder / "manifest.json").read_bytes())
    assert record["spec"]["execution"]["truck_intervention_options"] == [None]
    if legacy == "unversioned":
        record["schema"] = 1
        del record["spec"]["execution"], record["spec"]["purpose"]
    else:
        record["spec"]["execution"].update(
            action_schema_version="mileage-100-v1",
            mileage_amount_options=["none", "rental_100", "return_100"],
        )
        record["spec"]["policy"]["actions_per_station"] = 3
    raw = json.dumps(record).encode()
    (folder / "manifest.json").write_bytes(raw)
    (folder / "COMPLETE").write_text(sha256(raw).hexdigest(), encoding="ascii")
    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("구판 텐서 역직렬화")
    )
    with pytest.raises(ValueError, match="판본"):
        load_policy(run.run_id)
    with pytest.raises(ValueError, match="판본"):
        read_latest(ROOT.resolve())
    with pytest.raises(ValueError, match="판본"):
        train_mileage(
            environment(), checkpoint=run, resume=True, steps=6, settings=SETTINGS
        )


def test_model_c_hash_must_match_every_training_day(run, monkeypatch):
    env = environment()
    inputs = env.training_inputs()
    model = "model-" + "a" * 64
    run = replace(run, predictor_version=f"model-c:{model}")
    monkeypatch.setattr(env, "training_inputs", lambda: inputs)
    for row in inputs["days"].values():
        row["forecast_model"] = model
    spec = run.prepare(env, SETTINGS, 42, False)
    assert spec["execution"]["predictor_sha256"] == "a" * 64
    inputs["days"][str(DAY)]["forecast_model"] = "model-" + "b" * 64
    with pytest.raises(ValueError, match="예측기 해시"):
        run.prepare(env, SETTINGS, 42, False)


@pytest.mark.parametrize(
    "name", ["policy.pt", "resume.pt", "manifest.json", "COMPLETE"]
)
def test_corruption_never_falls_back_to_previous_update(run, name):
    train_mileage(environment(), checkpoint=run, steps=6, settings=SETTINGS)
    (ROOT / "step-000000006" / name).write_bytes(b"broken")
    with pytest.raises(ValueError, match="체크섬"):
        train_mileage(
            environment(), checkpoint=run, steps=9, settings=SETTINGS, resume=True
        )
    if name == "resume.pt":
        assert not load_policy(run.run_id).training
    else:
        with pytest.raises(ValueError, match="체크섬"):
            load_policy(run.run_id)
    assert not load_policy(run.run_id, step=3).training


def test_replay_rejects_mask_drift_and_inference_rejects_changed_columns(
    run, monkeypatch
):
    train_mileage(environment(), checkpoint=run, steps=3, settings=SETTINGS)
    env = environment()
    masks = env.action_masks
    monkeypatch.setattr(env, "action_masks", lambda: ~masks())
    with pytest.raises(ValueError, match="마스크"):
        train_mileage(env, checkpoint=run, resume=True, steps=6, settings=SETTINGS)
    from ai_backend.rebalancing import gym_env

    monkeypatch.setattr(
        gym_env, "STATION_COLUMNS", tuple(reversed(gym_env.STATION_COLUMNS))
    )
    with pytest.raises(ValueError, match="관측 열"):
        load_policy(run.run_id)


def test_failed_write_preserves_previous_and_rejects_escape(run, monkeypatch):
    with pytest.raises(ValueError):
        replace(run, run_id="../outside")
    with pytest.raises(ValueError):
        train_mileage(environment(), steps=3, resume=True, checkpoint=run)
    train_mileage(environment(), checkpoint=run, steps=3, settings=SETTINGS)

    def failure(*args):
        raise OSError("disk")

    monkeypatch.setattr(torch, "save", failure)
    with pytest.raises(OSError, match="disk"):
        train_mileage(
            environment(), checkpoint=run, steps=6, settings=SETTINGS, resume=True
        )
    assert list(ROOT.iterdir()) == [ROOT / "step-000000003"]
    assert not load_policy(run.run_id).training


@pytest.mark.parametrize(
    "space,train",
    [(ActionSpace.MILEAGE, train_mileage), (ActionSpace.JOINT, train_joint)],
)
def test_restored_policy_ignores_new_station_without_removing_it_from_evaluation(
    run, space, train
):
    env = environment(space)
    train(env, steps=3, settings=SETTINGS, checkpoint=run)
    policy = load_policy(run.run_id)
    obs = env._make_engine(DAY, 0).observe()
    expected = policy.decide(obs)
    assert set(expected) == {"A", "B"}
    for operating in (False, True):
        new = replace(
            obs.snapshot.stations[0],
            station_no="new",
            operating=operating,
            capacity=20 if operating else 0,
            inventory=2 if operating else None,
        )
        expanded = replace(obs.snapshot, stations=(new, *obs.snapshot.stations))
        inputs = replace(obs, snapshot=expanded)
        assert policy.decide(inputs) == expected
        assert set(inputs.snapshot.by_station) == {"A", "B", "new"}
    extra = CenterState("unknown", 0, 0, 0, 0)
    with pytest.raises(ValueError, match="센터"):
        policy.decide(
            replace(
                obs,
                snapshot=replace(obs.snapshot, centers=(*obs.snapshot.centers, extra)),
            )
        )


def test_checkpoint_dispatch_covers_all_days_and_guards_resume(run, monkeypatch):
    import ortools

    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import evaluation_dispatch
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.version import check_checkpoint

    with pytest.raises(ValueError, match="선택한 배차"):
        replace(run, dispatch=DispatchSettings("R06", "R5")).prepare(
            environment(routed=True), SETTINGS, 17, False
        )
    args = {"settings": SETTINGS, "checkpoint": run}
    train_mileage(environment(routed=True), steps=3, **args)
    path = ROOT / "step-000000003" / "manifest.json"
    record = json.loads(path.read_bytes())
    assert record["schema"] == 3
    spec = record["spec"]
    custom = spec.pop("dispatch")
    assert custom["routing_preset"] is None and custom["cadence"] == "R1"
    assert custom["routing"]["full_ms"] == 1500
    with pytest.raises(ValueError, match="배차 설정"):
        check_checkpoint(record, "seoul")
    spec["dispatch"] = dict(custom, routing_preset="R02")
    with pytest.raises(ValueError, match="배차 프리셋"):
        check_checkpoint(record, "seoul")
    spec["dispatch"] = custom
    second = spec["inputs"]["days"][str(DAY + timedelta(days=1))]["routes"]
    for change in (
        {"cadence": "R2"},
        {"routing": dict(second["routing"], full_ms=200)},
    ):
        original = second.copy()
        second.update(change)
        with pytest.raises(ValueError, match="차량 배차 조건"):
            check_checkpoint(record, "seoul")
        second.clear()
        second.update(original)
    monkeypatch.setattr(ortools, "__version__", "different")
    with pytest.raises(ValueError, match="OR-Tools"):
        evaluation_dispatch(spec)
    with pytest.raises(ValueError, match="OR-Tools"):
        train_mileage(environment(routed=True), steps=6, resume=True, **args)
    assert not (ROOT / "step-000000006").exists()


def test_checkpoint_replays_saved_vehicle_decisions_even_if_solver_times_out(
    run, monkeypatch
):
    from ai_backend.rebalancing.fieldops import vehicles

    def routed():
        return environment(routed=True, limit=6)

    args = {"settings": SETTINGS, "seed": 17, "checkpoint": run}
    first = routed()
    train_mileage(first, steps=3, **args)
    history = first.dispatch_history.records
    assert any(row["routes"].get("T") for row in history)
    calls = []

    def timeout(*args):
        calls.append(args[6])
        raise TimeoutError

    monkeypatch.setattr(vehicles, "solve", timeout)
    restored = routed()
    train_mileage(restored, steps=3, resume=True, **args)
    assert not calls
    assert restored.dispatch_history.records == history
    np.testing.assert_array_equal(first.current.joined(), restored.current.joined())

    # 복원한 구간을 지나면 새 배차를 계산하며, 대체 경로도 다음 체크포인트에 남긴다.
    continued = routed()
    train_mileage(continued, steps=4, resume=True, **args)
    assert len(calls) == 1 and calls[0].minute == 30
    assert any(row["status"] == "timeout" for row in continued.dispatch_history.records)
    calls.clear()
    again = routed()
    train_mileage(again, steps=4, resume=True, **args)
    assert (
        not calls
        and continued.dispatch_history.records == again.dispatch_history.records
    )


def test_dispatch_replay_rejects_incomplete_or_mismatched_history():
    from ai_backend.rebalancing.engine.dispatch_history import DispatchHistory

    env = environment(routed=True)
    env.reset(seed=12)
    at = env.current.at
    trace = DispatchHistory()
    with pytest.raises(ValueError, match="부족"), trace.replay([]):
        trace.next_saved(at, "C", True)
    row = {"at": at.isoformat(), "center": "C", "full": True}
    with pytest.raises(ValueError, match="센터"), trace.replay([row]):
        trace.next_saved(at, "D", True)
    with pytest.raises(ValueError, match="남았"), trace.replay([row]):
        pass


@pytest.mark.parametrize(
    "old",
    [
        "dbedcc56c7ff61edb9dfa5f3b879a0de8c50ec37756a8dfbe65c919a8a6d086b",
        "3c5eb171c999927049e160032b5d01317e2fdf1d76ab3b3a1be3c34ed5013d4e",
        "32d62bf764360706301a6c855c5769d2e7ad062275578f61265a7f47a7d6c114",
    ],
    ids=["before-optimization", "before-parallel-timing-fix", "before-timing-note"],
)
def test_resume_accepts_verified_ppo_optimization(run, old):
    train_mileage(environment(), steps=3, settings=SETTINGS, checkpoint=run)
    folder = ROOT / "step-000000003"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["spec"]["training_sha256"] = old
    data = json.dumps(manifest).encode()
    (folder / "manifest.json").write_bytes(data)
    (folder / "COMPLETE").write_text(sha256(data).hexdigest(), encoding="ascii")
    _, updates = train_mileage(
        environment(), steps=6, settings=SETTINGS, checkpoint=run, resume=True
    )
    assert sum(update.steps for update in updates) == 6


@pytest.mark.parametrize(
    "change",
    [
        {"training_sha256": "1" * 64},
        {"region": "daejeon"},
        {"predictor_version": "model-c:retrospective"},
        {"mileage_partner": {"policy": "C2"}},
    ],
    ids=[
        "unknown-code",
        "different-region",
        "different-predictor",
        "different-partner",
    ],
)
def test_truck_selection_upgrade_rejects_other_conditions(change):
    from ai_backend.rebalancing.resume_compatibility import (
        _PPO_OPTIMIZATION_HASHES,
        _PPO_WITH_TRUCK_SELECTION,
        normalize_resume_code,
    )

    previous = {
        "code_sha256": "2" * 64,
        "training_sha256": _PPO_OPTIMIZATION_HASHES[0],
        "region": "seoul",
        "policy": {"policy": "T"},
        "predictor_version": "historical",
        "mileage_partner": {"policy": "C"},
    }
    current = {
        **previous,
        "code_sha256": "3" * 64,
        "training_sha256": _PPO_WITH_TRUCK_SELECTION,
    }
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code(previous, {**current, **change})


def test_develop_selection_upgrade_requires_same_training_conditions():
    from ai_backend.rebalancing.resume_compatibility import normalize_resume_code
    from ai_backend.rebalancing.version import code_hash

    # 1f921747의 T는 모델 C와 서울 C2를 이미 선택할 수 있었다.
    previous = {
        "code_sha256": "76d969d549980a96c855191100017756e4bc3e413269256669441ecc38f43f9e",
        "training_sha256": "14493402884d272b011d3e96bb9df1f6795c9652c77125b17a8cc0827b68908e",
        "region": "seoul",
        "policy": {"policy": "T", "version": 6},
        "predictor_version": "model-c:" + "a" * 64,
        "model_period_sha256": "b" * 64,
        "mileage_partner": {"policy": "C2"},
        "ppo": {"epochs": 4},
    }
    current = {
        **previous,
        "code_sha256": code_hash(),
        "training_sha256": code_hash(training_only=True),
    }
    normalized = previous.copy()
    normalize_resume_code(normalized, current)
    assert normalized == current
    for change in (
        {"region": "daejeon"},
        {"policy": {"policy": "T", "version": 7}},
        {"predictor_version": "model-c:" + "c" * 64},
        {"model_period_sha256": "d" * 64},
        {"mileage_partner": {"policy": "C"}},
        {"inputs": {"days": {}}},
        {"rewards": {"approved_points": 1}},
        {"training_sha256": "e" * 64},
    ):
        with pytest.raises(ValueError, match="training_sha256"):
            normalize_resume_code(previous.copy(), {**current, **change})
    for invalid in (
        {"ppo": {"parallel_envs": 2}},
        {"ppo": {"amp_bf16": True}},
        {"model_period_sha256": None},
        {"policy": {"policy": "F"}},
    ):
        with pytest.raises(ValueError, match="training_sha256"):
            normalize_resume_code({**previous, **invalid}, {**current, **invalid})
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code(current.copy(), previous)
    with pytest.raises(ValueError, match="training_sha256"):
        normalize_resume_code({**previous, "training_sha256": "f" * 64}, current)


@pytest.mark.parametrize(
    "width,space",
    [
        (56, ActionSpace.MILEAGE),
        (77, ActionSpace.JOINT),
        (24, ActionSpace.MILEAGE),
        (57, ActionSpace.TRUCK),
    ],
)
def test_batched_network_preserves_value_and_center_context(width, space):
    from ai_backend.rebalancing.mileage_model import (
        ActiveRows,
        JointModel,
        MileageModel,
        TruckModel,
    )

    layout = SlotLayout(("A", "B", "C"), ("C", "D"))
    model_type = {
        ActionSpace.MILEAGE: MileageModel,
        ActionSpace.JOINT: JointModel,
        ActionSpace.TRUCK: TruckModel,
    }[space]
    model = model_type(layout, state_width=width)
    generator = torch.Generator().manual_seed(17)
    rows = []
    for count in (3, 1, 0, 2):
        allowed = torch.rand((count, space.width), generator=generator) > 0.25
        allowed[:, 0] = True
        rows.append(
            ActiveRows(
                torch.rand((count, width), generator=generator),
                torch.arange(count) % 2,
                allowed,
                torch.rand(model.city_mean.shape, generator=generator),
            )
        )
    torch.testing.assert_close(
        model.batch_values(rows), torch.stack([model.value(row) for row in rows])
    )
    active = [row for row in rows if len(row.features)]
    torch.testing.assert_close(
        model.batch_log_probs(active),
        torch.cat([model.log_probs(row) for row in active]),
    )


def test_parallel_episodes_resume_with_same_date_and_rng_state(run, monkeypatch):
    from threading import Barrier

    original = RebalancingEnv.simulate_step
    barrier = Barrier(2, timeout=10)

    def simulate(env, action, **options):
        # 수집이 실제로 두 CPU 작업을 동시에 제출하는지 확인한다.
        if env._max_steps == 2 and env._steps < 2:
            from threading import current_thread

            if current_thread().name.startswith("ThreadPoolExecutor"):
                barrier.wait()
        return original(env, action, **options)

    monkeypatch.setattr(RebalancingEnv, "simulate_step", simulate)
    parallel = replace(SETTINGS, rollout_steps=4, parallel_envs=2)
    expected, reports = train_mileage(environment(limit=2), steps=8, settings=parallel)
    train_mileage(environment(limit=2), steps=4, settings=parallel, checkpoint=run)
    with pytest.raises(ValueError, match="ppo"):
        train_mileage(
            environment(limit=2),
            steps=8,
            settings=replace(parallel, parallel_envs=1),
            checkpoint=run,
            resume=True,
        )
    restored, actual = train_mileage(
        environment(limit=2), steps=8, settings=parallel, checkpoint=run, resume=True
    )
    assert [row.actions for row in actual] == [row.actions for row in reports]
    assert [row.truncated for row in actual] == [2, 2]
    for name, tensor in expected.state_dict().items():
        torch.testing.assert_close(tensor, restored.state_dict()[name], rtol=0, atol=0)


def test_bf16_requires_cuda_and_leaves_checkpoint_absent(run):
    with pytest.raises(ValueError, match="BF16"):
        train_mileage(
            environment(),
            steps=3,
            settings=replace(SETTINGS, amp_bf16=True),
            checkpoint=run,
            device="cpu",
        )
    assert not ROOT.exists()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="BF16을 지원하는 실제 CUDA 장치 필요",
)
def test_bf16_resume_uses_fp32_checkpoint_weights(run):
    settings = replace(SETTINGS, amp_bf16=True)
    train_mileage(
        environment(), steps=3, settings=settings, checkpoint=run, device="cuda"
    )
    with pytest.raises(ValueError, match="ppo"):
        train_mileage(
            environment(),
            steps=6,
            settings=SETTINGS,
            checkpoint=run,
            device="cuda",
            resume=True,
        )
    model, reports = train_mileage(
        environment(),
        steps=6,
        settings=settings,
        checkpoint=run,
        device="cuda",
        resume=True,
    )
    assert len(reports) == 2
    assert all(
        p.dtype == torch.float32 and torch.isfinite(p).all() for p in model.parameters()
    )
    assert load_policy(run.run_id, device="cpu").mean.device.type == "cpu"


@pytest.mark.parametrize("limit", [2, 144])
def test_lightweight_training_step_preserves_observations_and_terminal_reward(limit):
    full, lightweight = environment(limit=limit), environment(limit=limit)
    full.reset(seed=42)
    lightweight.reset(seed=42)
    for _ in range(limit):
        city = lightweight.current
        np.testing.assert_array_equal(
            city.joined(active_only=True), city.joined()[city.active]
        )
        action = np.zeros(len(city.active), dtype=np.int64)
        _, reward, done, cut, info = full.step(action)
        obs, value, terminal, truncated, training = lightweight.simulate_step(
            action, training=True
        )
        assert obs is None
        assert (reward, done, cut) == (value, terminal, truncated)
        assert all(info[key] == item for key, item in training.items())
        if not (terminal or truncated):
            np.testing.assert_array_equal(
                full.current.joined(), lightweight.current.joined()
            )
