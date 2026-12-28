"""벤치마크 프로세스 안에서만 Gym·PPO와 고정 배차 문제를 측정한다."""

import itertools
from copy import deepcopy
from dataclasses import replace
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np

from ai_backend.rebalancing.fieldops import routing, vehicles


def route_probe(engine, meter, stack):
    # 첫 전체 배차에서 실제 후보가 가장 많은 센터 하나를 복사해 매번 같은 문제를 푼다.
    cases = []
    original = vehicles.solve

    def capture(*args):
        cases.append(deepcopy(args))
        return original(*args)

    with patch.object(vehicles, "solve", capture):
        engine.plan()
    case = max(cases, key=lambda a: len(a[1]))
    trucks, requests, previous, points, depot, urgent, _, _, settings = case
    if not requests or any(previous.values()):
        raise ValueError("빈 초기 경로와 작업 후보가 필요합니다.")
    meter.totals.update(
        candidates=len(requests), requested=sum(map(routing.units, requests))
    )
    results = []
    real = routing.pywrapcp.RoutingModel.SolveWithParameters

    def first(model, params):
        params.solution_limit = 1
        return real(model, params)

    for i, limit in enumerate([10000, 1000, 500, 100, 50, 10, 100], 1):
        name = f"OR{i:02d}"
        args = deepcopy(case[:-1])
        if i == 7:
            stack.enter_context(
                patch.object(
                    routing.pywrapcp.RoutingModel, "SolveWithParameters", first
                )
            )
        start = clock()
        try:
            with meter.section(name):
                routes = routing.solve(*args, replace(settings, full_ms=limit))
        except routing.RoutingFailure:
            meter.totals[name + "_failed"] += 1
            results.append(clock() - start)
            continue
        results.append(clock() - start)
        for truck in trucks:
            visits = routes[truck.truck_id]
            if routing.feasible_prefix(truck, visits) != visits:
                raise RuntimeError("적재 위반")
            path = [truck.position, *(points[v.station_no] for v in visits), depot]
            meter.totals[name + "_meters"] += sum(
                settings.distance(a, b) for a, b in itertools.pairwise(path)
            )
            meter.totals[name + "_units"] += sum(map(routing.units, visits))
            meter.totals[name + "_urgent"] += sum(
                routing.units(v) for v in visits if v.station_no in urgent
            )
    return results


def advanced(args, data, mode, meter, factory, stack):
    if mode == "or":
        return route_probe(factory(args.day, args.seed), meter, stack)
    from ai_backend.rebalancing.contracts import (
        Mileage,
        StationAction,
        TruckIntervention,
    )
    from ai_backend.rebalancing.experiment_settings import Experiment
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.joint_policy import ActionSpace
    from ai_backend.rebalancing.observations import SlotLayout

    # Gym은 reset seed에서 별도 시민 시드를 뽑는다. 타 모드와 같은 시민 시드를 명시한다.
    layout = SlotLayout.union([data.initial])
    env = RebalancingEnv(
        [args.day],
        layout,
        lambda day, _: factory(day, args.seed),
        experiment=Experiment(lead_minutes=args.lead_minutes),
        state_width=getattr(args, "state_width", 56),
    )
    stack.callback(env.close)
    fixed_id = ActionSpace.JOINT.action_id(
        StationAction(Mileage.RETURN_100, TruckIntervention.HALF)
    )
    meter.wrap(stack, RebalancingEnv, "_observe", "B09")
    if mode == "08":
        import torch

        from ai_backend.rebalancing.mileage_model import JointModel
        from ai_backend.rebalancing.mileage_training import (
            PPOSettings,
            _collect,
            _update,
        )

        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        rng = torch.Generator().manual_seed(args.seed)
        model = JointModel(layout, state_width=env.state_width).to(args.device)
        cuda = args.device == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        settings = PPOSettings(rollout_steps=args.steps, batch_size=min(8, args.steps))
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
        samples = []
        # 하루 전체 측정에서는 지급 없는 1일 통계를 한 번 구하고 반복마다 같은 값으로 시작한다.
        if args.steps == 144:
            from ai_backend.rebalancing.mileage_training import _calibrate

            if not hasattr(args, "calibration"):
                start = clock()
                _calibrate(env, model, args.seed)
                args.calibration = {
                    k: v.clone() for k, v in model.normalization_buffers().items()
                }
                args.calibration_seconds = clock() - start
                meter.times.clear()
                meter.calls.clear()
                meter.totals.clear()
            for name, dest in model.normalization_buffers().items():
                dest.copy_(args.calibration[name])
            meter.totals["calibration_seconds_once"] = args.calibration_seconds
        meter.wrap(stack, JointModel, "log_probs", "actor")
        meter.wrap(stack, JointModel, "value", "critic")
    with meter.section("B02"):
        env.reset(seed=args.seed)
    times = []
    utilization = []
    for _ in range(args.steps):
        meter.decision(env.current)
        start = clock()
        if mode == "08":
            samples.append(_collect(env, model, rng))
            if cuda:
                torch.cuda.synchronize()
                try:
                    utilization.append(torch.cuda.utilization())
                except (ImportError, RuntimeError, ModuleNotFoundError):
                    pass
        else:
            # 고정 공동 행동. 허용되는 지점에서 반납 100·50%를 요청한다.
            action = np.where(
                env.action_masks().reshape(-1, ActionSpace.JOINT.width)[:, fixed_id],
                fixed_id,
                0,
            )
            env.step(action)
        times.append(clock() - start)
    if mode == "08":
        next_value = samples[-1].boundary_value
        if next_value is None:
            with torch.no_grad():
                rows = model.active_rows(env.current)
                next_value = model.value(rows).item()
        # 업데이트 재호출 중의 actor·critic 시간까지 B17에 합산한다.
        before = meter.times.copy()
        with meter.section("B17"):
            report = _update(model, optimizer, samples, next_value, settings, rng)
            if cuda:
                torch.cuda.synchronize()
                meter.totals["peak_torch_allocated_bytes"] = (
                    torch.cuda.max_memory_allocated()
                )
                if utilization:
                    meter.totals["gpu_pct_sample"] = float(np.mean(utilization))
        for key in ("actor", "critic"):
            meter.times["B17"] += meter.times[key] - before[key]
            meter.times[key] = before[key]
        meter.totals["trained_actions"] = sum(report.actions) - report.forced_actions
        meter.totals["forced_actions"] = report.forced_actions
        meter.totals["actor_steps"] = report.advantages.times
        meter.totals["terminated"] = report.terminated
        meter.totals["truncated"] = report.truncated
        if report.policy_epochs:
            meter.totals["final_kl"] = report.policy_epochs[-1].mean
            meter.totals["mean_entropy"] = report.entropy
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=args.out) as temp:
            path = Path(temp) / "probe.pt"
            with meter.section("weights_io"):
                torch.save((model.state_dict(), optimizer.state_dict()), path)
            meter.totals["checkpoint_bytes"] = path.stat().st_size
    return times
