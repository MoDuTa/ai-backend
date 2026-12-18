"""두 시나리오의 10분 단위 진단과 정각 실측 기반의 독립 평가."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from math import sqrt
from time import perf_counter

from ..contracts import DemandPredictor, NetworkSnapshot
from ..engine import BikeBalance, EventKind, Outcome, SimulationEngine
from ..engine.core import STEP, planning_period
from ..engine.inventory import cumulative_net
from .dispatch import schedule_visits

STEPS = timedelta(days=1) // STEP


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _balance(balance: BikeBalance) -> dict:
    return {**asdict(balance), "total": balance.total, "net_inflow": balance.net_inflow}


def _attempts(outcomes: Counter) -> dict:
    attempts = outcomes.total()
    failed = attempts - outcomes[Outcome.APPLIED]
    return {
        "attempts": attempts,
        "failures": failed,
        "failure_rate": ratio(failed, attempts),
        "outcomes": dict(outcomes),
    }


def run_day(
    engine: SimulationEngine,
    *,
    mock: bool,
    progress: Callable[[int], None] | None = None,
) -> dict:
    """초기 상태와 집계값만 보관하고 단계별 대형 스냅샷은 누적하지 않는다."""
    start = engine.snapshot
    if start.at.hour or start.at.minute:
        raise ValueError("하루 실행은 한국 시간 자정부터 시작합니다.")
    initial = engine.balance
    rentals, returns, retry, trucks = Counter(), Counter(), Counter(), Counter()
    ranges = Counter()
    controls = Counter()
    ready = sum(
        s.operating and s.inventory is not None and s.capacity > 0
        for s in start.stations
    )
    planning = execution = 0.0
    begin = perf_counter()
    for index in range(STEPS):
        before = perf_counter()
        plan = engine.plan()
        if mock:
            controls["visits"] += schedule_visits(engine)
        else:
            controls["visits"] += sum(len(tasks) for tasks in plan.by_center.values())
        planned = perf_counter()
        result = engine.step()
        planning += planned - before
        execution += perf_counter() - planned
        observation = plan.decision.observation
        controls["forecasts"] += len(observation.projections)
        controls["with_range"] += len(
            observation.projections.keys() & observation.ranges.keys()
        )
        if observation.snapshot.at == planning_period(observation.snapshot.at):
            ranges.update(observation.range_status.values())
            controls["plans"] += 1
            controls["long"] += sum(
                p.after_120m is not None for p in observation.projections.values()
            )

        for event in result.events:
            if event.kind is EventKind.TRUCK:
                trucks[event.outcome] += 1
                if event.outcome is Outcome.APPLIED:
                    change = (event.after or 0) - (event.before or 0)
                    controls["delivered"] += max(0, change)
                    controls["picked_up"] += max(0, -change)
            elif event.kind is EventKind.RENTAL:
                rentals[event.outcome] += 1
            elif event.retry:
                retry[event.outcome] += 1
            else:
                returns[event.outcome] += 1
        if progress and (index + 1) % 36 == 0:
            progress(index + 1)

    elapsed = perf_counter() - begin
    if engine.snapshot.at != start.at + timedelta(days=1):
        raise RuntimeError("다음 날 자정까지 실행하지 못했습니다.")
    if mock and trucks.total() != controls["visits"]:
        raise RuntimeError("모의 배차 요청과 차량 처리 건수가 다릅니다.")
    return {
        "scenario": "mock_dispatch" if mock else "no_truck",
        "steps": STEPS,
        "stations": len(start.stations),
        "centers": len(start.centers),
        "trucks": sum(c.active_trucks or 0 for c in start.centers),
        "elapsed_seconds": elapsed,
        "steps_per_second": STEPS / elapsed,
        "planning_seconds": planning,
        "execution_seconds": execution,
        "coverage": {
            "initialized": ready,
            "decision_slots": ready * STEPS,
            "forecast_60m": controls["forecasts"],
            "forecast_60m_rate": ratio(controls["forecasts"], ready * STEPS),
            "forecast_and_range": controls["with_range"],
            "forecast_and_range_rate": ratio(controls["with_range"], ready * STEPS),
            "full_plans": controls["plans"],
            "forecast_120m": controls["long"],
            "forecast_120m_rate": ratio(controls["long"], ready * controls["plans"]),
            "range_status_all_stations": dict(ranges),
        },
        "first_rental": _attempts(rentals),
        "first_return": _attempts(returns),
        "retry": _attempts(retry),
        "dispatch": {
            "planned": controls["visits"],
            "outcomes": dict(trucks),
            "picked_up": controls["picked_up"],
            "delivered": controls["delivered"],
        },
        "initial": _balance(initial),
        "final": _balance(engine.balance),
        "balance_error": engine.balance.total
        - initial.total
        - engine.balance.net_inflow
        + initial.net_inflow,
    }


def score_hourly(
    initial: NetworkSnapshot,
    predictor: DemandPredictor,
    hourly: Mapping[datetime, Mapping[str, int]],
) -> dict:
    """각 정각의 실측 재고에서 출발한다. 다음 정각 실측은 오차 계산에만 쓴다."""
    eligible = tuple(s for s in initial.stations if s.operating and s.capacity > 0)
    pairs = samples = 0
    stations = set()
    absolute = Counter()
    squared = Counter()
    for hour in range(24):
        at = initial.at + timedelta(hours=hour)
        current, actual = hourly.get(at, {}), hourly.get(at + timedelta(hours=1), {})
        # 모의 재고와 섞지 않고, 다음 실측의 존재 여부도 예측기에는 전달하지 않는다.
        snapshot = NetworkSnapshot(
            at,
            tuple(
                replace(s, inventory=current.get(s.station_no), neighbor_ids=())
                for s in eligible
            ),
            initial.centers,
        )
        forecasts = predictor.predict(snapshot, full_plan=False)
        for station in eligible:
            key = station.station_no
            if key not in current or key not in actual:
                continue
            pairs += 1
            if key not in forecasts:
                continue
            samples += 1
            stations.add(key)
            delta = cumulative_net(forecasts[key])[2]
            for model, prediction in (
                ("persistence", current[key]),
                ("historical_average", current[key] + delta),
            ):
                error = prediction - actual[key]
                absolute[model] += abs(error)
                squared[model] += error**2
    return {
        "eligible_station_hours": len(eligible) * 24,
        "observed_pairs": pairs,
        "common_samples": samples,
        "stations_with_samples": len(stations),
        "station_coverage": ratio(len(stations), len(eligible)),
        "slot_coverage": ratio(samples, len(eligible) * 24),
        "observed_pair_coverage": ratio(samples, pairs),
        "metrics": {
            name: {
                "mae": absolute[name] / samples if samples else None,
                "rmse": sqrt(squared[name] / samples) if samples else None,
            }
            for name in ("historical_average", "persistence")
        },
    }
