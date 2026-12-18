"""한 날짜·한 시민 시드에 서울 A~G를 동일한 초기 상태에서 각각 실행한다."""

from collections import Counter
from dataclasses import replace

import ortools

from ..engine import CitizenResponse, MileageLimits
from ..policies import ForecastMileage, NoMileage
from .day import run_day
from .dispatch import mock_network
from .fleet import routed_engine


def run_cases(
    data,
    average,
    supervised,
    mileage,
    joint,
    *,
    seed: int,
    limits: MileageLimits,
    centers=6,
    log=print,
):
    if limits.city_daily is None or any(
        x is None for x in (average, supervised, mileage, joint)
    ):
        raise ValueError(
            "A~G에는 두 예측기, E·F 정책과 서울 일 예산이 모두 필요합니다."
        )
    network = mock_network(data.initial, data.locations, centers)
    routed = replace(data, initial=network)
    empty = tuple(replace(c, active_trucks=0, free_slots=0) for c in network.centers)
    baseline = replace(data, initial=replace(network, centers=empty))
    common = {
        "response": CitizenResponse(seed=seed),
        "mileage_seed": seed,
        "mileage_limits": limits,
    }
    results = {}
    signatures = {}
    for name, predictor, policy in (
        ("A", average, NoMileage()),
        ("B", average, NoMileage()),
        ("C", average, ForecastMileage()),
        ("D", supervised, ForecastMileage()),
        ("E", supervised, mileage),
        ("F", supervised, joint),
        ("G", supervised, mileage),
    ):
        log(f"{data.initial.at.date()} / {seed} / {name}")
        if name == "A":
            engine = baseline.engine(predictor=predictor, policy=policy, **common)
            fleet = None
        else:
            engine, fleet = routed_engine(
                routed,
                predictor,
                policy=policy,
                midpoint_dispatch=name == "G",
                **common,
            )
        signatures[name] = engine.input_signature()
        result = run_day(engine, mock=False, include_stations=True)
        result["scenario"] = name
        # 계획 수에는 10분 결정 시점에 남아 있던 방문만 들어간다.
        result["dispatch"]["planned_at_10min"] = result["dispatch"].pop("planned")
        reports = fleet.reports if fleet else []
        metrics = fleet.metrics if fleet else Counter()
        result["operations"] = {
            "dispatch_checks": len({r.at for r in reports}),
            "center_status": dict(Counter(r.status for r in reports)),
            "over_time_limit": sum(r.over_budget for r in reports),
            "unassigned_units": sum(r.unassigned for r in reports),
            "cancellations": sum(e.kind == "cancel" for e in fleet.events)
            if fleet
            else 0,
            "cancelled_m": metrics["cancelled_m"],
            "distance_m": metrics["distance_m"],
            "vehicle_totals": dict(metrics),
        }
        score = result["reward"]["seoul"]
        if (
            result["balance_error"]
            or round(score["distance_km"] * 1000) != metrics["distance_m"]
        ):
            raise RuntimeError(
                f"{name} 자전거 수량 또는 차량 주행거리 집계가 일치하지 않습니다."
            )
        results[name] = result
        del engine, fleet
    return {
        "date": network.at.date().isoformat(),
        "citizen_seed": seed,
        "inputs": data.summary(),
        "ortools": ortools.__version__,
        "signatures": signatures,
        "districts": data.districts,
        "centers": {s.station_no: s.center_id for s in network.stations},
        "model_c": getattr(supervised, "metadata", {}),
        "scenarios": results,
    }
