"""같은 지역·날짜·시민 시드에서 A~G를 동일한 초기 상태로 실행한다."""

from collections import Counter
from dataclasses import replace

import ortools

from ..engine import CitizenResponse, MileageLimits
from ..experiment_settings import DEFAULT_EXPERIMENT
from ..policies import ForecastMileage, NoMileage
from .day import run_day
from .dispatch import mock_network
from .fleet import routed_engine
from .preflight import coverage
from .request_samples import PAIRS, RequestIndex, RequestSample, matched

# 화면에서 불러오는 프리셋과 일괄 검증의 예측기·정책·배차 주기를 일치시킨다.
PRESETS = {
    "A": ("average", "none", 0),
    "B": ("average", "none", 10),
    "C": ("average", "rule", 10),
    "D": ("model-c", "rule", 10),
    "E": ("model-c", "E", 10),
    "F": ("model-c", "F", 10),
    "G": ("model-c", "E", 5),
}


def regional_presets(area):
    """타슈 E는 B·C와 동일한 과거 평균과 10분 규칙 배차를 사용한다."""
    if area.mileage_only:
        return {key: PRESETS[key] for key in "ABC"} | {"E": ("average", "E", 10)}
    return PRESETS


def scenario_engine(
    data,
    predictor,
    policy,
    minutes,
    response,
    limits,
    experiment=DEFAULT_EXPERIMENT,
    *,
    routing_override=None,
    dispatch=None,
):
    """모든 시나리오에 같은 합성 권역을 적용한다. A에서도 센터별 지표를 유지한다."""
    common = {
        "response": response,
        "mileage_seed": response.seed,
        "mileage_limits": limits,
        "policy": policy,
    }
    if not minutes:
        empty = tuple(
            replace(c, active_trucks=0, free_slots=0) for c in data.initial.centers
        )
        baseline = replace(data, initial=replace(data.initial, centers=empty))
        return baseline.engine(
            predictor=predictor, lead_minutes=experiment.lead_minutes, **common
        ), None
    return routed_engine(
        data,
        predictor,
        midpoint_dispatch=minutes == 5,
        experiment=experiment,
        routing_override=routing_override,
        dispatch=dispatch,
        **common,
    )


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
    experiment=DEFAULT_EXPERIMENT,
    intercept=-1.5,
    log=print,
):
    if limits.city_monthly is None or any(
        x is None for x in (average, supervised, mileage, joint)
    ):
        raise ValueError(
            "A~G에는 두 예측기, E·F 정책과 지역 월 예산이 모두 필요합니다."
        )
    network = mock_network(data.initial, data.locations, centers)
    routed = replace(data, initial=network)
    predictors = {"average": average, "model-c": supervised}
    policies = {
        "none": NoMileage(),
        "rule": ForecastMileage(),
        "E": mileage,
        "F": joint,
    }
    requests = RequestIndex(routed)
    samples = {}
    results = {}
    signatures = {}
    for name, (predictor, policy, minutes) in PRESETS.items():
        log(f"{data.initial.at.date()} / {seed} / {name}")
        engine, fleet = scenario_engine(
            routed,
            predictors[predictor],
            policies[policy],
            minutes,
            CitizenResponse(seed=seed, intercept=intercept),
            limits,
            experiment,
        )
        signatures[name] = engine.input_signature()
        sample = samples[name] = RequestSample(requests)
        result = run_day(
            engine,
            mock=False,
            include_stations=True,
            weights=experiment.weights,
            on_step=sample.collect,
        )
        result["requests"] = sample.summary(result)
        result["scenario"] = name
        # 계획 수에는 10분 결정 시점에 남아 있던 방문만 들어간다.
        result["dispatch"]["planned_at_10min"] = result["dispatch"].pop("planned")
        reports = fleet.reports if fleet else []
        metrics = fleet.metrics if fleet else Counter()
        result["operations"] = {
            "dispatch_checks": len({r.at for r in reports}),
            "shifts": fleet.shift_report() if fleet else None,
            "center_status": dict(Counter(r.status for r in reports)),
            "over_time_limit": sum(r.over_budget for r in reports),
            "unassigned_units": sum(r.unassigned for r in reports),
            "cancellations": metrics["cancelled_visits"],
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
    available = coverage(data, data.region)
    return {
        "inventory_coverage": available["measured"] or available["synthetic"],
        "date": network.at.date().isoformat(),
        "citizen_seed": seed,
        "inputs": data.summary(),
        "ortools": ortools.__version__,
        "signatures": signatures,
        "districts": data.districts,
        "centers": {s.station_no: s.center_id for s in network.stations},
        "model_c": getattr(supervised, "metadata", {}),
        "scenarios": results,
        "matched": {f"{a}-{b}": matched(samples[a], samples[b]) for a, b in PAIRS},
    }
