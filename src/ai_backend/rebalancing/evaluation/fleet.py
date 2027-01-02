"""합성 센터별로 차량을 배정해 경로와 실제 처리 결과를 비교한다."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from statistics import mean
from time import perf_counter

import ortools

from ..contracts import DemandPredictor
from ..engine import CitizenResponse, MileageLimits
from ..experiment_settings import DEFAULT_EXPERIMENT
from ..fieldops.routing import Truck
from ..fieldops.routing_settings import (
    CAPACITY,
    DispatchCadence,
    DispatchSettings,
    RoutingSettings,
    units,
)
from ..fieldops.seoul_depot import SeoulDepot, SeoulFleet
from ..fieldops.shifts import EMERGENCY_PERCENT, REGIONAL_SHIFTS
from ..fieldops.supply import FleetPlan
from ..fieldops.vehicles import VehicleFleet
from ..policies import ForecastMileage, NoMileage, RiskRule
from .day import STEPS, ratio, run_day
from .dispatch import mock_network


def _dispatch_settings(dispatch, routing_preset, routing_override) -> DispatchSettings:
    if dispatch is None:
        return DispatchSettings(routing_preset, routing_override=routing_override)
    if (
        not isinstance(dispatch, DispatchSettings)
        or routing_preset is not None
        or routing_override is not None
    ):
        raise ValueError("공통 배차 설정과 기존 배차 인자를 함께 지정할 수 없습니다.")
    return dispatch


def routed_engine(
    data,
    predictor,
    *,
    experiment=DEFAULT_EXPERIMENT,
    dispatch: DispatchSettings | None = None,
    routing_preset: str | None = None,
    routing_override: RoutingSettings | None = None,
    fleet_plan: FleetPlan | None = None,
    seoul_depot: SeoulDepot | None = None,
    continuation=None,
    **components,
):
    """하루 평가와 학습 환경의 초기 차량·차고지 조건을 동일하게 구성한다."""
    operating = components.get("operating_day") is not None
    if operating:
        from ..fieldops.routing_settings import TASHU_DISPATCH

        if fleet_plan is None:
            fleet_plan = FleetPlan.tashu(data)
        if dispatch is None and routing_preset is None and routing_override is None:
            dispatch = TASHU_DISPATCH
        if (
            experiment.speed_kmh != 20
            or experiment.service_seconds != 60
            or components.get("midpoint_dispatch")
            or seoul_depot is not None
        ):
            raise ValueError("대전 운영일은 20km/h·60초·10분 회차를 사용합니다.")
    if bool(fleet_plan and fleet_plan.tashu_roster) != operating:
        raise ValueError("대전 운영일과 외삼동 편성은 함께 지정하세요.")
    dispatch = _dispatch_settings(dispatch, routing_preset, routing_override)
    if operating and not (
        dispatch.routing_preset == "T08"
        or (
            dispatch.routing_preset == "R02"
            and dispatch.cadence == "R1"
            and isinstance(components.get("policy"), ForecastMileage)
        )
    ):
        raise ValueError("대전 운영일 배차 설정을 확인하세요.")
    if components.get("midpoint_dispatch") and dispatch.cadence != DispatchCadence.R1:
        raise ValueError("5분 중간 점검은 기본 10분 배차에서만 지원합니다.")
    if fleet_plan is not None:
        data = fleet_plan.prepare(data)
        depots = dict(fleet_plan.depots)
        trucks = [
            Truck(f"{key}-truck-{i:02d}", key, depots[key])
            for key, count in fleet_plan.owned.items()
            for i in range(1, count + 1)
        ]
    else:
        data, depots, trucks = _uniform_fleet(data, experiment.trucks_per_center)
    settings = replace(
        dispatch.routing,
        speed_kmh=experiment.speed_kmh,
        service_seconds=experiment.service_seconds,
        emergency_percent=EMERGENCY_PERCENT[data.region],
    )
    if seoul_depot is not None:
        data = seoul_depot.prepare(data, fleet_plan)
        settings = seoul_depot.routing(settings)
    fleet = (SeoulFleet if seoul_depot is not None else VehicleFleet)(
        trucks,
        depots,
        data.locations,
        settings,
        schedule=REGIONAL_SHIFTS[data.region],
        cadence=dispatch.cadence,
        fleet_plan=fleet_plan,
        **({"depot": seoul_depot} if seoul_depot is not None else {}),
    )
    if continuation is not None:
        data = continuation.prepare(data, fleet)
    engine = data.engine(
        predictor=predictor,
        vehicles=fleet,
        lead_minutes=experiment.lead_minutes,
        **components,
    )
    if continuation is not None:
        continuation.restore(engine)
    return engine, fleet


def _uniform_fleet(data, count):
    """기존 A~G 및 경로 비교의 균일 차량 구성과 차량 ID를 보존한다."""
    points = defaultdict(list)
    for station in data.initial.stations:
        if station.center_id:
            points[station.center_id].append(data.locations[station.station_no])
    depots = {
        key: (mean(p[0] for p in rows), mean(p[1] for p in rows))
        for key, rows in points.items()
    }
    if count != 1:
        centers = tuple(
            replace(c, active_trucks=count, free_slots=count * CAPACITY)
            for c in data.initial.centers
        )
        data = replace(data, initial=replace(data.initial, centers=centers))
    trucks = [
        Truck(f"{key}-truck" if i == 1 else f"{key}-truck-{i}", key, point)
        for key, point in depots.items()
        for i in range(1, count + 1)
    ]
    return data, depots, trucks


def routed_day(
    data,
    predictor,
    log,
    *,
    experiment=DEFAULT_EXPERIMENT,
    dispatch: DispatchSettings | None = None,
    routing_preset: str | None = None,
    routing_override: RoutingSettings | None = None,
    **components,
):
    before = perf_counter()
    if components.get("operating_day") and not any(
        (dispatch, routing_preset, routing_override)
    ):
        from ..fieldops.routing_settings import TASHU_DISPATCH

        dispatch = TASHU_DISPATCH
    dispatch = _dispatch_settings(dispatch, routing_preset, routing_override)
    engine, fleet = routed_engine(
        data,
        predictor,
        experiment=experiment,
        dispatch=dispatch,
        **components,
    )
    setup = perf_counter() - before
    result = run_day(
        engine,
        mock=False,
        weights=experiment.weights,
        progress=lambda n: log(f"ortools {n}/{STEPS}"),
    )
    # 같은 방문이 여러 회차에 남을 수 있어 계획 수와 실제 사건 수는 구분한다.
    totals = result["dispatch"]
    totals["planned_visit_slots"] = totals.pop("planned")
    totals["completed_visits"] = fleet.metrics["completed_visits"]
    if (
        round(result["reward"]["seoul"]["distance_km"] * 1000)
        != fleet.metrics["distance_m"]
    ):
        raise RuntimeError("보상에 반영한 주행거리와 차량별 이동 합계가 다릅니다.")
    return {
        **result,
        "scenario": "ortools",
        "setup_seconds": setup,
        "synthetic_depot": (
            "mean_station_coordinates"
            if fleet.fleet_plan is None
            else fleet.fleet_plan.source
            if fleet.fleet_plan.simulated
            else None
        ),
        "ortools_version": ortools.__version__,
        "routing_preset": dispatch.routing_preset,
        "dispatch_cadence": fleet.cadence.value,
        "dispatch_rounds": dict(fleet.dispatch_rounds),
        "settings": asdict(fleet.settings),
        "shifts": fleet.shift_report(),
        "travel_and_handling": dict(fleet.metrics),
        "center_status": dict(Counter(r.status for r in fleet.reports)),
        "over_budget_count": sum(r.over_budget for r in fleet.reports),
        "centers": [{**asdict(r), "at": r.at.isoformat()} for r in fleet.reports],
        "vehicles": [
            {
                "id": t.truck_id,
                "normal": t.normal,
                "damaged": t.damaged,
                "returning": t.returning,
                "pending_units": sum(units(v) for v in t.route),
                "unfinished_leg_m": t.leg_m,
            }
            for t in fleet.trucks.values()
        ],
        "events": [
            {**asdict(e), "at": e.at.isoformat()}
            for e in sorted(fleet.events, key=lambda e: e.at)
        ],
    }


def compare_policies(
    data,
    average: DemandPredictor,
    *,
    supervised: DemandPredictor | None = None,
    risk_rule: RiskRule = RiskRule.SAFETY,
    shorten_ranges: bool = True,
    centers: int = 6,
    seed: int = 42,
    limits: MileageLimits | None = None,
    log=print,
) -> dict:
    """같은 서울 입력에 합성 권역을 한 번만 붙인다. D에는 외부 예측기를 명시해야 한다."""
    network = mock_network(data.initial, data.locations, centers)
    routed = replace(data, initial=network)
    # A도 B와 같은 기준으로 불균형 시간을 평가하되 차량은 두지 않는다.
    empty = tuple(replace(c, active_trucks=0, free_slots=0) for c in network.centers)
    baseline = replace(data, initial=replace(network, centers=empty))
    common = {
        "shorten_ranges": shorten_ranges,
        "response": CitizenResponse(seed=seed),
        "mileage_limits": limits,
        "mileage_seed": seed,
    }
    log("A 미지급 · 트럭 없음")
    engine = baseline.engine(predictor=average, policy=NoMileage(), **common)
    scenarios = {"A": run_day(engine, mock=False)}
    del engine
    for name, predictor in (
        ("B", average),
        ("C", average),
        ("D", supervised),
    ):
        if predictor is None:
            continue
        audit = Counter()
        policy = NoMileage() if name == "B" else ForecastMileage(risk_rule, audit=audit)
        log(f"{name} {type(policy).__name__} · {type(predictor).__name__}")
        scenarios[name] = routed_day(routed, predictor, log, policy=policy, **common)
        if name != "B":
            scenarios[name]["rule_decisions"] = {
                **audit,
                "fallback_rate": ratio(audit["fallback"], audit["eligible"]),
                "deferred_rate": ratio(audit["deferred"], audit["eligible"]),
            }
    return {
        "inputs": data.summary(),
        "seed": seed,
        "synthetic_centers": centers,
        "average_predictor": type(average).__name__,
        "risk_rule": RiskRule(risk_rule).value,
        "shorten_ranges": shorten_ranges,
        "supervised_predictor": type(supervised).__name__
        if supervised is not None
        else None,
        "scenarios": scenarios,
    }
