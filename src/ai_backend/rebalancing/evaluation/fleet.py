"""합성 센터별로 차량 한 대를 배정해 경로와 실제 처리 결과를 비교한다."""

from collections import Counter, defaultdict
from dataclasses import asdict
from statistics import mean
from time import perf_counter

import ortools

from ..fieldops.routing import Truck, units
from ..fieldops.vehicles import VehicleFleet
from .day import STEPS, run_day


def routed_day(data, predictor, log):
    before = perf_counter()
    points = defaultdict(list)
    for station in data.initial.stations:
        if station.center_id:
            points[station.center_id].append(data.locations[station.station_no])
    depots = {
        key: (mean(p[0] for p in rows), mean(p[1] for p in rows))
        for key, rows in points.items()
    }
    trucks = [Truck(f"{key}-truck", key, point) for key, point in depots.items()]
    fleet = VehicleFleet(trucks, depots, data.locations)
    engine = data.engine(predictor=predictor, vehicles=fleet)
    setup = perf_counter() - before
    result = run_day(engine, mock=False, progress=lambda n: log(f"ortools {n}/{STEPS}"))
    # 같은 방문이 여러 회차에 남을 수 있어 계획 수와 실제 사건 수는 구분한다.
    dispatch = result["dispatch"]
    dispatch["planned_visit_slots"] = dispatch.pop("planned")
    dispatch["completed_visits"] = dispatch["outcomes"].get("applied", 0)
    return {
        **result,
        "scenario": "ortools",
        "setup_seconds": setup,
        "synthetic_depot": "mean_station_coordinates",
        "ortools_version": ortools.__version__,
        "settings": asdict(fleet.settings),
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
            for t in trucks
        ],
        "events": [
            {**asdict(e), "at": e.at.isoformat()}
            for e in sorted(fleet.events, key=lambda e: e.at)
        ],
    }
