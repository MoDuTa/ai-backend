"""센터 한 회차의 탐색·계획 품질. 미배정 잔량은 회차마다 다시 관측된다."""

from collections import Counter
from dataclasses import replace
from itertools import chain
from math import ceil
from statistics import mean, pstdev
from time import perf_counter

from ..fieldops.routing import feasible_prefix, physical_stops, within_shift
from ..fieldops.snapshot import DispatchInput


def _quantities(case, routes):
    """DispatchCheck와 같이 지점별 현재 요청에서 같은 방향의 배정량만 뺀다."""
    delivery, pickup = Counter(), Counter()
    damaged = 0
    # 교대 등으로 이번 탐색에서 빠진 차량의 확정 방문도 한 번만 반영한다.
    for v in chain(case.held, *routes.values()):
        delivery[v.station_no] += v.delivery
        pickup[v.station_no] += v.pickup
        damaged += v.damaged
    requested, unassigned = Counter(), Counter()
    for key, need in case.needs.items():
        kind = "urgent" if need.source == "emergency" else "normal"
        requested[kind] += need.delivery + need.pickup
        unassigned[kind] += max(0, need.delivery - delivery[key]) + max(
            0, need.pickup - pickup[key]
        )
    requested["damaged"] = sum(
        v.damaged for v in chain(case.held, case.pending, *case.previous.values())
    )
    unassigned["damaged"] = requested["damaged"] - damaged
    return requested, unassigned


def measure(case, routes, status, stats, elapsed_ms):
    cfg = case.settings
    requested, unassigned = _quantities(case, routes)
    checks = Counter()
    durations = []
    stops = []
    for truck in case.trucks:
        key = truck.truck_id
        old = case.previous[key]
        route = routes[key]
        checks["changed_routes"] += route != truck.route
        checks["capacity_violations"] += feasible_prefix(truck, route) != route
        checks["shift_violations"] += (
            within_shift(truck, route, case.at, case.locations, case.depot, cfg)
            != route
        )
        checks["protection_violations"] += bool(
            old and (old[0].started or old[0].imminent) and route[:1] != old[:1]
        )
        checks["cooldown_violations"] += sum(
            truck.skipped_until.get(v.station_no, case.at) > case.at for v in route
        )
        previous = truck.position
        duration = 0
        groups = physical_stops(route)
        checks["stops"] += len(groups)
        checks["tasks"] += len(route)
        for group in groups:
            stops.append(
                {
                    "truck": key,
                    "station": group[0].station_no,
                    "ids": [v.visit_id for v in group],
                }
            )
        for i, v in enumerate((*route, None)):
            destination = case.locations[v.station_no] if v else case.depot
            meters = cfg.distance(previous, destination)
            checks["planned_m"] += meters
            duration += cfg.travel(meters)
            if v:
                carry = i == 0 and truck.route and v.visit_id == truck.route[0].visit_id
                duration += cfg.service_time(
                    v,
                    truck.service_left if carry else None,
                    route[i - 1].station_no if i else None,
                )
            previous = destination
        durations.append(duration)
    for kind in ("urgent", "damaged", "normal"):
        checks[f"{kind}_requested"] = requested[kind]
        checks[f"{kind}_unassigned"] = unassigned[kind]
    search = stats.get("search_ms")
    return {
        "center": case.center,
        "at": case.at.isoformat(),
        "full": case.full,
        "status": status,
        "elapsed_ms": elapsed_ms,
        "other_ms": elapsed_ms - (search or 0),
        "search_ms": search,
        "setup_ms": stats.get("setup_ms"),
        "over_limit": search is not None and search >= cfg.time_limit_ms(case.full),
        "workload_std_s": pstdev(durations) if durations else None,
        "max_duration_s": max(durations, default=0),
        **stats,
        **checks,
        "visits": stops,
    }


def replay(raw, settings):
    case = DispatchInput.loads(raw)
    case = replace(case, settings=case.strategy(settings))
    stats = {}
    start = perf_counter()
    routes, status = case.plan(case.settings, stats=stats)
    return measure(case, routes, status, stats, (perf_counter() - start) * 1000)


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "total": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "total": sum(values),
        "mean": mean(values),
        "p50": values[ceil(0.5 * len(values)) - 1],
        "p95": values[ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


def summarize(rows):
    statuses = Counter(row["status"] for row in rows)
    attempts = sum(
        row["search_ms"] is not None
        or row["status"] in ("timeout", "solver_error", "no_solution")
        for row in rows
    )
    failures = sum(statuses[k] for k in ("timeout", "solver_error", "no_solution"))
    totals = {
        key: sum(row.get(key, 0) for row in rows)
        for key in (
            "planned_m",
            "changed_routes",
            "stops",
            "tasks",
            "nodes",
            "excluded_units",
            "capacity_violations",
            "shift_violations",
            "protection_violations",
            "cooldown_violations",
            "over_limit",
            "urgent_requested",
            "normal_requested",
            "damaged_requested",
            "urgent_unassigned",
            "normal_unassigned",
            "damaged_unassigned",
        )
    }
    return {
        **totals,
        "statuses": dict(statuses),
        "failures": failures,
        "attempts": attempts,
        "failure_rate": failures / attempts if attempts else None,
        "timeout_rate": statuses["timeout"] / attempts if attempts else None,
        **{
            key: distribution(row[key] for row in rows)
            for key in (
                "search_ms",
                "setup_ms",
                "elapsed_ms",
                "other_ms",
                "workload_std_s",
                "max_duration_s",
            )
        },
        **{
            label: distribution(row["search_ms"] for row in rows if row["full"] == full)
            for label, full in (("full_ms", True), ("partial_ms", False))
        },
    }
