"""서울 전체 요청의 로컬 HTTP·모의 발행·Python 배차 시간을 따로 측정한다."""

import argparse
import asyncio
import itertools
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx
from pydantic import TypeAdapter

from ai_backend.rebalancing.adapters.seoul import KST, _basis, _midnight, _recent
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState, Usage
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.evaluation.holdout import record_usage
from ai_backend.rebalancing.fieldops.routing import Truck, feasible_prefix, units
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet
from ai_backend.rebalancing.regions import SEOUL

from .prediction_input import PredictRequest
from .probe import PERIOD, TIMEOUT_SECONDS, PredictionProbe

_REQUEST = TypeAdapter(PredictRequest)


def _network(drive, at):
    _, points = _basis(drive, at.date())
    locations = {
        k: (r.latitude, r.longitude)
        for k, r in points.iterrows()
        if 0 < r.latitude <= 90 and 0 < r.longitude <= 180 and r.capacity > 0
    }
    stations = tuple(
        StationState(k, None, int(points.loc[k, "capacity"]), None, True)
        for k in locations
    )
    city = mock_network(NetworkSnapshot(at, stations), locations, 6)
    grouped = defaultdict(list)
    for s in city.stations:
        grouped[s.center_id].append(locations[s.station_no])
    depots = {
        c: (mean(x for x, _ in rows), mean(y for _, y in rows))
        for c, rows in grouped.items()
    }
    return city, locations, depots


def _collect(drive, at, seq, city, probe):
    # 과거 정각 관측을 사용할 때도 실제 관측 시각을 보존한다.
    local = at.replace(tzinfo=None)
    hour = local.replace(minute=0)
    stock = _midnight(drive, hour)
    usage = _recent(drive, local)
    stations = []
    pending = defaultdict(list)
    for s in city.stations:
        key = s.station_no
        if key not in stock:
            continue
        history = [usage.get(key, {}).get(i * 600, Usage()) for i in range(1, 7)]
        totals = [Usage.total(tuple(history[:i])) for i in (1, 3, 6)]
        stations.append(
            {
                "stationId": key,
                "centerId": s.center_id,
                "operating": True,
                "snapshotAt": hour.replace(tzinfo=KST).isoformat(),
                "capacity": s.capacity,
                "normalInventory": stock[key],
                "rentals": [u.rentals for u in totals],
                "returns": [u.returns for u in totals],
            }
        )
        pending[s.center_id].append(
            {
                "stationId": key,
                "pendingDeliveryQty": 0,
                "pendingPickupQty": 0,
                "inProgress": False,
                "arrivalProtected": False,
                "nextEta": None,
            }
        )
    if not stations:
        raise ValueError(f"{at}에 조회된 재고가 없습니다.")
    plans = {c.center_id: probe.current(c.center_id, at) for c in city.centers}
    update = all(plans.values())
    centers = []
    for key, plan in plans.items():
        center = {
            "centerId": key,
            "operationsAvailable": True,
            "snapshotAt": at.isoformat(),
            "planVersion": seq,
            "activeTruckCount": 1,
            "normalLoad": 0,
            "damagedLoad": 0,
            "freeCapacity": 15,
            "stations": pending[key],
        }
        if update:
            center["currentPlan"] = plan.model_dump(mode="json", by_alias=True)
        centers.append(center)
    return _REQUEST.validate_python(
        {
            "tenantId": probe.tenant,
            "baseTime": at.isoformat(),
            "requestId": f"probe-{at:%Y%m%d%H%M}",
            "policySeq": seq,
            "planType": "TRUCK_TARGETS" if update else "FULL_PLAN",
            "stations": stations,
            "centers": centers,
        }
    )


def _dispatch(request, probe, depots, locations, now):
    # 회차별 독립 부하 시험이다. 이전 경로를 실측 운행으로 간주하지 않는다.
    snapshot = request.snapshot()
    decision, goals = probe.fieldops(snapshot, checked_at=now)
    fleet = VehicleFleet(
        [Truck(key, key, p) for key, p in depots.items()], depots, locations
    )
    fleet.dispatch(decision, goals=goals, full_plan=request.plan_type == "FULL_PLAN")
    reports = []
    for report in fleet.reports:
        truck = fleet.trucks[report.center_id]
        if feasible_prefix(truck, truck.route) != truck.route:
            raise ValueError("차량 적재 제약을 위반했습니다.")
        points = [
            truck.position,
            *(locations[v.station_no] for v in truck.route),
            depots[report.center_id],
        ]
        meters = sum(
            fleet.settings.distance(a, b) for a, b in itertools.pairwise(points)
        )
        assigned = sum(map(units, truck.route))
        reports.append(
            {
                **asdict(report),
                "at": report.at.isoformat(),
                "planned_m": meters,
                "assigned": assigned,
                "requested": report.unassigned + assigned,
                "visits": len(truck.route),
            }
        )
    return reports


def _distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {f"p{p}": ordered[ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 100)}


def summarize(rows):
    report = {}
    for kind in ("FULL_PLAN", "TRUCK_TARGETS"):
        group = [r for r in rows if r["plan"] == kind]
        if not group:
            report[kind] = {"requests": 0, "within_limits": None}
            continue
        normal = [r for r in group if r["published"] and len(r["attempts"]) == 1]
        centers = [c for r in group for c in r["centers"]]
        report[kind] = {
            "requests": len(group),
            "publish_rate": sum(r["published"] for r in group) / len(group),
            "normal_requests": len(normal),
            "routing_over_budget": sum(c["over_budget"] for c in centers),
            "http_seconds": _distribution(r["attempts"][0]["seconds"] for r in normal),
            "response_bytes": _distribution(
                r["attempts"][0]["response_bytes"] for r in normal
            ),
            "total_seconds": _distribution(r["total_seconds"] for r in group),
            "slowest_center": max(centers, key=lambda c: c["seconds"], default=None),
            "routing_status": dict(Counter(c["status"] for c in centers)),
            "within_limits": len(normal) == len(group)
            and all(
                r["attempts"][0]["seconds"] < TIMEOUT_SECONDS
                and r["total_seconds"] < PERIOD.total_seconds()
                and r["predictions"] > 0
                and r["centers"]
                and all(c["status"] == "ok" for c in r["centers"])
                for r in group
            ),
        }
    return report


async def measure(client, drive, tenant, start, rounds):
    if start.tzinfo is None or start.utcoffset() != KST.utcoffset(None):
        raise ValueError("측정 시작 시각은 한국 시간이어야 합니다.")
    if rounds < 1 or (start + PERIOD * (rounds - 1)).date() != start.date():
        raise ValueError("측정은 같은 날짜 안에서 한 회 이상 실행해야 합니다.")
    record_usage([start.date()], "api-benchmark", SEOUL)
    city, locations, depots = _network(drive, start)
    probe = PredictionProbe(tenant)
    rows = []
    for seq in range(rounds):
        at = start + PERIOD * seq
        begin = perf_counter()

        def now(at=at, begin=begin):
            return at + timedelta(seconds=perf_counter() - begin)

        request = _collect(drive, at, seq, city, probe)
        collected = perf_counter()
        attempts = await probe.submit(client, request, now)
        received = perf_counter()
        published = request.request_id in probe.published
        event = probe.latest if published else None
        current = now()
        reports = (
            _dispatch(request, probe, depots, locations, current)
            if current < at + PERIOD
            else []
        )
        end = perf_counter()
        rows.append(
            {
                "base_time": at.isoformat(),
                "plan": request.plan_type,
                "stations": len(request.stations),
                "published": published,
                "attempts": [asdict(a) for a in attempts],
                "forecast": event.response.forecast_version if event else None,
                "policy": event.response.policy_version if event else None,
                "predictions": sum(
                    s.prediction_available for s in event.response.stations
                )
                if event
                else 0,
                "rl": sum(s.rl_available for s in event.response.stations)
                if event
                else 0,
                "collect_seconds": collected - begin,
                "validate_publish_seconds": received
                - collected
                - sum(a.seconds for a in attempts),
                "dispatch_seconds": end - received,
                "total_seconds": end - begin,
                "centers": reports,
            }
        )
    return _report(rows)


def _report(rows):
    summary = summarize(rows)
    # 첫 요청에는 갱신할 계획이 없다. 1회 점검 성공과 두 유형의 검증 성공을 구분한다.
    combined = all(item["within_limits"] is True for item in summary.values())
    return {
        "mode": "local-mock",
        "summary": summary,
        "rounds": rows,
        "combined_passed": combined,
        "passed": summary["FULL_PLAN"]["within_limits"] is True
        if len(rows) == 1
        else combined,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--hour", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.drive_root
        or not 0 <= args.hour < 24
        or not 1 <= args.rounds <= (24 - args.hour) * 6
    ):
        parser.error("Drive와 같은 날짜 안에 끝나는 시작 시각·회차 수를 지정하세요.")
    start = datetime.combine(args.day, time(args.hour), KST)

    async def run():
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{args.port}", trust_env=False
        ) as client:
            return await measure(
                client, args.drive_root, args.tenant_id, start, args.rounds
            )

    result = asyncio.run(run())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
