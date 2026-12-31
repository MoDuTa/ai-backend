"""서울 학습일의 운행시간과 가상 이용자 배정에 관한 집계 전용 진단."""

import argparse
import csv
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from ..adapters.opening import with_opening
from ..date_split import load_registered_split
from ..engine import EventKind, Outcome
from ..engine.budget import load_plan
from ..engine.inventory import independent_inventory
from ..engine.mileage import TrainingLimits, planned_limits
from ..engine.seoul_mileage import SeoulMileage
from ..experiment_settings import Experiment
from ..fieldops.routing_settings import DispatchCadence, DispatchSettings
from ..fieldops.supply import FleetPlan, seoul_fleet_path
from ..policies import ForecastMileage, NoMileage
from ..regions import SEOUL, get_region
from ..resource_scenario import ResourceScenario
from .day import run_day
from .fleet import routed_engine
from .seoul_rewards import crossing, rescore


def summarize_riders(trips, seed, pool_size, *, frequent=False):
    profile = SeoulMileage(pool_size, frequent)
    # [대여, 반납) 구간을 사용한다. 중첩된 한 건은 앞선 운행 수와 무관하게 한 번 센다.
    latest = {}
    counts = Counter()
    durations = Counter()
    overlap = same = 0
    for trip in sorted(trips, key=lambda t: (t.start, t.trip_id)):
        rider = profile.rider(seed, trip.trip_id)
        counts[rider] += 1
        same += trip.origin == trip.destination
        seconds = (trip.end - trip.start).total_seconds()
        group = (
            "under_5"
            if seconds < 300
            else "through_60"
            if seconds <= 3600
            else "through_120"
            if seconds <= 7200
            else "over_120"
        )
        durations[group] += 1
        if seconds and rider in latest and trip.start < latest[rider]:
            overlap += 1
        latest[rider] = max(latest.get(rider, trip.end), trip.end)
    return {
        "seed": seed,
        "pool_size": pool_size,
        "frequent": frequent,
        "trips": sum(counts.values()),
        "unique_riders": len(counts),
        "repeat_riders": sum(n > 1 for n in counts.values()),
        "overlapping_trips": overlap,
        "same_station": same,
        **{
            key: durations[key]
            for key in ("under_5", "through_60", "through_120", "over_120")
        },
    }


def rider_rows(data, seed):
    if data.region != SEOUL:
        raise ValueError("서울 자료만 진단할 수 있습니다.")
    start = data.initial.at
    local = data.initial.by_station
    trips = [
        t for t in data.trips if t.start.date() == start.date() and t.origin in local
    ]
    yield {
        "day": start.date().isoformat(),
        **summarize_riders(trips, seed, 100_000, frequent=True),
    }
    for size in (50_000, 100_000, 250_000, 500_000):
        yield {"day": start.date().isoformat(), **summarize_riders(trips, seed, size)}


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


BASE = SeoulMileage(history="U2")
CASES = {
    "C": BASE,
    "P1": replace(BASE, pool_size=100_000),
    "P2": replace(BASE, pool_size=250_000),
    "P3": replace(BASE, pool_size=500_000),
    "P4": replace(BASE, pool_size=100_000, frequent=True),
    **{u: replace(BASE, history=u) for u in ("U0", "U1", "U3")},
    **{l: replace(BASE, late=l) for l in ("L1", "L2")},
    **{k: BASE for k in ("B0", "B50", "B200")},
    "unlimited": SeoulMileage(),
}


def scenario_limits(limits, case):
    if limits.region != SEOUL or limits.allocation_pending:
        raise ValueError("서울 확정 모의 배정표가 필요합니다.")
    if case == "unlimited":
        return TrainingLimits(region=SEOUL, month=limits.month)
    if case not in ("B0", "B50", "B200"):
        return limits
    percent = int(case[1:])
    return replace(
        limits,
        city_monthly=limits.city_monthly * percent // 100,
        schedule=tuple(
            (month, None if amount is None else amount * percent // 100, digest)
            for month, amount, digest in limits.schedule
        ),
    )


def paired(baseline, current, approved):
    common = baseline.keys() & current.keys()
    avoided = sum(int(baseline[k]) - int(current[k]) for k in common)
    return {
        "common_rentals": len(common),
        "avoided_first_failures": avoided,
        "points_per_avoided": approved / avoided if avoided > 0 else None,
    }


def measure(data, forecast, plan, limits, seed, cases, *, audits=None, cadence="R1"):
    day = data.initial.at.date()
    if (
        data.region != SEOUL
        or plan.region != SEOUL
        or limits.month != day.strftime("%Y-%m")
    ):
        raise ValueError("서울 진단의 지역 또는 처리월이 다릅니다.")
    if not cases or len(set(cases)) != len(cases) or set(cases) - CASES.keys():
        raise ValueError("서울 지급 비교 조건을 확인하세요.")
    if audits:
        from ..adapters.base import return_options

        options = return_options(data.locations, 500)
        for audit in audits.values():
            audit.neighborhood.options = options
    baseline = {}
    reference = None
    for case in ("B", *cases):
        profile = CASES.get(case, BASE)
        selected = scenario_limits(limits, case)
        engine, _ = routed_engine(
            data,
            forecast,
            fleet_plan=plan,
            experiment=Experiment(lead_minutes=2, service_seconds=60),
            dispatch=DispatchSettings("R02", cadence),
            response=ResourceScenario(SEOUL).response(seed),
            mileage_seed=seed,
            mileage_limits=selected,
            policy=NoMileage() if case == "B" else ForecastMileage(),
            seoul_working_loads=True,
            seoul_mileage=profile,
            **independent_inventory(SEOUL),
        )
        current = {}

        def collect(step, attempts=current, trace=audits[case] if audits else None):
            if trace is not None:
                trace.collect(step.plan.decision.observation)
            for event in step.events:
                if (
                    event.kind is EventKind.RENTAL
                    and not event.retry
                    and event.outcome is not Outcome.UNKNOWN_INVENTORY
                ):
                    if event.event_id in attempts:
                        raise ValueError("대여 첫 시도 ID 중복")
                    attempts[event.event_id] = event.outcome is not Outcome.APPLIED

        report = run_day(engine, mock=False, on_step=collect)
        if report["balance_error"] or report["steps"] != 144:
            raise ValueError("서울 하루 운행 또는 재고 보존 검사 실패")
        if (
            len(current) != report["first_rental"]["attempts"]
            or sum(current.values()) != report["first_rental"]["failures"]
        ):
            raise ValueError("대여 첫 시도와 요청별 집계가 다릅니다.")
        terms = report["reward"]["seoul"]
        if case == "B":
            baseline = current
            reference = terms
        mileage = report["mileage"]
        paid = mileage["episode_approved_points"]
        yield {
            "day": day.isoformat(),
            "case": case,
            "cadence": cadence,
            "seed": seed,
            "history": profile.history,
            "late": profile.late,
            "pool_size": profile.pool_size,
            "frequent": profile.frequent,
            "monthly": selected.city_monthly,
            "budget_source": {m: d for m, _, d in limits.schedule}[limits.month],
            "known_rentals": len(current),
            "first_failures": sum(current.values()),
            **paired(baseline, current, paid),
            "opening_spent": mileage["assumptions"]["opening_city_monthly"],
            "opening_personal": mileage["assumptions"]["opening_personal_total"],
            "unknown_rentals": report["first_rental"]["unknown_attempts"],
            "potential": mileage["episode_potential_points"],
            "approved": paid,
            **mileage["seoul_thresholds"],
            **mileage["seoul_efficiency"],
            "distance_km": report["reward"]["seoul"]["distance_km"],
            **rescore(terms),
            **report["seoul_reward"]["sensitivity"],
            "equal_weight_vs_B": crossing(reference, terms),
            **report["seoul_reward"]["actions"]["offers"],
            **{
                direction + "_" + key: val
                for direction, fields in report["seoul_reward"]["execution"].items()
                if direction in ("rental", "return")
                for key, val in fields.items()
            },
            **{
                direction + "_" + key: val
                for direction, fields in report["seoul_reward"]["execution"][
                    "truck"
                ].items()
                if direction in ("delivery", "pickup")
                for key, val in fields.items()
            },
            "opposite_offers": report["seoul_reward"]["actions"]["opposite_offers"],
            "balance_error": report["balance_error"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("--days", type=date.fromisoformat, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cases", choices=tuple(CASES), nargs="+", help="무지급 B와 비교할 규칙 C 조건"
    )
    parser.add_argument(
        "--observations",
        action="store_true",
        help="조건별 E0-A와 T의 활성·선택 가능 관측을 집계",
    )
    parser.add_argument("--cadence", choices=list(DispatchCadence), default="R1")
    args = parser.parse_args()
    audits = {}
    if args.observations:
        from .day_conditions import _holidays
        from .seoul_observations import SeoulObservations

        if not args.cases:
            parser.error("--observations에는 --cases가 필요합니다.")
        holidays = set()
        for year in {d.year for d in args.days}:
            dates, complete = _holidays(args.drive, year)
            if not complete:
                raise ValueError("서울 관측 진단에는 연간 공휴일표가 필요합니다.")
            holidays.update(dates)
        audits = {k: SeoulObservations(holidays) for k in ("B", *args.cases)}
    days = sorted(set(args.days))
    load_registered_split(SEOUL).require_training_days(days)
    area = get_region(SEOUL)
    inputs = area.inputs()
    rows = []
    effects = []
    root = args.drive / "config" / "rebalancing"
    for day in days:
        data = inputs.load_day(args.drive, day, area.directory("cache"))
        rows.extend(rider_rows(data, args.seed))
        if args.cases:
            data = with_opening(data, args.drive, area.directory("cache"), SEOUL, 2)
            forecast = inputs.load_average(args.drive, day)
            plan = FleetPlan.from_manifest(data, seoul_fleet_path(root, day, "main"))
            months = sorted(
                {d.strftime("%Y-%m") for d in (day, day + timedelta(days=1))}
            )
            limits = planned_limits(
                SEOUL, data.initial.at, [load_plan(root / "budgets", m) for m in months]
            )
            effects.extend(
                measure(
                    data,
                    forecast,
                    plan,
                    limits,
                    args.seed,
                    args.cases,
                    audits=audits,
                    cadence=args.cadence,
                )
            )
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "riders.csv", rows)
    if audits:
        write_rows(
            args.out / "observations.csv",
            [
                dict(case=k, cadence=args.cadence, seed=args.seed, **row)
                for k, a in audits.items()
                for row in a.rows()
            ],
        )
        write_rows(
            args.out / "neighbors.csv",
            [
                dict(case=k, cadence=args.cadence, seed=args.seed, **row)
                for k, a in audits.items()
                for row in a.neighborhood.rows()
            ],
        )
    if effects:
        write_rows(args.out / "effects.csv", effects)


if __name__ == "__main__":
    main()
