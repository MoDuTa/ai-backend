"""서울 무지급 B·규칙 배차에서 트럭 환경을 한 조건씩 바꾸는 학습일 진단."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from statistics import mean

import ortools

from ..adapters.opening import with_opening
from ..contracts import NetworkSnapshot, StationState
from ..date_split import load_registered_split
from ..engine.inventory import cumulative_net, stock_limits
from ..experiment_settings import Experiment
from ..fieldops.seoul_depot import SeoulDepot
from ..fieldops.supply import FleetPlan, seoul_fleet_path
from ..policies import NoMileage
from ..regions import SEOUL, get_region
from ..resource_scenario import ResourceScenario
from .day import run_day
from .fleet import routed_engine
from .seoul_residuals import Hourly, compare, historical
from .seoul_trucks import SeoulTruckAudit


@dataclass(frozen=True)
class Case:
    depot: SeoulDepot = field(default_factory=SeoulDepot)
    staffing: int = 100
    delay: int = 0
    seconds: int = 60
    inventory: str | None = None

    def inventory_options(self):
        if self.inventory is None:
            return {}
        if self.inventory not in ("I00", "I01", "I02"):
            raise ValueError("서울 재고 실험 번호를 확인하세요.")
        return {
            "shorten_ranges": self.inventory == "I01",
            "seoul_compromise": self.inventory == "I02",
        }


# L0~3 모두 예비 재고는 고정한다. 다른 조건의 비교 기준은 L2다.
REFERENCE = Case(SeoulDepot(5, True))
CASES = {
    **{name: Case(inventory=name) for name in ("I00", "I01", "I02")},
    "L0": Case(),
    "L1": Case(SeoulDepot(0, True)),
    "L2": REFERENCE,
    "L3": Case(SeoulDepot(10, True)),
    "staff80": replace(REFERENCE, staffing=80),
    "staff70": replace(REFERENCE, staffing=70),
    "delay30": replace(REFERENCE, delay=30),
    "unit30": replace(REFERENCE, seconds=30),
    **{
        f"setup{m}": replace(
            REFERENCE, depot=replace(REFERENCE.depot, setup_seconds=m * 60)
        )
        for m in (3, 5)
    },
    **{
        f"split{n}": replace(REFERENCE, depot=replace(REFERENCE.depot, split=n))
        for n in (10, 15)
    },
    "setup5-unit30": Case(SeoulDepot(5, True, setup_seconds=300), seconds=30),
}


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(data, forecast, plan, observed, case, seed, out, progress=None):
    if (
        data.region != SEOUL
        or plan.region != SEOUL
        or (plan.staffing_percent, plan.delay_percent) != (case.staffing, case.delay)
    ):
        raise ValueError("서울 진단과 차량 편성 조건이 다릅니다.")
    engine, fleet = routed_engine(
        data,
        forecast,
        fleet_plan=plan,
        seoul_depot=case.depot,
        experiment=Experiment(lead_minutes=2, service_seconds=case.seconds),
        routing_preset="R02",
        response=ResourceScenario(SEOUL).response(seed),
        mileage_seed=seed,
        policy=NoMileage(),
        **case.inventory_options(),
    )
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "seoul-truck-audit-v1",
        "policy": "B",
        "preset": "R02",
        "seed": seed,
        "ortools": ortools.__version__,
        "case": asdict(case),
        "inputs": engine.input_signature(),
    }
    audit = SeoulTruckAudit(fleet)
    sim = Hourly()
    sim.snapshot(engine.snapshot)
    searches = []

    def measure_search(case_input, routes, status, stats, elapsed):
        searches.append(
            {
                "at": case_input.at.isoformat(),
                "center": case_input.center,
                "full": case_input.full,
                "status": status,
                "elapsed_ms": elapsed,
                "search_ms": stats.get("search_ms"),
                "limit_ms": fleet.settings.time_limit_ms(case_input.full),
                "objective": stats.get("objective"),
            }
        )

    fleet.measure = measure_search

    empty_minutes = excess_minutes = 0

    def observe(step):
        nonlocal empty_minutes, excess_minutes
        for station in step.snapshot.stations:
            if (
                station.operating
                and station.capacity > 0
                and station.inventory is not None
            ):
                empty_minutes += 10 * (station.inventory == 0)
                excess_minutes += 10 * (
                    station.inventory * 100 >= engine.excess_percent * station.capacity
                )
        audit(step)
        sim.observe(step)

    # 자정 차량 상태와 144구간의 방문·비용을 같은 경계에서 동결한다.
    report = run_day(
        engine, mock=False, terminal=False, on_step=observe, progress=progress
    )
    if report["balance_error"]:
        raise ValueError("서울 자전거 수량 보존 오류")
    residual, rows = compare(observed, sim, dict(plan.station_centers))
    summary = {
        **audit.summary(),
        "empty_station_minutes": empty_minutes,
        "excess_station_minutes": excess_minutes,
        "range_coverage": report["coverage"]["forecast_and_range_rate"],
        "conflicts": engine.range_statistics.get("inverted_120m", 0),
        "compromises": engine.range_statistics.get("compromise", 0),
        **residual,
        "total_start": report["initial"]["total"],
        "closing_usable": audit.timeline[-1]["usable"],
        "pickup": report["dispatch"]["picked_up"],
        "delivery": report["dispatch"]["delivered"],
        "km": fleet.metrics["distance_m"] / 1000,
        "preloaded": fleet.metrics["preloaded"],
        "returned": fleet.metrics["returned_normal"],
        "handling_s": fleet.metrics["handling_seconds"],
        "depot_s": fleet.metrics["depot_seconds"],
        "field_s": fleet.metrics["handling_seconds"] - fleet.metrics["depot_seconds"],
        "overtime_s": fleet.metrics["overtime_seconds"],
        "search_ms": sum(r["search_ms"] or 0 for r in searches),
        "rental_failure": report["first_rental"]["failure_rate"],
        "return_failure": report["first_return"]["failure_rate"],
        "rental_attempts": report["first_rental"]["attempts"],
        "return_attempts": report["first_return"]["attempts"],
        "balance_error": report["balance_error"],
    }
    write_csv(out / "vehicles.csv", audit.rows())
    write_csv(out / "timeline.csv", audit.timeline)
    write_csv(out / "centers.csv", audit.centers)
    write_csv(out / "residuals.csv", rows)
    write_csv(out / "searches.csv", searches)
    (out / "manifest.json").write_text(
        json.dumps(
            {**manifest, "summary": summary},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return summary


def spread(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["day"], row["case"]].append(row)
    for (day, name), group in groups.items():
        for key in (
            "km",
            "rental_failure",
            "return_failure",
            "simulated_delivery",
            "simulated_pickup",
            "closing_normal",
            "closing_depot",
            "mean_stations",
        ):
            values = [r[key] for r in group if r[key] is not None]
            if values:
                yield {
                    "day": day,
                    "case": name,
                    "metric": key,
                    "n": len(values),
                    "mean": mean(values),
                    "min": min(values),
                    "max": max(values),
                    "range": max(values) - min(values) if len(values) > 1 else None,
                }


def inventory_margins(drive, days):
    """고정 7회차의 산식 진단. 재고 관측 유무나 정책 행동과 무관하게 비교한다."""
    from ..adapters.seoul import _basis
    from ..adapters.seoul_average import load_seoul_average

    load_registered_split(SEOUL).require_training_days(days)
    for day in days:
        basis, points = _basis(drive, day)
        # 미확인 지점은 예측기가 건너뛴다. 이 산식 진단에서만 가용 표시로 1대를 넣는다.
        rows = tuple(
            StationState(key, None, int(c), 1, True)
            for key, c in points.capacity.dropna().items()
            if c > 0 and c % 1 == 0
        )
        forecast = load_seoul_average(drive, day)
        counts = Counter()
        samples = 0
        margins = ((2, 2), (2, 1), (1, 1), (2, 0), (0, 0))
        for hour in range(8, 21, 2):
            at = datetime.combine(day, time(hour), timezone(timedelta(hours=9)))
            snapshot = NetworkSnapshot(at, rows, lead_minutes=2)
            for key, value in forecast.predict(snapshot, full_plan=True).items():
                if value.last_60m is None:
                    continue
                samples += 1
                net = cumulative_net(value)
                for safety, spare in margins:
                    lo, hi = stock_limits(
                        snapshot.by_station[key].capacity, safety, spare, net
                    )
                    counts[safety, spare] += int(lo > hi)
        if not samples:
            raise ValueError(f"{day} 서울 120분 예측 표본이 없습니다.")
        for safety, spare in margins:
            yield {
                "day": day,
                "basis": basis,
                "safety": safety,
                "spare": spare,
                "samples": samples,
                "conflicts": counts[safety, spare],
            }


def run(drive, days, names, repeats, seed, out):
    load_registered_split(SEOUL).require_training_days(days)
    if (
        repeats < 1
        or len(names) != len(set(names))
        or not names
        or set(names) - CASES.keys()
    ):
        raise ValueError("서울 진단 조건과 반복 수를 확인하세요.")
    area = get_region(SEOUL)
    inputs = area.inputs()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for day in days:
        cache = area.directory("cache")
        data = with_opening(inputs.load_day(drive, day, cache), drive, cache, SEOUL, 2)
        forecast = inputs.load_average(drive, day)
        observed = historical(drive, day)
        fleet_file = seoul_fleet_path(drive / "config" / "rebalancing", day, "main")
        base = FleetPlan.from_manifest(data, fleet_file)
        for name in names:
            case = CASES[name]
            plan = replace(
                base, staffing_percent=case.staffing, delay_percent=case.delay
            )
            for i in range(1, repeats + 1):
                print(day, name, i, "/", repeats, flush=True)
                summary = measure(
                    data,
                    forecast,
                    plan,
                    observed,
                    case,
                    seed,
                    out / f"{day}_{name}_{i}",
                    progress=lambda step: (
                        print(step, "/ 144", flush=True) if step % 24 == 0 else None
                    ),
                )
                records.append({"day": day, "case": name, "repeat": i, **summary})
    write_csv(out / "summary.csv", records)
    write_csv(out / "spread.csv", spread(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("--days", nargs="+", required=True, type=date.fromisoformat)
    parser.add_argument(
        "--cases", nargs="+", choices=list(CASES), default=["L0", "L1", "L2", "L3"]
    )
    parser.add_argument(
        "--margins-only", action="store_true", help="서울 재고 여유별 충돌 건수만 집계"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.margins_only:
        rows = list(inventory_margins(args.drive, args.days))
        args.out.mkdir(parents=True, exist_ok=False)
        write_csv(args.out / "margins.csv", rows)
        return
    run(args.drive, args.days, args.cases, args.repeat, args.seed, args.out)


if __name__ == "__main__":
    main()
