"""배차 전략만 교체해서 하루를 재실행한다. 승계 작업은 최초 배정 시 한 번만 센다."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass

from ..engine import Outcome
from ..fieldops.routing_settings import RoutingSettings
from .day import ratio, run_day
from .request_samples import RequestIndex, RequestSample
from .routing_metrics import measure, summarize
from .validation import validate_day


@dataclass
class RoutingTrial:
    settings: RoutingSettings
    capture: Callable[[str], None] | None = None
    per_mode: int = 0
    poll: Callable[[], None] | None = None

    def run(self, meta, data, engine, fleet, settings, progress):
        rows = []
        captured = Counter()
        emergency = set()
        urgent_units = 0
        sample = RequestSample(RequestIndex(data))

        def collect(case, *args):
            if self.poll:
                self.poll()
            if self.capture:
                if (
                    case.trucks
                    and (case.pending or any(case.previous.values()))
                    and captured[case.full] < self.per_mode
                ):
                    self.capture(case.dumps())
                    captured[case.full] += 1
            else:
                row = measure(case, *args)
                row.pop("visits")
                rows.append(row)

        def observe(step):
            nonlocal urgent_units
            sample.collect(step)
            for check in step.dispatch_checks:
                if "emergency" in check.override_reason:
                    old = {v.visit_id for _, v in check.before}
                    for _, visit in check.after:
                        if visit.visit_id not in old and (
                            visit.pickup or visit.delivery
                        ):
                            emergency.add(visit.visit_id)
                            urgent_units += visit.pickup + visit.delivery

        fleet.measure = collect
        result = run_day(
            engine,
            mock=False,
            weights=settings.experiment.weights,
            on_step=observe,
            progress=lambda n: progress(f"{settings.day} · {n}/144"),
        )
        if (
            result["balance_error"]
            or round(result["reward"]["seoul"]["distance_km"] * 1000)
            != fleet.metrics["distance_m"]
        ):
            raise RuntimeError("자전거 수량 또는 운행 거리 불일치")
        dispatch = result["dispatch"]
        moved = dispatch["picked_up"] + dispatch["delivered"]
        assigned = dispatch["assigned_pickup"] + dispatch["assigned_delivery"]
        completed_urgent = sum(
            e.kind == Outcome.APPLIED.value
            and e.operation in {"pickup", "delivery"}
            and e.visit_id in emergency
            and e.at.date() == settings.day
            for e in fleet.events
        )
        signature = dict(meta["signature"])
        signature["routes"] = {
            k: v for k, v in signature["routes"].items() if k != "routing"
        }
        return {
            "signature": signature,
            "forecast": meta["forecast"],
            "policy": meta["policy"],
            "config": asdict(fleet.settings),
            "captured": sum(captured.values()),
            "elapsed_seconds": result["elapsed_seconds"],
            "routing": summarize(rows),
            "requests": sample.summary(result),
            "balance_error": result["balance_error"],
            "empty_minutes": result["reward"]["seoul"]["empty_minutes"],
            "points": result["mileage"]["episode_approved_points"],
            "distance_m": fleet.metrics["distance_m"],
            "assigned": assigned,
            "completed": moved,
            "completion_rate": ratio(moved, assigned),
            "urgent_assigned": urgent_units,
            "urgent_completed": completed_urgent,
            "urgent_completion_rate": ratio(completed_urgent, urgent_units),
            "meters_per_unit": ratio(fleet.metrics["distance_m"], moved),
            "vehicle_totals": dict(fleet.metrics),
            "dispatch": dispatch,
        }


def run_trial(drive, settings, trial, *, model=None, checkpoint=None, progress=print):
    allowed = ("C", "E") if settings.region == "daejeon" else ("C", "D", "E", "F")
    if settings.minutes != 10 or settings.preset not in allowed:
        raise ValueError("배차 비교에는 10분 배차 시나리오를 선택하세요.")
    return validate_day(
        drive, settings, model, checkpoint, progress, routing_trial=trial
    )
