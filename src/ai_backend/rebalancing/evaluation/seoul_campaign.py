"""서울시 시민참여 마일리지 C0의 독립 검증일 하루를 실행한다."""

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from uuid import uuid4

from ..adapters.seoul_campaign import load_campaign
from ..date_split import DateRole
from ..date_split_sharing import verify_registered_split
from ..day_cache import DayCache
from ..experiment_settings import Experiment
from ..fieldops.routing_settings import (
    DEFAULT_ROUTING_PRESET,
    ROUTING_PRESETS,
    DispatchSettings,
)
from ..independent_run import IndependentDays
from ..regions import SEOUL, get_region
from ..version import code_hash
from .day import run_day
from .day_conditions import _holidays
from .holdout import check_unused, record_usage
from .preflight import Preflight
from .request_samples import RequestIndex, RequestSample


def evaluate(
    drive,
    day,
    *,
    targets=None,
    estimate=False,
    pass_minutes=None,
    routing=DEFAULT_ROUTING_PRESET,
    seed=42,
):
    import ortools

    area = get_region(SEOUL)
    days = (day,)
    split = verify_registered_split(drive, SEOUL)
    split.require_days(days, DateRole.VALIDATION)
    check_unused(days, SEOUL)
    dispatch = DispatchSettings(routing)
    experiment = Experiment(lead_minutes=2)
    holidays, complete = _holidays(drive, day.year)
    if not complete:
        raise ValueError("서울 C0 검증에는 해당 연도의 전체 공휴일 자료가 필요합니다.")
    campaign = load_campaign(
        drive, day, holidays, path=targets, estimate=estimate, pass_minutes=pass_minutes
    )
    inputs = area.inputs()
    run_id = uuid4().hex
    with (
        DayCache(days) as cache,
        Preflight(
            area, days, "validation", "main", run_id, lead_minutes=2, historical=True
        ) as audit,
    ):
        audit.policy([], [seed])
        audit.begin(day)
        prepared = IndependentDays(
            drive,
            area,
            days,
            "main",
            cache,
            experiment,
            dispatch=dispatch,
            campaign=campaign,
        )
        record_usage(days, "validation", SEOUL)
        forecast = inputs.load_average(drive, day)
        raw = audit.load_day(inputs, drive, day, area.directory("cache"))
        audit.inspect(raw, selected=forecast)
        prepared.add(day, raw, forecast)
        engine, fleet, data = prepared.build(day, seed, "C0")
        signature = engine.input_signature()
        sample = RequestSample(RequestIndex(data))
        result = run_day(
            engine, mock=False, weights=experiment.weights, on_step=sample.collect
        )
        if (
            result["balance_error"]
            or round(result["reward"]["seoul"]["distance_km"] * 1000)
            != fleet.metrics["distance_m"]
        ):
            raise RuntimeError("자전거 수량 또는 운행 거리 불일치")
        return {
            "policy": "C0",
            "region": SEOUL,
            "day": str(day),
            "run_id": run_id,
            "seed": seed,
            "split": split.identity(),
            "forecast": inputs.average_version,
            "code": code_hash(),
            "ortools": ortools.__version__,
            "dispatch": asdict(dispatch),
            "supply": prepared.fleets[day].signature,
            "signature": signature,
            "requests": sample.summary(result),
            "distance_m": fleet.metrics["distance_m"],
            "result": {**result, "scenario": "C0"},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seoul-targets", type=Path)
    source.add_argument("--estimate-seoul-targets", action="store_true")
    parser.add_argument("--pass-minutes", type=int, choices=(60, 120, 180))
    parser.add_argument(
        "--routing", choices=ROUTING_PRESETS, default=DEFAULT_ROUTING_PRESET
    )
    args = parser.parse_args()
    report = evaluate(
        args.drive_root,
        args.day,
        targets=args.seoul_targets,
        estimate=args.estimate_seoul_targets,
        pass_minutes=args.pass_minutes,
        routing=args.routing,
    )
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    path = (
        get_region(SEOUL).directory("experiments") / "c0" / (report["run_id"] + ".json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(payload)
    print(path)


if __name__ == "__main__":
    main()
