"""서울 검증일의 규칙 마일리지 C에서 R06·R4와 R06·R5를 같은 요청으로 비교한다."""

import argparse
import gc
import json
from collections import Counter
from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from threading import Event
from uuid import uuid4

import ortools

from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.date_split_sharing import verify_registered_split
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.engine.mileage import (
    DEFAULT_MONTHLY_BUDGET,
    experiment_limits,
)
from ai_backend.rebalancing.evaluation.day import ratio, run_day
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.evaluation.holdout import check_unused, record_usage
from ai_backend.rebalancing.evaluation.independent_comparison import validation_days
from ai_backend.rebalancing.evaluation.preflight import Preflight
from ai_backend.rebalancing.evaluation.request_samples import (
    RequestIndex,
    RequestSample,
    matched,
)
from ai_backend.rebalancing.evaluation.scenarios import scenario_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
from ai_backend.rebalancing.policies import ForecastMileage
from ai_backend.rebalancing.regions import SEOUL, get_region
from ai_backend.rebalancing.version import DEVELOPMENT, code_hash

# 긴급 점검을 생략한 R4를 후보로 둔다. matched의 인자와 저장한 counts의 해석을 공유한다.
CANDIDATE, BASELINE = "R4", "R5"


def compare(data, forecast):
    network = mock_network(data.initial, data.locations, get_region(SEOUL).centers)
    data = replace(data, initial=network)
    index = RequestIndex(data)
    common = None
    results = {}
    samples = {}
    experiment = Experiment(lead_minutes=2)
    for cadence in (CANDIDATE, BASELINE):
        engine, fleet = scenario_engine(
            data,
            forecast,
            ForecastMileage(),
            10,
            CitizenResponse(42, -1.5),
            experiment_limits(DEFAULT_MONTHLY_BUDGET),
            experiment,
            dispatch=DispatchSettings("R06", cadence),
        )
        signature = engine.input_signature()
        routes = dict(signature["routes"])
        if routes.pop("cadence") != cadence:
            raise RuntimeError("배차 주기 불일치")
        signature = {**signature, "routes": routes}
        if common is not None and signature != common:
            raise RuntimeError("배차 주기 외 입력이 다릅니다.")
        common = signature
        sample = samples[cadence] = RequestSample(index)
        report = run_day(
            engine, mock=False, on_step=sample.collect, weights=experiment.weights
        )
        sample.summary(report)
        rounds = fleet.dispatch_rounds
        if (
            report["steps"] != 144
            or report["balance_error"]
            or rounds["scheduled"] != 8
            or sum(rounds.values()) != 90
            or (cadence == "R4" and rounds["emergency"])
            or round(report["reward"]["seoul"]["distance_km"] * 1000)
            != fleet.metrics["distance_m"]
        ):
            raise RuntimeError("회차·수량 보존·차량 거리 불일치")
        results[cadence] = {
            "rounds": dict(rounds),
            "seconds": report["elapsed_seconds"],
            "routing_seconds": sum(row.seconds for row in fleet.reports),
            "distance_m": fleet.metrics["distance_m"],
            "points": report["mileage"]["episode_approved_points"],
            "picked_up": report["dispatch"]["picked_up"],
            "delivered": report["dispatch"]["delivered"],
            "empty_minutes": report["reward"]["seoul"]["empty_minutes"],
        }
        print(data.initial.at.date(), cadence, results[cadence], flush=True)
        del engine, fleet
        gc.collect()
    return {
        "signature": common,
        "results": results,
        "counts": matched(candidate=samples[CANDIDATE], baseline=samples[BASELINE])[
            "counts"
        ],
    }


def summarize(rows):
    """날짜별 비율의 단순 평균과 구분해 공통 요청 수로 가중한다."""
    if not rows or len({row["day"] for row in rows}) != len(rows):
        raise ValueError("중복 없는 날짜별 결과가 필요합니다.")
    if any(row["identity"] != rows[0]["identity"] for row in rows):
        raise ValueError("서로 다른 측정 조건을 합산할 수 없습니다.")
    counts = Counter()
    for row in rows:
        counts.update(row["counts"])
    result = {
        "days": len(rows),
        "rental": counts["rental"],
        "return": counts["return"],
        "resolved": counts["resolved_rentals"],
    }
    for cadence, side in ((CANDIDATE, "candidate"), (BASELINE, "baseline")):
        failures = counts["rental_" + side]
        abandoned = counts[side + "_abandoned"]
        samples = [row["results"][cadence] for row in rows]
        result[cadence] = {
            "failures": failures,
            "failure_rate": ratio(failures, counts["rental"]),
            "return_failures": counts["return_" + side],
            "return_failure_rate": ratio(counts["return_" + side], counts["return"]),
            "abandoned": abandoned,
            "abandonment_rate": ratio(abandoned, counts["resolved_rentals"]),
            "emergency_rounds": sum(s["rounds"].get("emergency", 0) for s in samples),
            **{
                k: sum(s[k] for s in samples)
                for k in (
                    "seconds",
                    "routing_seconds",
                    "distance_m",
                    "points",
                    "picked_up",
                    "delivered",
                    "empty_minutes",
                )
            },
        }
    return result


def run_training(drive, cadence):
    """시뮬레이션 검증일과 겹치지 않는 하루로 E0-A 실제 CPU 학습·저장을 점검한다."""
    from ai_backend.ui.rl_runs import RunRequest, read_latest
    from ai_backend.ui.rl_training import train_region

    day = date(2025, 1, 7)
    load_registered_split(SEOUL).require_training_days([day])
    run_id = f"seoul-dispatch-{cadence}-{uuid4().hex[:12]}"
    request = RunRequest(
        run_id,
        "E0-A",
        day,
        day,
        42,
        144,
        region=SEOUL,
        purpose=DEVELOPMENT,
        device="cpu",
        experiment=Experiment(lead_minutes=2),
        dispatch=DispatchSettings("R06", cadence),
    )
    print(run_id, flush=True)

    def progress(**row):
        if "stage" in row and row.get("collected", 0) % 36 == 0:
            label = row["stage"]
            if label != "표준화 통계 계산":
                print(label, row.get("collected", ""), flush=True)

    train_region(drive, request, progress, Event())
    area = get_region(SEOUL)
    saved = read_latest(area.run_path(run_id), region=SEOUL)
    if (
        saved is None
        or saved.steps != request.steps
        or saved.dispatch != request.dispatch
        or saved.policy != "E0-A"
        or saved.days != [day.isoformat()]
        or not all(
            isfinite(row[k])
            for row in saved.updates
            for k in ("policy_loss", "value_loss")
        )
        or not any(sum(row["actions"]) > row["forced_actions"] for row in saved.updates)
    ):
        raise RuntimeError("E0-A 체크포인트·학습 손실·활성 행동을 확인하세요.")
    [path] = area.directory("preflight").glob(f"{run_id}.*.timings.json")
    timing = json.loads(path.read_text(encoding="utf-8"))
    if timing["status"] != "completed" or timing["saved_step"] != request.steps:
        raise RuntimeError("학습 계측이 완료되지 않았습니다.")
    phases = timing["phases"]
    seconds = sum(
        phases[key]["wall_seconds"]
        for key in ("collect", "ppo_update", "checkpoint_save")
    )
    summary = {
        "timings": path.name,
        "steps": saved.steps,
        "updates": len(saved.updates),
        "training_seconds": seconds,
        "training_steps_per_second": ratio(saved.steps, seconds),
        "elapsed_seconds": timing["elapsed_seconds"],
        "peak_sampled_process_rss_bytes": timing["peak_sampled_process_rss_bytes"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="같은 자료로 완료한 검증일의 집계 재사용"
    )
    parser.add_argument(
        "--training", choices=("R4", "R5"), help="검증 대신 E0-A 학습 성능 측정"
    )
    parser.add_argument("--day", action="append", help="등록된 검증일 중 일부만 실행")
    args = parser.parse_args()
    if args.training:
        if args.day or args.output or args.resume:
            parser.error("학습은 검증일·결과 폴더와 별도로 실행하세요.")
        run_training(args.drive_root, args.training)
        return
    if not args.output:
        parser.error("검증 결과를 저장할 --output 폴더가 필요합니다.")
    area = get_region(SEOUL)
    days = validation_days(SEOUL)
    if args.day:
        selected = set(args.day)
        days = tuple(day for day in days if str(day) in selected)
        if len(days) != len(args.day):
            parser.error("서울 14일 검증 구간에서 날짜를 중복 없이 선택하세요.")
    split = verify_registered_split(
        args.drive_root, SEOUL, load_registered_split(SEOUL).version
    )
    split.require_days(days, DateRole.VALIDATION)
    check_unused(days, SEOUL)
    inputs = area.inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {
        "code": code_hash(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "ortools": ortools.__version__,
        "split": split.identity(),
        "predictor": inputs.average_version,
        "preset": "R06",
        "seed": 42,
    }
    rows = []
    for day in days:
        path = args.output / f"{day}.json"
        if path.exists():
            if not args.resume:
                parser.error(
                    "기존 결과가 있습니다. 같은 자료이면 --resume, 새 측정이면 다른 --output을 지정하세요."
                )
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["identity"] != identity or saved["day"] != str(day):
                raise ValueError("기존 측정 조건이 달라 새 출력 폴더가 필요합니다.")
            rows.append(saved)
            continue
        print(day, "자료 준비", flush=True)
        with Preflight(
            area, [day], "validation", DEVELOPMENT, uuid4().hex, lead_minutes=2
        ) as audit:
            audit.policy([], [42])
            audit.begin(day)
            record_usage([day], "validation", SEOUL)
            forecast = inputs.load_average(args.drive_root, day)
            data = audit.load_day(inputs, args.drive_root, day, area.directory("cache"))
            audit.inspect(data, selected=forecast)
            result = compare(data, forecast)
            result.update(identity=identity, day=str(day), inputs=data.summary())
            tmp = path.with_suffix(f".{uuid4().hex}.tmp")
            try:
                tmp.write_text(
                    json.dumps(result, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
                tmp.rename(path)
            finally:
                tmp.unlink(missing_ok=True)
            rows.append(result)
            audit.published = True
            del data, forecast
            gc.collect()
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
