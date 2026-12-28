"""서울 하루 처리량 측정. 실행 예와 측정 경계는 docs/experiments/reports/seoul-rl.md 참고."""

import argparse
import gc
import itertools
import json
import os
import re
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as clock
from time import process_time
from unittest.mock import patch

import numpy as np

from ai_backend.rebalancing.adapters import seoul
from ai_backend.rebalancing.adapters.opening import with_opening
from ai_backend.rebalancing.benchmark import _peak_bytes
from ai_backend.rebalancing.contracts import Demand, StationForecast
from ai_backend.rebalancing.engine import CitizenResponse, core
from ai_backend.rebalancing.engine.balance import Fleet
from ai_backend.rebalancing.engine.inventory import InventoryPlanner
from ai_backend.rebalancing.engine.mileage import (
    DEFAULT_MONTHLY_BUDGET,
    MileageLedger,
    experiment_limits,
)
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.evaluation.holdout import record_usage
from ai_backend.rebalancing.evaluation.scenarios import scenario_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops import vehicles
from ai_backend.rebalancing.observations import RECENT_COLUMNS
from ai_backend.rebalancing.policies import ForecastMileage, NoMileage
from ai_backend.rebalancing.predictors import FixedDemandPredictor
from ai_backend.rebalancing.regions import get_region


class Meter:
    """중첩된 구간은 가장 안쪽에서 한 번만 집계한다."""

    def __init__(self):
        self.times = Counter()
        self.calls = Counter()
        self.stack = []
        self.totals = Counter()
        self.coverage = []
        self.inference_ms = {"features": [], "models": [], "total": []}

    def decision(self, city):
        # step 이후의 info는 다음 관측이다. 행동을 고르기 직전의 행만 분모에 넣는다.
        valid = city.recent_valid[city.active]
        self.coverage.append(
            {
                "at": city.at.isoformat(),
                "registered": len(city.active),
                "active": int(city.active.sum()),
                "complete_recent": int(valid.all(axis=1).sum()),
                "valid_recent": dict(
                    zip(RECENT_COLUMNS, valid.sum(axis=0).tolist(), strict=True)
                ),
                "inactive": dict(
                    Counter(reason for reason in city.inactive_reason if reason)
                ),
            }
        )

    @contextmanager
    def section(self, key):
        self.stack.append(0.0)
        start = clock()
        try:
            yield
        finally:
            elapsed = clock() - start
            if key in self.inference_ms:
                self.inference_ms[key].append(1000 * elapsed)
            self.times[key] += elapsed - self.stack.pop()
            self.calls[key] += 1
            if self.stack:
                self.stack[-1] += elapsed

    def record_step(self, before, result):
        after = result.balance
        if after.total - before.total != after.net_inflow - before.net_inflow:
            raise RuntimeError("회차별 자전거 수량 보존 불일치")
        if result.approved_points != result.reward.seoul.approved_points:
            raise RuntimeError("승인 원장과 보상 지급액 불일치")
        # 소요시간 0분 운행은 대여 직후 같은 시각에 반납할 수 있다.
        # 동시 사건의 종류를 재정렬하지 않고 실제로 처리한 순서를 센다.
        for left, right in itertools.pairwise(result.events):
            if left.at > right.at:
                raise RuntimeError("시뮬레이션 사건 시각 역전")
            if left.at == right.at:
                key = f"same_time_{left.kind.name}_{right.kind.name}"
                self.totals[key] += 1
        self.totals.update(asdict(result.reward.seoul))
        self.totals.update(
            balanced_steps=1,
            events=len(result.events),
            offers=len(result.choices),
            payments=len(result.payments),
            approved_payments=sum(p.approved > 0 for p in result.payments),
            assigned=len(result.new_assignments),
            completed=len(result.completed_tasks),
            delivered=sum(t.delivery for t in result.completed_tasks),
            picked_up=sum(t.pickup for t in result.completed_tasks),
        )

    def wrap(self, stack, obj, name, key):
        original = getattr(obj, name)

        def measured(*args, **kwargs):
            label = key if isinstance(key, str) else key(*args, **kwargs)
            if name == "_execute_step":
                before = args[0].balance
            with self.section(label):
                result = original(*args, **kwargs)
            if name == "_execute_step":
                with self.section("B16"):
                    self.record_step(before, result)
            return result

        stack.enter_context(patch.object(obj, name, measured))

    def instrument(self, stack, predictor, label):
        for obj, name, key in [
            (core.SimulationEngine, "_execute_step", "interval_other"),
            (Fleet, "apply", "B03"),
            (CitizenResponse, "choose", "B04"),
            (MileageLedger, "settle", "B05"),
            (MileageLedger, "quote", "B05"),
            (InventoryPlanner, "observe", "B08"),
            (core, "score_interval", "B15"),
            (vehicles.VehicleFleet, "dispatch", "B11"),
            (vehicles.VehicleFleet, "start", "B14"),
            (vehicles.VehicleFleet, "complete", "B14"),
            (vehicles.VehicleFleet, "finish", "B14"),
            (vehicles, "solve", lambda *a: "B12" if a[7] else "B13"),
        ]:
            self.wrap(stack, obj, name, key)
        if getattr(predictor, "internal_120m", False):
            self.wrap(stack, type(predictor), "predict", "total")
            self.wrap(stack, type(predictor), "batch", "features")
            self.wrap(stack, type(predictor), "score", "models")
        elif predictor:
            self.wrap(stack, type(predictor), "predict", label)


def load(args):
    day = args.day
    record_usage([day], "benchmark", "seoul")
    adapter = get_region("seoul").inputs()
    original = seoul.daily_trips

    def read_cached(drive, day, cache, *, months):
        for d in [day, day.replace(day=1) - timedelta(days=1)]:
            month = d.strftime("%Y-%m")
            path = cache / f"trips-v2-{month}-{args.cache_id}.parquet"
            if not path.is_file():
                raise FileNotFoundError(
                    f"해당 판본의 운행 캐시가 없습니다. {path.name}"
                )
            months[month] = path
        following = (day.replace(day=1) + timedelta(days=32)).strftime("%Y-%m")
        next_path = cache / f"trips-v2-{following}-{args.cache_id}.parquet"
        months[following] = next_path if next_path.is_file() else None
        return original(drive, day, cache, months=months)

    timings = []
    for _ in range(2):
        start = clock()
        with patch.object(
            seoul, "daily_trips", read_cached if args.cache_id else original
        ):
            data = adapter.load_day(args.drive, day, args.cache)
            data = with_opening(
                data, args.drive, args.cache, "seoul", args.lead_minutes
            )
        timings.append(clock() - start)
        if len(timings) == 1:
            summary = data.summary()
            del data
    if data.summary() != summary:
        raise ValueError("입력 재조회 결과 불일치")
    print(summary, timings, flush=True)
    return replace(data, initial=mock_network(data.initial, data.locations, 6)), timings


def forecast(args, meta, *, dynamic=False):
    """저장 피처를 이용하는 기존 모델 C 경로. 실제 추론 비용과 하루 캐시 비용을 분리한다."""
    from ai_backend.rebalancing.evaluation import supervised

    original = supervised.nonnegative_estimates
    probe = []

    def measure(scorer, batch):
        if not probe and batch.num_rows >= args.batch_rows:
            for _ in range(4):
                start = clock()
                original(scorer, batch.slice(0, args.batch_rows))
                probe.append(clock() - start)
        return original(scorer, batch)

    with TemporaryDirectory(dir=args.out) as tmp:
        source = supervised.ModelCSource(
            args.model,
            args.datasets,
            Path(tmp),
            (args.day,),
            lead_minutes=args.lead_minutes,
            dynamic=dynamic,
            drive=args.drive,
        )
        if dynamic:
            day = source(args.day)
            meta["inference"] = day.metadata
            return day
        with patch.object(supervised, "nonnegative_estimates", measure):
            day = source(args.day)
        meta[f"batch{args.batch_rows}_s"] = probe
        meta["cache_counts"] = [len(slot) for slot in day.slots]
        meta["model"] = args.model.name
        meta["model_input_sha256"] = day.metadata["sha256"]
        meta["generation_s"] = []
        for _ in range(args.repeats):
            del day
            start = clock()
            day = source(args.day)
            meta["generation_s"].append(clock() - start)
    return day


def run(args, data, mode, predictor, meter):
    routed = mode in ("06", "07", "08", "or")

    def factory(day, seed):
        return scenario_engine(
            data,
            predictor,
            NoMileage() if mode == "01" else ForecastMileage(),
            10 if routed else 0,
            CitizenResponse(seed=seed),
            experiment_limits(DEFAULT_MONTHLY_BUDGET),
            experiment=Experiment(lead_minutes=args.lead_minutes),
        )[0]

    with ExitStack() as stack:
        meter.instrument(
            stack,
            predictor,
            "average"
            if mode == "03"
            else "B06_proxy"
            if isinstance(predictor, FixedDemandPredictor)
            else "B06",
        )
        if mode in ("07", "08", "or"):
            from benchmark_rl_extra import advanced

            return advanced(args, data, mode, meter, factory, stack)
        with meter.section("B02"):
            engine = factory(args.day, args.seed)
        times = []
        for _ in range(args.steps):
            start = clock()
            engine.step()
            times.append(clock() - start)
        return times


def regression_summary(row):
    """Gym의 정책 적용률은 지점·회차 합계로 계산한다. 반복 간 차이는 평균으로 숨기지 않는다."""
    coverage = row["decision_coverage"]
    totals = row["totals"]
    if len(coverage) != row["steps"] or totals["balanced_steps"] != row["steps"]:
        raise ValueError("관측 또는 수량 보존 검사 회차 누락")
    active = registered = 0
    inactive = Counter()
    checkpoints = {}
    recent = Counter()
    complete = 0
    for item in coverage:
        if item["active"] + sum(item["inactive"].values()) != item["registered"]:
            raise ValueError(f"{item['at']} 정책 적용·제외 건수 불일치")
        active += item["active"]
        registered += item["registered"]
        inactive.update(item["inactive"])
        if "valid_recent" in item:
            recent.update(item["valid_recent"])
            complete += item["complete_recent"]
        slot = item["at"][11:16]
        if slot in {"00:00", "00:10", "00:30", "01:00"}:
            checkpoints[slot] = item
    return {
        "repeat": row["repeat"],
        "active": active,
        "registered": registered,
        "active_pct": 100 * active / registered if registered else None,
        "inactive": inactive,
        "checkpoints": checkpoints,
        "recent": {
            "complete": complete,
            "valid": recent,
            "valid_pct": {
                name: 100 * n / active if active else None for name, n in recent.items()
            },
        }
        if recent
        else None,
        "routing_calls": sum(row["calls"].get(k, 0) for k in ("B12", "B13")),
        "totals": totals,
    }


def summarize(out, mode):
    """워밍업을 제외한다. 분위수는 회차별 분위수의 평균이 아닌 전체 단계에서 계산한다."""
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out.glob(f"{mode}-*.json"))
        if p.stem != f"{mode}-0"
    ]
    if mode == "or":
        return {
            name: {
                "ms": [r["seconds"][name] * 1000 for r in rows],
                "meters": [r["totals"].get(name + "_meters") for r in rows],
                "units": [r["totals"].get(name + "_units") for r in rows],
            }
            for name in (f"OR{i:02}" for i in range(1, 8))
        }
    steps = np.concatenate([row["step_s"] for row in rows])
    wall = float(np.mean([row["wall_s"] for row in rows]))
    update = float(np.mean([row["seconds"].get("B17", 0) for row in rows]))
    summary = {
        "repeats": len(rows),
        "wall_mean_s": wall,
        "update_mean_s": update,
        "step_mean_ms": float(steps.mean() * 1000),
        "step_p50_p95_p99_ms": (np.percentile(steps, [50, 95, 99]) * 1000).tolist(),
        "peak_bytes": max(row["peak_bytes"] for row in rows),
        "hours_excluding_setup_eval": {
            str(n): wall * n / 144 / 3600
            for n in (10000, 50000, 100000, 300000, 500000, 1000000)
        }
        if rows[0]["steps"] == 144
        else None,
    }
    # P30 원본에는 관측별 기록이 없다. 미측정과 적용률 0%를 구분한다.
    if mode in ("07", "08") and any("decision_coverage" in row for row in rows):
        if not all("decision_coverage" in row for row in rows):
            raise ValueError("정책 적용률 계측 전후의 반복 결과가 섞였습니다.")
        summary["regression"] = [regression_summary(row) for row in rows]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/rebalancing_cache"))
    parser.add_argument(
        "--cache-id",
        help="전월·당월에 같은 원본 판본의 기존 v2 캐시를 지정할 때만 사용",
    )
    parser.add_argument("--day", type=date.fromisoformat, default=date(2025, 7, 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--state-width",
        type=int,
        choices=(56, 77),
        default=56,
        help="07·08 정책 입력 열 수",
    )
    parser.add_argument("--lead-minutes", type=int, choices=(0, 2), default=0)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="08 PPO 장치"
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="고정 가능한 모델 C 120분 폴더. 06~08에서 생략하면 가상 수요",
    )
    parser.add_argument("--datasets", type=Path, default=Path("data/training_sets"))
    parser.add_argument(
        "--steps", type=int, default=144, choices=range(1, 145), metavar="1..144"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["01", "02", "03", "04", "05", "06", "07", "08", "or"],
        default=["01", "02", "03"],
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cache_id and not re.fullmatch("[0-9a-f]{20}", args.cache_id):
        parser.error("cache-id는 trips-v2 파일명의 20자리 해시입니다.")
    if {"04", "05"}.intersection(args.modes) and not args.model:
        parser.error("04·05에는 --model이 필요합니다.")
    if args.repeats < 1:
        parser.error("반복 횟수는 양수여야 합니다.")
    args.out.mkdir(parents=True, exist_ok=False)
    data, loads = load(args)
    args.batch_rows = len(data.initial.stations)
    import ortools

    meta = {
        "day": str(args.day),
        "lead_minutes": args.lead_minutes,
        "observation_mode": "development_assumed_receipt"
        if args.lead_minutes
        else "development_zero_lead",
        "seed": args.seed,
        "steps": args.steps,
        "cache_id": args.cache_id,
        "inputs": data.summary(),
        "B01_s": loads,
        "python": sys.version,
        "ortools": ortools.__version__,
        "cpu": os.getenv("PROCESSOR_IDENTIFIER"),
        "cores": os.cpu_count(),
        "ppo_device": args.device,
        "state_width": args.state_width,
    }
    for mode in args.modes:
        mode_meta = meta.copy()
        start = clock()
        predictor = None
        if mode == "03":
            predictor = get_region("seoul").inputs().load_average(args.drive, args.day)
        elif mode in ("04", "05", "06", "07", "08") and args.model:
            predictor = forecast(args, mode_meta, dynamic=mode == "05")
        elif mode != "01":
            predictor = FixedDemandPredictor(
                StationForecast(Demand(1, 1), Demand(1, 1), Demand(2, 2))
            )
        setup = clock() - start
        for i in range(args.repeats + 1):
            gc.collect()
            meter = Meter()
            cpu, start = process_time(), clock()
            times = run(args, data, mode, predictor, meter)
            wall = clock() - start
            count = meter.calls["B12"] + meter.calls["B13"]
            routing_s = meter.times["B12"] + meter.times["B13"]
            result = dict(
                **mode_meta,
                mode=mode,
                repeat=i,
                profile_s=setup,
                wall_s=wall,
                step_s=times,
                p_ms=(np.percentile(times, [50, 95, 99]) * 1000).tolist(),
                cpu_pct=(process_time() - cpu) * 100 / wall / (os.cpu_count() or 1),
                peak_bytes=_peak_bytes(),
                step_per_s=len(times) / sum(times) if mode != "or" else None,
                events_per_s=meter.totals["events"] / wall if mode != "or" else None,
                solver_mean_ms=1000 * routing_s / count if count else None,
                share_pct={k: 100 * v / wall for k, v in meter.times.items()},
                seconds=meter.times,
                calls=meter.calls,
                totals=meter.totals,
                decision_coverage=meter.coverage,
                inference_ms=meter.inference_ms,
            )
            with (
                meter.section("log_io"),
                (args.out / "metrics.jsonl").open("a", encoding="utf8") as log,
            ):
                print(
                    json.dumps(
                        {"mode": mode, "repeat": i, "totals": meter.totals},
                        allow_nan=False,
                    ),
                    file=log,
                )
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
            (args.out / f"{mode}-{i}.json").write_text(payload, encoding="utf-8")
            print(
                mode,
                i,
                round(wall, 3),
                meter.totals["events"],
                meter.calls["B12"] + meter.calls["B13"],
                flush=True,
            )
        (args.out / f"summary-{mode}.json").write_text(
            json.dumps(summarize(args.out, mode), indent=2, allow_nan=False),
            encoding="utf8",
        )
        del predictor


if __name__ == "__main__":
    main()
