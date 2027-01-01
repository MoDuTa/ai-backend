"""서울 학습일 14일에서 C1·C2·C3만 비교한다. 채택 판정과 공유 기준표는 변경하지 않는다."""

import argparse
import csv
import json
from calendar import monthrange
from hashlib import sha256
from io import StringIO
from pathlib import Path
from uuid import uuid4

import ortools

from ai_backend.simulation.archive_batch import archive_batch

from ..date_split_sharing import verify_registered_split
from ..day_cache import DayCache
from ..engine.budget import _encoded, _publish_once
from ..engine.events import EventKind
from ..experiment_settings import Experiment
from ..fieldops.routing_settings import DEFAULT_DISPATCH
from ..independent_run import IndependentDays
from ..mileage_rules import COST_PER_POINT, DETOUR_M, EXCESS_WEIGHT, RULES, VERSION
from ..regions import SEOUL, get_region
from ..version import code_hash
from .calibrate import SEED, selected
from .day import ratio, run_day
from .holdout import record_usage
from .independent_comparison import _seoul_exposure
from .independent_metrics import SampleCollector, _common_rows, _metrics
from .independent_preflight import _check_inputs
from .preflight import Preflight

TOTALS = (
    "rental_points",
    "return_points",
    "empty_minutes",
    "excess_minutes",
    "above_400_minutes",
    "picked_up",
    "delivered",
    "unsettled_trips",
    "unsettled_points",
)


def folder():
    return get_region(SEOUL).directory("experiments") / "mileage_rules"


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish_once(
        path,
        _encoded({"data": data, "sha256": sha256(_encoded(data)).hexdigest()}),
        label="규칙 비교",
    )


def _read(path):
    record = json.loads(path.read_bytes())
    if record["sha256"] != sha256(_encoded(record["data"])).hexdigest():
        raise ValueError(f"규칙 비교 체크섬 오류: {path.name}")
    return record["data"]


def _measure(engine, signature, day, name, progress):
    collector = SampleCollector(engine, signature=signature)
    report = run_day(
        engine, mock=False, on_step=collector.on_step, progress=progress, terminal=True
    )
    sample = collector.finish(report, day=day.isoformat(), seed=SEED, policy=name)
    daily = sample.meta
    mileage = report["mileage"]
    budget = mileage["budget"]
    # 월말에는 자정 이후 정산액을 다음 달 원장에서 차감한다. 승인 총액에는 계속 포함한다.
    next_month = (
        daily["approved_points"] - mileage["approved_points"]
        if day.day == monthrange(day.year, day.month)[1]
        else 0
    )
    remaining = budget["opening_remaining"] - (daily["approved_points"] - next_month)
    if (
        not 0 <= daily["approved_points"] <= mileage["episode_potential_points"]
        or remaining < 0
    ):
        raise ValueError("승인액과 월별 잔액을 확인하세요.")
    daily.update(
        _seoul_exposure(report),
        monthly_limit=budget["limit"],
        opening_remaining=budget["opening_remaining"],
        potential_points=mileage["episode_potential_points"],
        next_month_points=next_month,
        remaining_after_settlement=remaining,
        offer_unavailable_at=budget["offer_unavailable_at"],
        exhausted_at=budget["exhausted_at"],
    )
    if "daily" in budget:
        cap = budget["daily"]
        daily.update(
            day_limit=cap["limit"],
            day_remaining=cap["closing_remaining"],
            day_paid=cap["approved_points"],
            day_below_100_at=cap["below_100_at"],
            day_denied=cap["denied"],
        )
    for kind in (EventKind.RENTAL, EventKind.RETURN):
        key = kind.name.lower()
        daily[key + "_points"] = report["mileage"][key]["approved_points"] + sum(
            p.approved for p in engine.settlement.payments if p.kind == kind
        )
    if daily["rental_points"] + daily["return_points"] != daily["approved_points"]:
        raise ValueError("대여·반납 승인액 합계가 정산 원장과 다릅니다.")
    # 당일 작업량만 분리한다. 자정을 넘긴 부분은 거리·작업시간 정산에만 포함한다.
    for key in ("picked_up", "delivered"):
        daily[key] = report["dispatch"][key]
    return sample


def _compare_day(prepared, day, context, progress, reuse):
    samples = []
    for name in RULES:

        def tick(step, name=name):
            progress(f"{name} · {step}/144")

        tick(0)
        engine = prepared.engine(day, SEED, name)
        signature = engine.input_signature(include_opening_evidence=True)
        _check_inputs(signature, SEOUL, day, SEED, True, historical=True)
        digest = sha256(_encoded(signature)).hexdigest()
        if not samples:
            identity = dict(**context, day=str(day), seed=SEED, input_sha256=digest)
            path = (
                folder() / "days" / (sha256(_encoded(identity)).hexdigest() + ".json")
            )
            if reuse and path.exists():
                saved = _read(path)
                if saved["identity"] != identity:
                    raise ValueError("저장된 규칙 비교 입력이 다릅니다.")
                progress("완료일 재사용")
                return saved["rows"]
        elif identity["input_sha256"] != digest:
            raise ValueError(
                f"{day} {name}의 초기 자료·원장·예측·차량 조건이 다릅니다."
            )
        sample = _measure(engine, signature, day, name, tick)
        sample.meta["input_sha256"] = digest
        samples.append(sample)
        del engine
    rows = _common_rows(samples, RULES)
    if reuse:
        _save(path, {"identity": identity, "rows": rows})
    return rows


def summarize(rows, days):
    expected = [(str(day), name) for day in days for name in RULES]
    if (
        len(set(days)) != 14
        or len(days) != 14
        or [(r["day"], r["policy"]) for r in rows] != expected
    ):
        raise ValueError("14일의 C1·C2·C3 결과가 모두 필요합니다.")
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        if any(
            r["region"] != SEOUL or r["seed"] != SEED or not r["terminal"]
            for r in group
        ) or any(
            len({r[key] for r in group}) != 1
            for key in (
                "input_sha256",
                "opening_remaining",
                "rental_attempts",
                "return_attempts",
                "requests",
            )
        ):
            raise ValueError("서울 비교 조건과 방향별 공통 분모를 확인하세요.")
    totals = {}
    for rule in RULES:
        subset = [r for r in rows if r["policy"] == rule]
        metrics = _metrics(subset)
        totals[rule] = {
            **metrics,
            **{k: sum(r[k] for r in subset) for k in TOTALS},
            "exhausted_days": sum(r["exhausted_at"] is not None for r in subset),
            "unsettled_days": sum(not r["settled"] for r in subset),
            "common_rental_share": ratio(
                metrics["rental_attempts"], metrics["full"]["rental"]["original"]
            ),
        }
    return totals


def compare_rules(drive, *, progress=print, reuse=True, daily_budget=False):
    area = get_region(SEOUL)
    split = verify_registered_split(drive, SEOUL)
    days = selected(split)
    context = {
        "version": VERSION,
        "split": split.identity(),
        "daily_budget": daily_budget,
        "code_sha256": code_hash(),
        "ortools": ortools.__version__,
    }
    inputs = area.inputs()
    key = uuid4().hex
    rows = []
    with (
        archive_batch(),
        Preflight(
            area, days, "training", "main", key, lead_minutes=2, historical=True
        ) as audit,
    ):
        audit.policy([str(day) for day in days], [SEED])
        for index, day in enumerate(days, 1):

            def update(text, index=index, day=day):
                progress(f"{index}/14 · {day} · {text}")

            update("입력 점검")
            audit.begin(day)
            record_usage([day], "training", SEOUL)
            with DayCache([day]) as store:
                prepared = IndependentDays(
                    drive,
                    area,
                    [day],
                    "main",
                    store,
                    Experiment(lead_minutes=2),
                    daily_budget=daily_budget,
                )
                forecast = inputs.load_average(drive, day)
                raw = audit.load_day(inputs, drive, day, area.directory("cache"))
                audit.inspect(raw, selected=forecast)
                prepared.add(day, raw, forecast)
                del raw, forecast
                rows.extend(_compare_day(prepared, day, context, update, reuse))
                del prepared
    if verify_registered_split(drive, SEOUL).identity() != split.identity():
        raise ValueError(
            "실행 중 날짜표가 바뀌었습니다. 같은 날짜표로 다시 실행하세요."
        )
    result = {
        **context,
        "id": key,
        "region": SEOUL,
        "purpose": "training_diagnostic",
        "days": list(map(str, days)),
        "seed": SEED,
        "routing": DEFAULT_DISPATCH.routing_preset,
        "cadence": DEFAULT_DISPATCH.cadence.value,
        "forecast": "HistoricalAveragePredictor",
        "lead_minutes": 2,
        "history": "U2",
        "supply_percent": 80,
        "delay_percent": 0,
        "reuse": reuse,
        "c3": {
            "cost_per_point": COST_PER_POINT,
            "excess_weight": EXCESS_WEIGHT,
            "detour_m": DETOUR_M,
        },
        "summary": summarize(rows, days),
        "rows": rows,
    }
    _save(folder() / f"{key}.json", result)
    return result


def read_comparison(key):
    if (
        not isinstance(key, str)
        or len(key) != 32
        or any(c not in "0123456789abcdef" for c in key)
    ):
        raise ValueError("비교 결과 ID를 확인하세요.")
    result = _read(folder() / f"{key}.json")
    if (
        result["version"] != VERSION
        or result["id"] != key
        or any(
            ("day_limit" in row) is not result.get("daily_budget", False)
            for row in result["rows"]
        )
        or result["summary"] != summarize(result["rows"], result["days"])
    ):
        raise ValueError("규칙 비교 판본 또는 합계가 다릅니다.")
    return result


def daily_csv(result):
    stream = StringIO()
    keys = (
        "day",
        "policy",
        "seed",
        "rental_attempts",
        "rental_failures",
        "return_attempts",
        "return_failures",
        "requests",
        "abandonments",
        "monthly_limit",
        "opening_remaining",
        "day_limit",
        "day_paid",
        "day_remaining",
        "day_below_100_at",
        "day_denied",
        "potential_points",
        "approved_points",
        "next_month_points",
        "remaining_after_settlement",
        "offer_unavailable_at",
        "exhausted_at",
        "distance_m",
        "work_seconds",
        *TOTALS,
        "data_coverage",
        "input_sha256",
    )
    writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(result["rows"])
    return stream.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument(
        "--daily-budget", action="store_true", help="지자체 일일 한도 적용"
    )
    parser.add_argument(
        "--fresh", action="store_true", help="완료일 캐시를 읽거나 쓰지 않고 재실행"
    )
    args = parser.parse_args()
    result = compare_rules(
        args.drive,
        reuse=not args.fresh,
        progress=lambda msg: print(msg, flush=True),
        daily_budget=args.daily_budget,
    )
    path = folder() / result["id"]
    path.with_suffix(".csv").write_bytes(daily_csv(result))
    for name, metrics in result["summary"].items():
        print(
            name,
            metrics["rental_failures"],
            "/",
            metrics["rental_attempts"],
            "· 승인",
            metrics["approved_points"],
            "P",
        )
    print(path.with_suffix(".json"))


if __name__ == "__main__":
    main()
