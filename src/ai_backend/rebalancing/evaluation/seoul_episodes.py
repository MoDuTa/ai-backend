"""서울 독립일(V0)·물리 연속(V2) 진단. 정식 채택 결과나 지도 재생에 섞지 않는다."""

import json
import re
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.publish_directory import publish_directory

from ..day_cache import DayCache
from ..fieldops.dispatch_checkpoint import dispatch_record
from ..independent_run import IndependentDays
from ..regions import SEOUL, get_region
from .day import ratio, run_day
from .independent_metrics import (
    MATRIX_POLICIES,
    POLICIES,
    SampleCollector,
    _common_rows,
    _service,
)
from .recording import checksum, encode
from .request_samples import RENT
from .seoul_boundary import movement
from .seoul_continuity import SeoulContinuation

SCHEMA = "seoul-episodes-v1"


def blocks(length):
    from .independent_comparison import STARTS

    if type(length) is not int or length not in (3, 7):
        raise ValueError("서울 연속 진단은 3일 또는 7일입니다.")
    return tuple(
        tuple(start + timedelta(days=i) for i in range(length))
        for start in STARTS[SEOUL]
    )


class Activation:
    """10분 구간 시작 잔액으로 계산한다. 구간 중 소진 시각은 원장을 따로 본다."""

    def __init__(self, remaining, *, daily_remaining=None):
        self.remaining = remaining
        self.daily_remaining = daily_remaining
        self.service = Counter()
        self.counts = Counter(
            available_steps=0, proposal_steps=0, funded_steps=0, candidate_steps=0
        )

    def record(self, result):
        # 회차 시작 시점에 두 원장에서 모두 감당할 수 있는 금액으로 판정한다.
        available = min(
            (v for v in (self.remaining, self.daily_remaining) if v is not None),
            default=None,
        )
        self.counts["available_steps"] += int(available is None or available >= 100)
        amounts = {a.mileage.points for a in result.plan.decision.actions.values()} - {
            0
        }
        self.counts["proposal_steps"] += bool(amounts)
        self.counts["funded_steps"] += any(
            available is None or p <= available for p in amounts
        )
        self.counts["candidate_steps"] += any(
            o.candidate and o.aware for o in result.opportunities
        )
        terms = result.reward.seoul
        self.service.update(
            daily_distance_m=round(terms.distance_km * 1000),
            daily_empty=terms.empty_minutes,
            daily_excess=terms.excess_minutes,
        )
        self.remaining = (
            result.closing_budget.remaining if result.closing_budget else None
        )
        # 매일 새 계측기를 만든다. 자정 직후 다음 날 배정액을 전날 회차에 쓰지 않는다.
        if self.daily_remaining is not None:
            self.daily_remaining -= result.approved_points


def _play(
    prepared,
    day,
    policy,
    model,
    meta,
    progress,
    link,
    originals,
    terminal,
    *,
    meter=None,
    weekly=False,
):
    from .independent_comparison import _budget_evidence, _seoul_exposure

    seed = meta["seed"]
    engine, fleet, _ = prepared.build(
        day,
        seed,
        policy,
        model=None if policy == "C0" else model,
        continuation=None if weekly else link,
        carry=link if weekly else None,
        comparison_campaign=meter.today if policy == "C0" else None,
    )
    signature = engine.input_signature()
    if dispatch_record({str(day): signature}, prepared.dispatch) != meta["dispatch"]:
        raise ValueError("서울 연속 검증 배차 판본 불일치")
    initial = engine.balance
    monthly, daily = engine.budget, engine.daily_budget
    activation = Activation(
        monthly.remaining if monthly else None,
        daily_remaining=daily.remaining if daily else None,
    )
    collector = SampleCollector(engine, signature=signature, originals=originals)

    def observe(result):
        if meter:
            meter.record(result)
        activation.record(result)
        collector.on_step(result)

    report = run_day(
        engine,
        mock=False,
        on_step=observe,
        terminal=terminal,
        progress=progress,
        weights=prepared.experiment.weights,
    )
    sample = collector.finish(report, day=str(day), seed=seed, policy=policy)
    if meter and terminal:
        meter.payments(engine.settlement.payments)
    # 이 진단의 피크는 출근 시간만 사용한다. 다음 날 도착한 전날 요청은 제외한다.
    morning = sample.peaks[RENT].copy()
    morning.fill(False)
    for trip in engine.input_trips:
        if 7 <= trip.start.hour < 9 and trip.start.date() == day:
            morning[sample.sample.source.index[trip.trip_id]] = True
    budget = (
        _budget_evidence(report)
        if policy != "C0"
        else {
            "potential_points": report["mileage"]["episode_potential_points"],
            "opening_remaining": None,
            "remaining_after_settlement": None,
            "below_100_at": None,
            "zero_at": None,
        }
    )

    if (
        budget["remaining_after_settlement"]
        != (engine.budget.remaining if engine.budget else None)
        or sample.meta["distance_m"] != fleet.metrics["distance_m"]
    ):
        raise ValueError("서울 일별 지급 원장·차량 거리 불일치")
    details = {
        "budget": budget,
        **activation.counts,
        **activation.service,
        **_seoul_exposure(report),
        "boundary": report["seoul_boundary"],
        "settlement": report["settlement"],
        "trips_sha256": signature["trips_sha256"],
        "daily_approved": report["mileage"]["approved_points"],
        "closing_inventory": report["final"],
    }
    following = None
    if not terminal:
        carry = (
            (
                engine.mileage_state,
                engine.walk_opening,
                tuple(engine.in_transit.values()),
            )
            if weekly
            else SeoulContinuation(engine)
        )
        _, walks, rides = carry if weekly else carry.carry
        following = (carry, collector.next_originals(rides, walks))
    midnight = engine.settlement.midnight.balance if terminal else engine.balance
    return sample, details, initial, midnight, following, morning


def _run_block(prepared, days, model, variants, meta, progress, comparison):
    names = MATRIX_POLICIES if variants else POLICIES
    if comparison:
        names = (*names, "C0")
    carry = {}
    prior = {}
    for i, day in enumerate(days):
        samples = []
        extras = {}
        meters = {}
        mornings = {}
        for mode in ("V0", "V2"):
            for name in names:
                key = mode + ":" + name
                if comparison:
                    meters[key] = comparison.meter(day)
                link, originals = carry.pop(key, (None, None))

                def tick(step, label=f"{day} {key}"):
                    progress(f"{label} · {step}/144")

                tick(0)
                sample, details, opening, closing, following, mornings[key] = _play(
                    prepared,
                    day,
                    name,
                    variants.get(name, model),
                    meta,
                    tick,
                    link,
                    originals,
                    mode == "V0" or i == len(days) - 1,
                    meter=meters.get(key),
                )
                if following:
                    carry[key] = following
                details["boundary_change"] = (
                    None
                    if i == 0
                    else (
                        link.audit
                        if mode == "V2"
                        else movement(prior[key], opening, reset=True)
                    )
                )
                prior[key] = closing
                extras[key] = details
                samples.append(replace(sample, meta={**sample.meta, "policy": key}))
        if comparison:
            comparison.add(day, samples, meters)
        for sample in samples:
            sample.peaks[RENT] = mornings[sample.meta["policy"]]
        # 동일 원본에 대해 두 모드와 모든 정책의 판정 가능한 공통 요청만 집계한다.
        for row in _common_rows(samples, tuple(extras)):
            key = row["policy"]
            mode, name = key.split(":", 1)
            morning = row.pop("peak")
            yield {
                **row,
                **extras[key],
                "policy": name,
                "mode": mode,
                "index": i + 1,
                "morning": morning,
            }


def summarize(rows):
    result = []
    for mode, name in dict.fromkeys((r["mode"], r["policy"]) for r in rows):
        group = [r for r in rows if (r["mode"], r["policy"]) == (mode, name)]
        morning = _service([r["morning"] for r in group if r["index"] > 1])
        totals = {
            k: sum(r[k] for r in group)
            for k in (
                "empty_minutes",
                "excess_minutes",
                "above_400_minutes",
                "distance_m",
                "approved_points",
                "daily_approved",
                "daily_distance_m",
                "daily_empty",
                "daily_excess",
                "available_steps",
                "proposal_steps",
                "funded_steps",
                "candidate_steps",
            )
        }
        result.append(
            {
                "mode": mode,
                "policy": name,
                **_service(group),
                **totals,
                "morning": morning,
                "days": len(group),
                "potential_points": sum(r["budget"]["potential_points"] for r in group),
                "activation_rate": ratio(totals["funded_steps"], 144 * len(group)),
                "unsettled": sum(r["unsettled_trips"] for r in group if r["terminal"]),
            }
        )
    return result


def folder():
    return get_region(SEOUL).directory("experiments") / "episode-diagnostics"


def save(report):
    root = folder()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        path = stage / "summary.json"
        path.write_text(encode(report), encoding="utf8")
        (stage / "COMPLETE").write_text(checksum(path), encoding="ascii")
        publish_directory(stage, root / report["independent_batch"])


def read(key):
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("서울 진단 ID 오류")
    path = folder() / key / "summary.json"
    if checksum(path) != path.with_name("COMPLETE").read_text(encoding="ascii"):
        raise ValueError("서울 진단 파일 변경")
    report = json.loads(path.read_text(encoding="utf8"))
    if (
        report["schema"] != SCHEMA
        or report["region"] != SEOUL
        or report["independent_batch"] != key
        or report["summary"] != summarize(report["rows"])
    ):
        raise ValueError("서울 진단 요약 불일치")
    if "campaign" in report:
        from .campaign_comparison import verify_comparison

        verify_comparison(report)
    return report


def evaluate(
    length,
    drive,
    area,
    originals,
    experiment,
    dispatch,
    model,
    variants,
    meta,
    holidays,
    progress,
    comparison=None,
):
    from .independent_comparison import _fixed

    groups = blocks(length)
    days = tuple(d for group in groups for d in group)
    with DayCache(days) as cache:
        prepared = IndependentDays(
            drive,
            area,
            days,
            meta["purpose"],
            cache,
            experiment,
            dispatch=dispatch,
            daily_budget=meta.get("daily_budget", False),
        )
        if {d.isoformat() for d in prepared.holidays} != set(holidays) or (
            variants and variants["T"].holidays != prepared.holidays
        ):
            raise ValueError("서울 진단 공휴일 판본 불일치")
        for day in days:
            prepared.add(day, *originals.get(day))
        rows = [
            row
            for group in groups
            for row in _run_block(
                prepared, group, model, variants, meta, progress, comparison
            )
        ]
        report = {
            **meta,
            "schema": SCHEMA,
            "length": length,
            "fixed": _fixed(prepared),
            "diagnostic_only": True,
            "rows": rows,
            "summary": summarize(rows),
        }
        if comparison:
            report["campaign"] = comparison.report()
        progress("서울 연속 진단 저장")
        save(report)


def list_reports():
    root = folder()
    labels = {}
    if root.is_dir():
        for path in root.iterdir():
            if not (path / "COMPLETE").is_file():
                continue
            try:
                batch = read(path.name)
                suffix = " · C0 포함" if "campaign" in batch else ""
                if batch.get("daily_budget"):
                    suffix += " · 일일 한도 ON"
                labels["episode-" + path.name] = (
                    f"{batch['created']} · 서울 {batch['length']}일 이월 진단 · {batch['model_id']}{suffix}"
                )
            except (OSError, TypeError, ValueError, KeyError, IndexError):
                continue
    return dict(sorted(labels.items(), key=lambda item: item[1], reverse=True))
