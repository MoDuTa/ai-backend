"""두 시나리오의 10분 단위 진단과 정각 실측 기반의 독립 평가."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from math import isclose, sqrt
from time import perf_counter

from ..contracts import DemandPredictor, NetworkSnapshot
from ..engine import (
    BikeBalance,
    EventKind,
    Outcome,
    RewardTerms,
    SimulationEngine,
    StepReward,
)
from ..engine.citizens import SECONDS_PER_METER, retry_band
from ..engine.core import STEP
from ..engine.inventory import cumulative_net
from ..engine.rewards import REWARD_WEIGHTS
from .dispatch import schedule_visits
from .seoul_payments import SeoulPayments
from .seoul_rewards import SeoulRewardAudit

STEPS = timedelta(days=1) // STEP


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _travel(counts, choice, start, stop):
    # 자정 경계에 걸친 이동은 요청 수를 다시 늘리지 않고 당일 구간만 적산한다.
    option = choice.alternative
    duration = min(choice.at + option.delay, stop) - max(start, choice.at)
    mode = "walk" if choice.kind is EventKind.RENTAL else "ride"
    if choice.retry and choice.kind is EventKind.RENTAL:
        counts["retry_walk_seconds"] += duration.total_seconds()
        if choice.retry_draw is not None:
            counts[f"band_{retry_band(option.meters)}_walk_seconds"] += (
                duration.total_seconds()
            )
    counts[mode + "_seconds"] += duration.total_seconds()
    counts[mode + "_m"] += option.meters * (duration / option.delay)


def _citizen_stats(counts: Counter) -> dict:
    n = counts["opportunities"]
    return {
        **{
            key: counts[key]
            for key in (
                "opportunities",
                "carry_in",
                "aware",
                "candidates",
                "offers",
                "accepted",
                "completed",
                "failed",
                "unknown",
                "free_moves",
                "walk_m",
                "ride_m",
                "walk_seconds",
                "ride_seconds",
                "original_paid",
                "diverted_paid",
                "retry_paid",
            )
        },
        "awareness_rate": ratio(counts["aware"], n),
        "candidate_rate": ratio(counts["candidates"], n),
        "offer_rate": ratio(counts["offers"], n),
        "acceptance_rate": ratio(counts["accepted"], counts["offers"]),
        "failure_rate": ratio(counts["failed"], counts["completed"] + counts["failed"]),
        "detour_minutes": (counts["walk_seconds"] + counts["ride_seconds"]) / 60,
    }


def _balance(balance: BikeBalance) -> dict:
    return {**asdict(balance), "total": balance.total, "net_inflow": balance.net_inflow}


def _attempts(outcomes: Counter) -> dict:
    unknown = outcomes[Outcome.UNKNOWN_INVENTORY]
    attempts = outcomes.total() - unknown
    failed = attempts - outcomes[Outcome.APPLIED]
    return {
        "attempts": attempts,
        "unknown_attempts": unknown,
        "unknown_rate": ratio(unknown, outcomes.total()),
        "failures": failed,
        "failure_rate": ratio(failed, attempts),
        "outcomes": dict(outcomes),
    }


def _scores(terms: RewardTerms, weights) -> dict:
    return {
        **asdict(terms),
        "score": terms.score(weights=weights),
        "without_imbalance": terms.score(include_imbalance=False, weights=weights),
        "half_cost": terms.score(cost_scale=0.5, weights=weights),
        "double_cost": terms.score(cost_scale=2, weights=weights),
    }


def _reward_report(
    steps: list[StepReward], failures: Counter, mock: bool, weights
) -> dict:
    # 하루 동안 센터 소속은 고정된다. 소속이 없는 지점도 서울 합계에 포함한다.
    city = RewardTerms.total(step.seoul for step in steps)
    return {
        "weights": dict(weights),
        "losses": city.losses(weights=weights),
        "seoul": _scores(city, weights),
        "by_center": [
            {
                "center_id": key,
                **_scores(
                    RewardTerms.total(step.by_center[key] for step in steps), weights
                ),
            }
            for key in steps[0].by_center
        ],
        "most_first_failures": [
            {"station_no": key, "failures": failures[key]}
            for key in sorted(failures, key=lambda k: (-failures[k], k))[:10]
        ],
        "distance_measured": not mock,
        "handling_measured": not mock,
    }


def run_day(
    engine: SimulationEngine,
    *,
    mock: bool,
    progress: Callable[[int], None] | None = None,
    include_stations: bool = False,
    on_step: Callable | None = None,
    weights=REWARD_WEIGHTS,
    terminal: bool = True,
) -> dict:
    """on_step은 당일 재생 전용이다. 연속 실행은 마지막 날에만 terminal을 켠다."""
    start = engine.snapshot
    operating = getattr(engine, "operating_day", None)
    if operating:
        if (
            operating.preparing
            or start.at.hour != 1
            or start.at.minute
            or operating.terminal != terminal
        ):
            raise ValueError("대전 01시 운영일과 블록 종료 여부를 확인하세요.")
    elif start.at.hour or start.at.minute:
        raise ValueError("하루 실행은 한국 시간 자정부터 시작합니다.")
    initial = engine.balance
    rentals, returns, retry, trucks = Counter(), Counter(), Counter(), Counter()
    rental_retry = Counter()
    responses = {kind: Counter() for kind in (EventKind.RENTAL, EventKind.RETURN)}
    mileage = {kind: Counter() for kind in responses}
    limited_by = Counter()
    opening_budget = engine.budget
    calendar = None
    if operating and opening_budget:
        from .operating_budget import CalendarBudget, check_calendar_budget

        calendar = CalendarBudget(engine)
    daily = getattr(engine, "daily_budget", None)
    daily_stop = start.at if daily and daily.remaining < 100 else None
    seoul = (
        SeoulPayments(start.at, opening_budget)
        if engine.mileage_assumptions.get("seoul")
        else None
    )
    audit = SeoulRewardAudit() if seoul else None
    stopped_at = start.at if opening_budget and not opening_budget.can_offer else None
    # 노출 차단(잔액 부족)과 정확히 0P가 된 시각은 다르다. 시작부터 0P면 관측 시작 시각이다.
    exhausted_at = (
        start.at if opening_budget and opening_budget.remaining == 0 else None
    )
    midnight = start.at + timedelta(days=1)
    if operating:
        # 이전 운영일에 반납한 뒤 남은 보행만 이월한다. 출발·승인은 반복하지 않는다.
        for _, end, _ in engine.walk_opening.walks:
            seconds = (min(end, midnight) - start.at).total_seconds()
            responses[EventKind.RETURN]["walk_seconds"] += seconds
            responses[EventKind.RETURN]["walk_m"] += seconds / SECONDS_PER_METER
    for choice in engine.pending_choices.values():
        _travel(responses[choice.kind], choice, start.at, midnight)
    ranges = Counter()
    controls = Counter()
    fieldops = Counter()
    reward_steps = []
    station_failures = Counter()
    overflow_returns = Counter()
    over_rack_slots = 0
    excess_bike_slots = 0
    attempts = {key: Counter() for key in start.by_station} if include_stations else {}
    ready = sum(
        s.operating and s.inventory is not None and s.capacity > 0
        for s in start.stations
    )
    planning = execution = 0.0
    begin = perf_counter()
    for index in range(STEPS):
        before = perf_counter()
        actual = engine.snapshot
        full_plan = engine.full_plan
        budget = engine.budget
        if calendar:
            calendar.begin(engine)
            daily = engine.daily_budget
        plan = engine.plan()
        if mock:
            controls["visits"] += schedule_visits(engine)
        else:
            controls["visits"] += sum(len(tasks) for tasks in plan.by_center.values())
        planned = perf_counter()
        result = engine.step()
        if calendar:
            calendar.record(result.payments, result.closing_budget)
        if result.midpoint_plan is not None:
            controls["midpoint_visits"] += sum(
                len(tasks) for tasks in result.midpoint_plan.by_center.values()
            )
        if not mock:
            # Q·잔량·미배정은 매 점검의 표본 합계다. 실제 작업 실적과 합치지 않는다.
            for check in result.dispatch_checks:
                if check.requested_quantity:
                    fieldops[f"requested_{check.direction}"] += check.requested_quantity
                fieldops["retained"] += check.retained_quantity
                fieldops["cancelled"] += check.cancelled_quantity
                fieldops["unassigned"] += check.unassigned_quantity
                fieldops["emergency"] += int("emergency" in check.override_reason)
                fieldops["waiting"] += int(
                    "wait_for_completion" in check.override_reason
                )
            for task in result.new_assignments:
                controls["assigned_pickup"] += task.pickup
                controls["assigned_delivery"] += task.delivery
        if on_step is not None:
            on_step(result)
        if audit:
            audit.observe(result, actual)
        reward_steps.append(result.reward)
        planning += planned - before
        execution += perf_counter() - planned
        observation = plan.decision.observation
        # 매 구간 시작 시각의 관측치다. 성공한 초과 반납 건수와 지속시간 표본을 구분한다.
        for station in actual.stations:
            if (
                station.operating
                and station.capacity > 0
                and station.inventory is not None
                and station.inventory > station.capacity
            ):
                over_rack_slots += 1
                excess_bike_slots += station.inventory - station.capacity
        controls["forecasts"] += len(observation.projections)
        controls["with_range"] += len(
            observation.projections.keys() & observation.ranges.keys()
        )
        if full_plan:
            ranges.update(observation.range_status.values())
            controls["plans"] += 1
            controls["long"] += sum(
                p.after_120m is not None for p in observation.projections.values()
            )

        for opportunity in result.opportunities:
            counts = responses[opportunity.kind]
            counts["opportunities"] += 1
            counts["carry_in"] += int(opportunity.carry_in)
            counts["aware"] += int(opportunity.aware)
            counts["candidates"] += int(opportunity.candidate)
        if seoul:
            seoul.record(result.events, result.payments)
        for payment in result.payments:
            responses[payment.kind][payment.route + "_paid"] += payment.approved
            if daily and payment.approved:
                daily = replace(daily, remaining=daily.remaining - payment.approved)
                if daily.remaining < 100 and daily_stop is None:
                    daily_stop = payment.at
            mileage[payment.kind]["potential_points"] += payment.potential
            if budget and payment.approved:
                budget = replace(budget, remaining=budget.remaining - payment.approved)
                if not budget.can_offer and stopped_at is None:
                    stopped_at = payment.at
                if budget.remaining == 0:
                    exhausted_at = payment.at
            paid = mileage[payment.kind]
            paid["requested_points"] += payment.requested
            paid["approved_points"] += payment.approved
            paid["approved"] += int(payment.approved > 0)
            paid["partial"] += int(0 < payment.approved < payment.requested)
            paid["rejected"] += int(payment.approved == 0)
            if payment.approved < payment.requested:
                limited_by[payment.reason] += 1
        for choice in result.choices:
            counts = responses[choice.kind]
            if choice.retry:
                counts["free_moves"] += 1
            else:
                counts["offers"] += 1
                counts["accepted"] += int(choice.accepted)
            if choice.accepted:
                _travel(counts, choice, start.at, midnight)
        for move in result.midnight_pending:
            controls[move.kind.name.lower() + "_pending"] += 1
        for event in result.events:
            if (
                event.kind is EventKind.RETURN
                and event.outcome is Outcome.APPLIED
                and event.after > start.by_station[event.station_no].capacity
            ):
                overflow_returns["retry" if event.retry else "first"] += 1
            # 우회 완료는 실제 거래일에 기록한다. 이월된 첫 시도와 실패는 전날 마감했다.
            if event.kind is not EventKind.TRUCK:
                counts = responses[event.kind]
                if event.diverted:
                    if event.outcome is Outcome.APPLIED:
                        counts["completed"] += 1
                    elif event.outcome is Outcome.UNKNOWN_INVENTORY:
                        counts["unknown"] += 1
                    else:
                        counts["failed"] += 1
                if event.post_walk_m:
                    # 반납 후 보행은 시민 부담만 증가시킨다. 재고·보상 시계는 바꾸지 않는다.
                    seconds = min(
                        event.post_walk_m * SECONDS_PER_METER,
                        (midnight - event.at).total_seconds(),
                    )
                    counts["walk_seconds"] += seconds
                    counts["walk_m"] += seconds / SECONDS_PER_METER
            if event.kind is EventKind.TRUCK:
                trucks[event.outcome] += 1
                if event.outcome is Outcome.APPLIED:
                    change = (event.after or 0) - (event.before or 0)
                    controls["delivered"] += max(0, change)
                    controls["picked_up"] += max(0, -change)
                continue
            if event.kind is EventKind.RENTAL:
                outcomes = rental_retry if event.retry else rentals
            else:
                outcomes = retry if event.retry else returns
            outcomes[event.outcome] += 1
            if event.outcome is Outcome.UNKNOWN_INVENTORY:
                continue
            if include_stations:
                key = event.kind.name.lower() + ("_retry" if event.retry else "")
                row = attempts[event.station_no]
                row[key] += 1
                if event.outcome is not Outcome.APPLIED:
                    row[key + "_failed"] += 1
            if not event.retry and event.outcome is not Outcome.APPLIED:
                station_failures[event.station_no] += 1
        if progress and (index + 1) % 36 == 0:
            progress(index + 1)

    if engine.snapshot.at != start.at + timedelta(days=1):
        raise RuntimeError("다음 날 자정까지 실행하지 못했습니다.")
    if mock and trucks.total() != controls["visits"]:
        raise RuntimeError("모의 배차 요청과 차량 처리 건수가 다릅니다.")
    # 기존 planned는 10분 시작 시점의 방문 수다. 중간 재계획의 방문은 별도로 보존한다.
    dispatch = {
        "planned": controls["visits"],
        "outcomes": dict(trucks),
        "picked_up": controls["picked_up"],
        "delivered": controls["delivered"],
    }
    if not mock:
        dispatch.update(
            planned_at_5min=controls["midpoint_visits"],
            planned_total=controls["visits"] + controls["midpoint_visits"],
            fieldops_checks=dict(fieldops),
            assigned_pickup=controls["assigned_pickup"],
            assigned_delivery=controls["assigned_delivery"],
        )
    approved_points = sum(c["approved_points"] for c in mileage.values())
    budget_report = None
    if opening_budget:
        closing = result.closing_budget
        if not closing or (
            not calendar
            and opening_budget.remaining - closing.remaining != approved_points
        ):
            raise RuntimeError("월 예산 잔액과 마일리지 승인 합계가 일치하지 않습니다.")
        budget_report = {
            "period": "monthly",
            "limit": opening_budget.limit,
            "opening_remaining": opening_budget.remaining,
            "closing_remaining": closing.remaining,
            "utilization": ratio(closing.limit - closing.remaining, closing.limit),
            "offer_unavailable_at": stopped_at.isoformat() if stopped_at else None,
        }
        if daily and not calendar:
            budget_report["daily"] = {
                "limit": daily.limit,
                "approved_points": approved_points,
                "closing_remaining": daily.remaining,
                "below_100_at": daily_stop.isoformat() if daily_stop else None,
                "denied": limited_by.get("city_daily", 0),
            }
    # 자정 상태와 당일 원장은 실제 시각 기준으로 동결한다. 정산분은 마지막 보상에만 합친다.
    counts_at_midnight = engine.mileage_counts
    balance = engine.balance
    pending = Counter(c.kind for c in engine.pending_choices.values())
    settlement = None
    extra_points = 0
    potential_points = sum(c["potential_points"] for c in mileage.values())
    settlement_potential = 0
    if terminal:
        before = perf_counter()
        closing_day = engine.settle_day()
        settlement = closing_day.summary(weights)
        if operating:
            # 01시 이전에 시작한 반납 우회와 반납 후 보행만 실제 정산 시각까지 센다.
            stop = closing_day.final.snapshot.at
            counts = responses[EventKind.RETURN]
            for move in closing_day.midnight.moves:
                if move.kind is EventKind.RETURN:
                    _travel(counts, move, midnight, stop)
            seconds = sum(
                (min(end, stop) - midnight).total_seconds()
                for _, end, _ in closing_day.midnight.walk_opening.walks
            )
            seconds += sum(
                min(e.post_walk_m * SECONDS_PER_METER, (stop - e.at).total_seconds())
                for e in closing_day.events
                if e.post_walk_m
            )
            counts["walk_seconds"] += seconds
            counts["walk_m"] += seconds / SECONDS_PER_METER
        if calendar:
            calendar.record(closing_day.payments, engine.budget)
        if seoul:
            seoul.record(closing_day.events, closing_day.payments)
            audit.payments(closing_day.payments)
        reward_steps[-1] = reward_steps[-1].with_settlement(closing_day.reward)
        extra_points = closing_day.reward.seoul.approved_points
        # 월이 바뀌면 원장 누계가 초기화되므로 정산 사건에서 직접 합산한다.
        settlement_potential = sum(p.potential for p in closing_day.payments)
        execution += perf_counter() - before
    if budget_report is not None:
        # 독립일 마감 후 정산도 같은 처리월의 지급이면 포함한다. 자정 잔액은 변하지 않는다.
        if calendar:
            budget_report.update(calendar.finish(engine, extra_points))
            budget_report["period"] = "operating-day-v1"
            check_calendar_budget(budget_report, approved_points + extra_points)
        if (
            terminal
            and exhausted_at is None
            and (calendar or midnight.month == start.at.month)
        ):
            remaining = budget_report["closing_remaining"]
            for payment in closing_day.payments:
                remaining -= payment.approved
                if remaining == 0:
                    exhausted_at = payment.at
                    break
        budget_report["exhausted_at"] = (
            exhausted_at.isoformat() if exhausted_at else None
        )
    elapsed = perf_counter() - begin
    reward_report = _reward_report(reward_steps, station_failures, mock, weights)
    report = {
        "settlement": settlement,
        "scenario": "mock_dispatch" if mock else "no_truck",
        "lead_minutes": engine.lead_minutes,
        **({"station_attempts": attempts} if include_stations else {}),
        "steps": STEPS,
        "reward": reward_report,
        **({"seoul_reward": audit.summary(reward_report)} if audit else {}),
        "excess_percent": engine.excess_percent,
        "stations": len(start.stations),
        "centers": len(start.centers),
        "trucks": sum(c.active_trucks or 0 for c in start.centers),
        "elapsed_seconds": elapsed,
        "steps_per_second": STEPS / elapsed,
        "planning_seconds": planning,
        "execution_seconds": execution,
        "coverage": {
            "initialized": ready,
            "decision_slots": ready * STEPS,
            "forecast_60m": controls["forecasts"],
            "forecast_60m_rate": ratio(controls["forecasts"], ready * STEPS),
            "forecast_and_range": controls["with_range"],
            "forecast_and_range_rate": ratio(controls["with_range"], ready * STEPS),
            "full_plans": controls["plans"],
            "forecast_120m": controls["long"],
            "forecast_120m_rate": ratio(controls["long"], ready * controls["plans"]),
            "range_status_all_stations": dict(ranges),
            "range_calculations": engine.range_statistics,
        },
        "first_rental": {**_attempts(rentals), "pending": controls["rental_pending"]},
        "first_return": {**_attempts(returns), "pending": controls["return_pending"]},
        "return_capacity": {
            "limit": engine.return_limit.value,
            "accepted_above_racks": overflow_returns.total(),
            "first_above_racks": overflow_returns["first"],
            "retry_above_racks": overflow_returns["retry"],
            "over_rack_station_slots": over_rack_slots,
            "excess_bike_slots": excess_bike_slots,
        },
        "rental_retry": _attempts(rental_retry),
        "retry": _attempts(retry),
        "mileage": {
            "assumptions": engine.mileage_assumptions,
            "counts": counts_at_midnight,
            "episode_approved_points": approved_points + extra_points,
            "approved_points": approved_points,
            "potential_points": potential_points,
            "settlement_potential": settlement_potential,
            "episode_potential_points": potential_points + settlement_potential,
            "budget": budget_report,
            **(
                {
                    "seoul_thresholds": seoul.times,
                    "seoul_efficiency": seoul.efficiency(
                        approved_points + extra_points
                    ),
                }
                if seoul
                else {}
            ),
            "limited_by": dict(limited_by),
            **{
                kind.name.lower(): {
                    key: counts[key]
                    for key in (
                        "requested_points",
                        "potential_points",
                        "approved_points",
                        "approved",
                        "partial",
                        "rejected",
                    )
                }
                for kind, counts in mileage.items()
            },
        },
        "citizens": {
            kind.name.lower(): {
                **_citizen_stats(counts),
                **(
                    {"retry_walk_seconds": counts["retry_walk_seconds"]}
                    if kind is EventKind.RENTAL and engine.retry_profile is not None
                    else {}
                ),
                "pending": pending[kind],
            }
            for kind, counts in responses.items()
        },
        "dispatch": dispatch,
        "initial": _balance(initial),
        "final": _balance(balance),
        "balance_error": balance.total
        - initial.total
        - balance.net_inflow
        + initial.net_inflow,
    }
    if operating:
        audit_rows = engine.citizen_audit
        rentals_audit = audit_rows["rental"]
        rc = responses[EventKind.RENTAL]
        rentals_audit.update({k: v for k, v in rc.items() if k.startswith("band_")})
        if (
            sum(
                rentals_audit.get(key, 0)
                for key in ("started", "declined", "closed", "no_candidate")
            )
            != rentals[Outcome.EMPTY]
            or rentals_audit.get("started", 0) != rc["free_moves"]
        ):
            raise ValueError("대전 고갈 재탐색 분모·출발 건수 불일치")
        terms = reward_report["seoul"]
        for direction, counts in report["citizens"].items():
            counts["audit"] = audit_rows[direction]
            counts["detour_minutes"] -= counts.get("retry_walk_seconds", 0) / 60
        if (
            not isclose(
                sum(row["detour_minutes"] for row in report["citizens"].values()),
                terms["detour_minutes"],
                abs_tol=1e-7,
            )
            or not isclose(
                rc["retry_walk_seconds"] / 60, terms["retry_minutes"], abs_tol=1e-7
            )
            or terms["approved_points"] != approved_points + extra_points
        ):
            raise ValueError("실제 이동 시간 또는 승인액과 보상 불일치")
        report["operating_day"] = {
            "start": start.at.isoformat(),
            "end": midnight.isoformat(),
            "block": operating.block,
            "mode": operating.mode,
            "dj": operating.dj,
            "conflict": operating.conflict,
            "terminal": terminal,
            "handover": engine.boundary_audit,
            "history": engine.mileage_assumptions["history"],
            "midnight_plan": engine.plan_source,
        }
    if audit:
        from .seoul_boundary import midnight_audit

        closing_state = (
            engine.settlement.midnight
            if terminal
            else engine._closing_state(engine.mileage_state)
        )
        report["seoul_boundary"] = midnight_audit(
            initial, closing_state, engine.settlement
        )
        report["seoul_reward"]["execution"] = audit.execution(report)
    return report


def score_hourly(
    initial: NetworkSnapshot,
    predictor: DemandPredictor,
    hourly: Mapping[datetime, Mapping[str, int]],
) -> dict:
    """각 정각의 실측 재고에서 출발한다. 다음 정각 실측은 오차 계산에만 쓴다."""
    eligible = tuple(s for s in initial.stations if s.operating and s.capacity > 0)
    pairs = samples = 0
    stations = set()
    absolute = Counter()
    squared = Counter()
    for hour in range(24):
        at = initial.at + timedelta(hours=hour)
        current, actual = hourly.get(at, {}), hourly.get(at + timedelta(hours=1), {})
        # 모의 재고와 섞지 않고, 다음 실측의 존재 여부도 예측기에는 전달하지 않는다.
        snapshot = NetworkSnapshot(
            at,
            tuple(
                replace(s, inventory=current.get(s.station_no), neighbor_ids=())
                for s in eligible
            ),
            initial.centers,
        )
        forecasts = predictor.predict(snapshot, full_plan=False)
        for station in eligible:
            key = station.station_no
            if key not in current or key not in actual:
                continue
            pairs += 1
            if key not in forecasts:
                continue
            samples += 1
            stations.add(key)
            delta = cumulative_net(forecasts[key])[2]
            for model, prediction in (
                ("persistence", current[key]),
                ("historical_average", current[key] + delta),
            ):
                error = prediction - actual[key]
                absolute[model] += abs(error)
                squared[model] += error**2
    return {
        "eligible_station_hours": len(eligible) * 24,
        "observed_pairs": pairs,
        "common_samples": samples,
        "stations_with_samples": len(stations),
        "station_coverage": ratio(len(stations), len(eligible)),
        "slot_coverage": ratio(samples, len(eligible) * 24),
        "observed_pair_coverage": ratio(samples, pairs),
        "metrics": {
            name: {
                "mae": absolute[name] / samples if samples else None,
                "rmse": sqrt(squared[name] / samples) if samples else None,
            }
            for name in ("historical_average", "persistence")
        },
    }
