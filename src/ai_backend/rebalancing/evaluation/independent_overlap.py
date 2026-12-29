"""A10 · 마감 시점의 확정 작업과 지급 제안의 동시 대응을 사후에만 집계한다."""

from collections import Counter, defaultdict
from datetime import date
from statistics import fmean

from ..engine import EventKind, Outcome, SimulationEngine
from ..engine.core import STEP, StepResult
from .day import ratio

_DIRECTIONS = (EventKind.RENTAL, EventKind.RETURN)
_FIELDS = (
    "proposal_slots",
    "known_slots",
    "unknown_slots",
    "overlap_slots",
    "pending_units",
    "missing_visit_id_slots",
    "matched_qr_slots",
    "pending_visits",
    "completed_visits",
    "completed_units",
    "approved_points",
    "unknown_approved_points",
    "overlap_approved_points",
    "matched_qr_approved_points",
    "prior_approved_points",
)


def _completed(events):
    """[마감, 마감+10분) 안에 성공한 정상 자전거 QR만 방향별로 집계한다."""
    done = Counter()
    for event in events:
        if event.outcome != Outcome.APPLIED or event.before == event.after:
            continue
        visit, sep, sequence = event.event_id.rpartition("/qr/")
        if sep and visit and sequence.isdecimal():
            kind = EventKind.RETURN if event.after > event.before else EventKind.RENTAL
            done[event.station_no, kind, visit] += 1
    return done


class OverlapDiagnostic:
    """run_day(on_step=diag.on_step) 뒤 summary()로 조회한다. 정책 입력은 바꾸지 않는다."""

    def __init__(self, engine: SimulationEngine):
        self._engine = engine
        self._first = engine.snapshot.at
        self._trace = engine.track_pending_visits()
        self._counts = {kind: Counter() for kind in _DIRECTIONS}
        self._pending = {}
        self._tail = []
        self._steps = 0
        self._settled = False

    def on_step(self, result: StepResult):
        decision = result.plan.decision
        state = decision.observation
        snapshot = state.snapshot
        cutoff = snapshot.observation_cutoff
        if self._settled or snapshot.at != self._first + self._steps * STEP:
            raise ValueError("겹침 진단 단계를 중복 또는 누락했습니다.")
        self._steps += 1

        # 08:10 적용이면 08:08~08:18을 본다. 다음 2분은 다음 회차의 QR이다.
        trucks = [event for event in result.events if event.kind == EventKind.TRUCK]
        done = _completed(self._tail + [e for e in trucks if e.at < cutoff + STEP])
        self._tail = [e for e in trucks if e.at >= cutoff + STEP]
        visits = defaultdict(list)
        for visit, task in self._trace.pop(cutoff, ()):
            if task.delivery:
                visits[task.station_no, EventKind.RETURN].append((visit, task.delivery))
            if task.pickup:
                visits[task.station_no, EventKind.RENTAL].append((visit, task.pickup))

        slots = {}
        for key, action in decision.actions.items():
            if not action.mileage.points:
                continue
            station = snapshot.by_station[key]
            if action.mileage.return_points:
                kind, quantity = EventKind.RETURN, station.pending_delivery
            else:
                kind, quantity = EventKind.RENTAL, station.pending_pickup
            if quantity is None and state.complete_routes:
                quantity = 0
            row = self._counts[kind]
            row["proposal_slots"] += 1
            row["unknown_slots" if quantity is None else "known_slots"] += 1
            matched = 0
            if quantity:
                row["overlap_slots"] += 1
                row["pending_units"] += quantity
                tasks = visits[key, kind]
                if not tasks:
                    row["missing_visit_id_slots"] += 1
                elif sum(q for _, q in tasks) != quantity:
                    raise ValueError("마감 당시 잔량과 방문별 작업 합계가 다릅니다.")
                for visit, q in tasks:
                    units = min(q, done[key, kind, visit])
                    matched += units
                    row["pending_visits"] += 1
                    row["completed_visits"] += int(units == q)
                row["completed_units"] += matched
                row["matched_qr_slots"] += int(bool(matched))
            slots[key, kind] = (quantity, matched)

        # 대여 건은 나중에 반납할 때 심사하므로 거래 시점의 상태만 잠시 보관한다.
        for event in result.events:
            key = event.station_no, event.kind
            if event.outcome == Outcome.APPLIED and key in slots:
                self._pending[event.event_id, event.kind] = slots[key]
        self._payments(result.payments)

    def _payments(self, payments):
        for payment in payments:
            row = self._counts[payment.kind]
            row["approved_points"] += payment.approved
            if payment.transaction_at < self._first:
                row["prior_approved_points"] += payment.approved
                continue
            slot = self._pending.pop((payment.trip_id, payment.kind), None)
            if slot is None:
                raise ValueError("승인과 대응하는 원거래 제안이 없습니다.")
            quantity, matched = slot
            if quantity is None:
                row["unknown_approved_points"] += payment.approved
            elif quantity:
                row["overlap_approved_points"] += payment.approved
                if matched:
                    row["matched_qr_approved_points"] += payment.approved

    def summary(self):
        """정산한 날은 추가 지급을 한 번만 반영한다. 연속일은 자정 원장을 잠그지 않는다."""
        settlement = self._engine.settlement
        if settlement is not None and not self._settled:
            self._payments(settlement.payments)
            self._settled = True

        def describe(counts):
            return {
                **{key: counts[key] for key in _FIELDS},
                "overlap_rate": ratio(counts["overlap_slots"], counts["known_slots"]),
                "completion_rate": ratio(
                    counts["completed_visits"], counts["pending_visits"]
                ),
            }

        return {
            "steps": self._steps,
            "settled": self._settled,
            "pending_transactions": len(self._pending),
            "settlement_approved_points": sum(p.approved for p in settlement.payments)
            if settlement
            else 0,
            "window": "[cutoff,cutoff+10m)",
            "rental_pickup": describe(self._counts[EventKind.RENTAL]),
            "return_delivery": describe(self._counts[EventKind.RETURN]),
            **describe(sum(self._counts.values(), Counter())),
        }


# 한 번에 한 요인만 바꾼다. 대전 공급 100은 모의 근무표를 그대로 쓴다는 표시다.
_CASES = {
    "seoul": {
        "baseline": (80, 0, None),
        "supply_60": (60, 0, None),
        "supply_100": (100, 0, None),
        "delay_30": (80, 30, None),
    },
    "daejeon": {
        "baseline": (100, 0, 5),
        "stock_3": (100, 0, 3),
        "stock_7": (100, 0, 7),
    },
}
_COUNTS = (
    "rental_attempts",
    "rental_failures",
    "return_attempts",
    "return_failures",
    "requests",
    "abandonments",
    "approved_points",
    "distance_m",
)
_POLICIES = ("B", "C", "E0-A")
SERVICE_RATES = {
    "rental_failure_rate": "최초 대여 실패율",
    "return_failure_rate": "최초 반납 실패율",
    "abandonment_rate": "최종 포기율",
}


def service_reversals(sensitivity):
    """기본 조건에서 C보다 낮았던 실패·포기율이 추가 조건에서 높아진 경우만 보류한다."""
    return [
        (condition, key)
        for condition, row in sensitivity["conditions"].items()
        for key in row.get("reversals", ())
        if key in SERVICE_RATES and row["e_minus_c"][key] > 0
    ]


def _full_counts(row):
    # 최상위 서비스 건수는 비교 정책 수에 따라 달라지는 공통 표본이다.
    # 포기율은 대여 결과가 확정된 요청만 분모로 삼고, 거리·승인액은 하루 합계를 쓴다.
    try:
        full = row["full"]
        successes = full["carried_retry_successes"]
        abandoned = full["carried_retry_abandonments"]
        counts = {
            "rental_attempts": full["rental"]["known"],
            "rental_failures": full["rental"]["failures"],
            "return_attempts": full["return"]["known"],
            "return_failures": full["return"]["failures"],
            "requests": full["resolved_rentals"],
            "abandonments": full["abandoned"],
            "approved_points": row["approved_points"],
            "distance_m": row["distance_m"],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError("민감도 진단에 정책별 전체 표본과 비용이 필요합니다.") from exc
    if any(
        type(v) is not int or v < 0 for v in (*counts.values(), successes, abandoned)
    ) or (
        counts["rental_failures"] > counts["rental_attempts"]
        or counts["return_failures"] > counts["return_attempts"]
        or counts["abandonments"] > counts["requests"]
    ):
        raise ValueError("실패·포기 건수, 분모, 승인 P와 거리 m를 확인하세요.")
    # 전날의 최초 시도는 그대로 두고 결말이 확정된 날에만 포기율에 반영한다.
    counts["requests"] += successes + abandoned
    counts["abandonments"] += abandoned
    return counts


def _metrics(rows):
    # 동일 날짜의 여러 시드를 먼저 평균한다. 날짜별 비율 평균과 중복 일수 합산을 피한다.
    grouped = defaultdict(list)
    for (day, _), row in rows.items():
        grouped[day].append(row)
    sums = {
        key: sum(fmean(row[key] for row in group) for group in grouped.values())
        for key in _COUNTS
    }
    return {
        "rental_failure_rate": ratio(sums["rental_failures"], sums["rental_attempts"]),
        "return_failure_rate": ratio(sums["return_failures"], sums["return_attempts"]),
        "abandonment_rate": ratio(sums["abandonments"], sums["requests"]),
        "approved_points_per_day": sums["approved_points"] / len(grouped),
        "distance_km_per_day": sums["distance_m"] / len(grouped) / 1000,
    }


def _delta(left, right):
    return {
        k: left[k] - right[k] if left[k] is not None and right[k] is not None else None
        for k in left
    }


def compare_sensitivity(region, rows):
    """조건별 전체 표본 진단이다. 공통 요청 교집합에 의한 채택 판정은 별도로 실시한다."""
    cases = _CASES[region]
    grouped = {name: {p: {} for p in _POLICIES} for name in cases}
    for row in rows:
        setting = row["supply_percent"], row["delay_percent"], row["stock"]
        if (
            any(v is not None and type(v) is not int for v in setting)
            or setting not in cases.values()
        ):
            raise ValueError("지역별 공급·지연·초기 재고 조건을 확인하세요.")
        name = next(k for k, v in cases.items() if v == setting)
        if row.get("condition", name) != name:
            raise ValueError("민감도 조건 이름과 실제 설정이 다릅니다.")
        if row["policy"] not in _POLICIES or type(row["seed"]) is not int:
            raise ValueError("시드 또는 기준 정책이 올바르지 않습니다.")
        day = date.fromisoformat(row["day"])
        if day.isoformat() != row["day"]:
            raise ValueError("진단일은 YYYY-MM-DD로 지정하세요.")
        samples = grouped[name][row["policy"]]
        key = day, row["seed"]
        if key in samples:
            raise ValueError("같은 조건·정책·날짜·시드가 중복되었습니다.")
        samples[key] = _full_counts(row)

    common = None
    conditions, missing = {}, []
    for name, policies in grouped.items():
        for sample in policies.values():
            if not sample:
                continue
            common = common or sample.keys()
            if common != sample.keys():
                raise ValueError("민감도 실험의 날짜·시드가 다릅니다.")
        required = _POLICIES if name == "baseline" else ("C", "E0-A")
        if not all(policies[p] for p in required):
            missing.append(name)
            continue
        metrics = {key: _metrics(sample) for key, sample in policies.items() if sample}
        effect = _delta(metrics["E0-A"], metrics["C"])
        row = {"metrics": metrics, "e_minus_c": effect}
        if "baseline" in conditions:
            base = conditions["baseline"]["e_minus_c"]
            row["change_vs_baseline"] = _delta(effect, base)
            row["reversals"] = [
                key
                for key, value in effect.items()
                if value is not None and base[key] is not None and value * base[key] < 0
            ]
        conditions[name] = row
    return {
        "region": region,
        "complete": not missing,
        "missing": missing,
        "conditions": conditions,
    }
