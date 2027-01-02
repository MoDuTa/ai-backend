"""독립형 검증의 전체 시민 반응과 공통 첫 시도 실패를 구분해 집계한다."""

import csv
from collections import Counter, defaultdict
from io import StringIO

from ..engine import Outcome
from ..resource_scenario import ResourceScenario, response_label
from .day import ratio

DIRECTIONS = ("rental", "return")
PAID = ("original_paid", "diverted_paid", "retry_paid")
COUNTS = (
    "opportunities",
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
    *PAID,
)


def citizen_evidence(report, settlement, *, retry_profile=None):
    """주간 마감 구간은 새 제안 없이 실제 도착과 승인만 추가한다."""
    daily = {
        kind: {key: report["citizens"][kind][key] for key in COUNTS}
        for kind in DIRECTIONS
    }
    if report.get("operating_day"):
        for kind in DIRECTIONS:
            daily[kind]["audit"] = report["citizens"][kind]["audit"]
    if retry_profile is not None:
        retries = report["rental_retry"]
        daily["rental"].update(
            retry_profile=retry_profile,
            empty=report["first_rental"]["outcomes"].get(Outcome.EMPTY, 0),
            retry_success=retries["attempts"] - retries["failures"],
            retry_failure=retries["failures"],
            retry_unknown=retries["unknown_attempts"],
            retry_walk_seconds=report["citizens"]["rental"].get(
                "retry_walk_seconds", 0
            ),
        )
    if settlement is not None:
        for payment in settlement.payments:
            daily[payment.kind.name.lower()][payment.route + "_paid"] += (
                payment.approved
            )
        for event in settlement.events:
            if event.diverted:
                key = (
                    "completed"
                    if event.outcome is Outcome.APPLIED
                    else (
                        "unknown"
                        if event.outcome is Outcome.UNKNOWN_INVENTORY
                        else "failed"
                    )
                )
                daily[event.kind.name.lower()][key] += 1
    paid = sum(row[key] for row in daily.values() for key in PAID)
    if paid != report["mileage"]["episode_approved_points"]:
        raise ValueError("시민 경로별 승인 합계가 마감 포함 원장과 다릅니다.")
    return daily


def _totals(group, direction):
    data = [
        r["citizen_activity"][d]
        for r in group
        for d in DIRECTIONS
        if direction in ("all", d)
    ]
    counts = {key: sum(row[key] for row in data) for key in COUNTS}
    paid = sum(counts[k] for k in PAID)
    if not (
        0
        <= counts["accepted"]
        <= counts["offers"]
        <= min(counts["aware"], counts["candidates"])
        and max(counts["aware"], counts["candidates"]) <= counts["opportunities"]
    ):
        raise ValueError("시민 제안·인지·수락의 분모를 확인하세요.")
    return {
        **counts,
        "approved_points": paid,
        "acceptance_rate": ratio(counts["accepted"], counts["offers"]),
        "original_share": ratio(counts["original_paid"], paid),
        "extra_m": round(counts["walk_m"] + counts["ride_m"], 3),
        "extra_seconds": round(counts["walk_seconds"] + counts["ride_seconds"], 3),
    }


def _retry_summary(group, direction):
    """이동은 출발일, 거래는 도착일로 합산한다. 자정 미도착을 포기로 세지 않는다."""
    rows = [r["citizen_activity"]["rental"] for r in group]
    profiles = {r.get("retry_profile") for r in rows}
    if profiles == {None}:
        return {}
    if len(profiles) != 1 or None in profiles:
        raise ValueError("대여 재탐색 조건이 섞였습니다.")
    keys = (
        "empty",
        "retry_success",
        "retry_failure",
        "retry_unknown",
        "retry_walk_seconds",
    )
    counts = {key: sum(r[key] for r in rows) for key in keys}
    started = sum(r["free_moves"] for r in rows)
    if started > counts["empty"]:
        raise ValueError("고갈 건수보다 재탐색 출발이 많습니다.")
    common = sum(r["requests"] for r in group)
    abandoned = sum(r["abandonments"] for r in group)
    values = {
        **counts,
        "retry_started": started,
        "retry_start_rate": ratio(started, counts["empty"]),
        "retry_success_rate": ratio(
            counts["retry_success"], counts["retry_success"] + counts["retry_failure"]
        ),
        "common_requests": common,
        "common_abandoned": abandoned,
        "common_abandonment_rate": ratio(abandoned, common),
    }
    return {
        "retry_profile": rows[0]["retry_profile"],
        **(values if direction != "return" else dict.fromkeys(values)),
    }


def _closed(group):
    return max(group, key=lambda row: row["day"])["terminal"] and not any(
        row["terminal"] and (row["unsettled_points"] or row["unsettled_trips"])
        for row in group
    )


def _sample_keys(rows):
    return Counter(
        (r["day"], r["seed"], r["rental_attempts"], r["return_attempts"]) for r in rows
    )


def _failures(rows):
    return sum(r["rental_failures"] + r["return_failures"] for r in rows)


def summarize(batch):
    """방향별 승인과 이동은 전체 실적, 실패 감소는 같은 조건 내 공통 표본이다."""
    groups = defaultdict(list)
    for row in batch["rows"]:
        groups[row["condition"], row["policy"]].append(row)
    result = []
    for (condition, policy), group in groups.items():
        settings = batch.get("cases", {}).get(condition, {}).get(
            "resources"
        ) or batch.get("matrix", {}).get(condition, batch.get("resources", {}))
        model = response_label(
            batch["region"],
            settings.get("behavior", "regional"),
            operating=bool(batch.get("calendar")),
        )
        label = (
            model
            if batch.get("calendar") and "resources" in batch
            else ResourceScenario.restore(batch["region"], settings).label
            if "resources" in batch
            else condition
        )
        base = "T" if policy == "T+E0-A" else "C"
        reference = groups.get((condition, base))
        complete = _closed(group)
        matched = reference and policy != base and complete and _closed(reference)
        if matched and _sample_keys(group) != _sample_keys(reference):
            raise ValueError("시민 효율 비교의 날짜·시드·공통 표본이 다릅니다.")
        for direction in ("all", *DIRECTIONS):
            totals = _totals(group, direction)
            paid = totals["approved_points"]
            if direction == "all" and paid != sum(r["approved_points"] for r in group):
                raise ValueError("시민 경로별 승인 합계가 정책 승인액과 다릅니다.")
            avoided = delta = None
            if matched and direction == "all":
                avoided = _failures(reference) - _failures(group)
                delta = paid - sum(r["approved_points"] for r in reference)
            result.append(
                {
                    "condition": label,
                    "response": model,
                    "policy": policy,
                    "direction": direction,
                    **totals,
                    **_retry_summary(group, direction),
                    "points_per_change": ratio(paid, totals["completed"])
                    if complete
                    else None,
                    "base": base if avoided is not None else None,
                    "avoided": avoided,
                    "additional_points": delta,
                    "points_per_avoided": delta / avoided
                    if avoided is not None and avoided > 0
                    else None,
                    "closed": complete,
                }
            )
    return result


def citizen_csv(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()
