"""같은 원 요청으로 계산한 정책 효과와 편성 유지 가능성을 진단한다."""

import csv
from io import StringIO

from ..resource_scenario import ResourceScenario
from .independent_metrics import (
    MATRIX_POLICIES,
    _delta,
    settlement_status,
    weekly_boundaries_match,
)

PAIRS = (
    ("B", "C"),
    ("B", "E0-A"),
    ("B", "T+E0-A"),
    ("C", "E0-A"),
    ("B", "T0"),
    ("C", "T0"),
    ("C", "T"),
    ("T0", "T"),
    ("T0", "T+E0-A"),
    ("T", "T+E0-A"),
    ("E0-A", "T+E0-A"),
    ("C", "T+E0-A"),
)
DIRECTIONS = ("rental", "return")


def _evidence(metrics, rows, criteria, expected, *, full_movement=False):
    if len(expected) != 14 or not weekly_boundaries_match(rows, expected):
        return "검증 14일·마감 경계 확인 필요"
    if any(settlement_status(r) not in ("정산 완료", "이월") for r in rows):
        return "미결 운행·정산 확인 필요"
    if any(
        not r["operations_measured"]
        or (r["data_coverage"] or 0) < criteria.min_data_coverage
        or (
            r["policy"] not in ("B", "T0")
            and (r["full"]["application_rate"] or 0) < criteria.min_application_rate
        )
        for r in rows
    ):
        return "운영량·자료 확보율·정책 적용률 부족"
    if any(
        metrics[d + "_attempts"]
        < max(
            criteria.min_count, criteria.min_coverage * metrics["full"][d]["original"]
        )
        for d in DIRECTIONS
    ) or metrics["requests"] < max(
        criteria.min_count,
        criteria.min_coverage * metrics["full"]["rental"]["original"],
    ):
        return "공통 표본 부족"
    if (
        metrics[
            "seconds_per_request" if full_movement else "common_seconds_per_request"
        ]
        is None
    ):
        return "공통 요청 이동 시간 확인 필요"
    for name, group in metrics["by_center"].items():
        if full_movement:
            # 서울 3정책 기록은 공통 시도만 권역별로 저장한다. 표본 없는 방향은 보류한다.
            if name == "unknown":
                if group["rental_attempts"] or group["return_attempts"]:
                    return "원 요청 권역 확인 필요"
            elif not (
                group["rental_attempts"]
                and group["return_attempts"]
                and group["requests"]
            ):
                return f"권역 {name} 공통 표본 없음"
            continue
        if name == "unknown" and (group["rental_original"] or group["return_original"]):
            return "원 요청 권역 확인 필요"
        for direction, label in (("rental", "대여"), ("return", "반납")):
            if group[direction + "_original"] and not group[direction + "_attempts"]:
                return f"권역 {name} · {label} 공통 표본 없음"
        if group["rental_original"] and not group["requests"]:
            return f"권역 {name} · 대여 결말 공통 표본 없음"
    return None


def _compare(base, other, left, right, criteria, expected, *, full_movement=False):
    for a, b in zip(left, right, strict=True):

        def denominators(row):
            return (
                row["day"],
                row["seed"],
                *(
                    (
                        group["rental_attempts"],
                        group["return_attempts"],
                        group["requests"],
                    )
                    for group in (
                        row,
                        row["peak"],
                        *(row["by_center"][k] for k in sorted(row["by_center"])),
                    )
                ),
            )

        if (
            denominators(a) != denominators(b)
            or a["by_center"].keys() != b["by_center"].keys()
        ):
            raise ValueError("편성 간 검증일·시드·권역·공통 분모가 다릅니다.")
    delta = _delta(base, other)
    peak = _delta(base["peak"], other["peak"])
    centers = {
        name: _delta(m, other["by_center"][name])
        for name, m in base["by_center"].items()
    }
    worst = max(
        (
            (value, name, d)
            for name, change in centers.items()
            for d in DIRECTIONS
            if (value := change[d + "_rate_pp"]) is not None
        ),
        default=(None, None, None),
    )
    daily = [
        b["rental_failures"] - a["rental_failures"]
        for a, b in zip(left, right, strict=True)
        if a["rental_attempts"]
    ]
    key = "seconds_per_request" if full_movement else "common_seconds_per_request"
    movement = None
    if base[key] is not None and other[key] is not None:
        movement = other[key] - base[key]
    missing = _evidence(
        base, left, criteria, expected, full_movement=full_movement
    ) or _evidence(other, right, criteria, expected, full_movement=full_movement)
    if worst[0] is None or any(peak[d + "_rate_pp"] is None for d in DIRECTIONS):
        missing = missing or "피크·권역 표본 부족"
    issues = []
    if not missing:
        for d, label in zip(DIRECTIONS, ("대여", "반납"), strict=True):
            if delta[d + "_rate_pp"] > criteria.tolerance_pp + 1e-10:
                issues.append(label + " 실패율")
            if peak[d + "_rate_pp"] > criteria.tolerance_pp + 1e-10:
                issues.append("피크 " + label + " 실패율")
        if delta["abandonment_rate_pp"] > 0:
            issues.append("포기율")
        if worst[0] > criteria.max_center_pp + 1e-10:
            issues.append("권역 실패율")
        if movement > criteria.max_extra_seconds + 1e-10:
            issues.append("추가 이동 시간")
        if any(
            r["approved_points"] > criteria.max_points_per_day
            or not criteria.allows_distance(r["distance_m"])
            for r in right
        ):
            issues.append("일 운영량 상한")
    return {
        "base_condition": left[0]["condition"],
        "condition": right[0]["condition"],
        "base": left[0]["policy"],
        "policy": right[0]["policy"],
        **delta,
        "peak_rental_pp": peak["rental_rate_pp"],
        "peak_return_pp": peak["return_rate_pp"],
        "worst_center": worst[1],
        "worst_direction": worst[2],
        "worst_pp": worst[0],
        "extra_seconds": movement,
        "approved_delta": other["approved_points"] - base["approved_points"],
        "km_saved": (base["distance_m"] - other["distance_m"]) / 1000,
        "work_seconds_saved": base["work_seconds"] - other["work_seconds"],
        "better_days": sum(n < 0 for n in daily),
        "worse_days": sum(n > 0 for n in daily),
        "valid_days": len(daily),
        "screen": "보류" if missing else "기준 초과" if issues else "허용 범위",
        "reason": missing or ", ".join(issues),
        "centers": centers,
    }


def analyze(batch, reports, criteria, expected):
    """합산 분모로 비교한다. 일별 승패는 방향의 일관성을 보는 보조 지표다."""
    lookup = {}
    totals = {}
    summary = []
    reference = ResourceScenario(batch["region"]).label
    for condition, report in reports.items():
        for name, metrics in report["metrics"].items():
            key = (condition, name)
            rows = sorted(
                (r for r in batch["rows"] if (r["condition"], r["policy"]) == key),
                key=lambda r: r["day"],
            )
            lookup[key] = rows
            totals[key] = metrics
            summary.append(
                {
                    "condition": condition,
                    "policy": name,
                    "available_peak": max(r["available_peak"] for r in rows),
                    "active_peak": max(r["active_peak"] for r in rows),
                    "km": metrics["distance_m"] / 1000,
                    **{
                        k: metrics[k]
                        for k in (
                            "requests",
                            "excluded_requests",
                            "rental_rate",
                            "return_rate",
                            "abandonment_rate",
                            "approved_points",
                            "potential_points",
                            "first_exhausted_at",
                            "seconds_per_request",
                            "common_seconds_per_request",
                            "work_seconds",
                        )
                    },
                    **{
                        k: sum(r[k] for r in rows)
                        for k in ("empty_minutes", "excess_minutes")
                    },
                }
            )

    def compare(a, b):
        return _compare(totals[a], totals[b], lookup[a], lookup[b], criteria, expected)

    pairs = []
    for label, settings in batch["matrix"].items():
        pairs.extend(compare((label, a), (label, b)) for a, b in PAIRS)
        if label != reference:
            pairs.extend(
                compare((reference, a), (label, b))
                for a in ("B", "C")
                for b in MATRIX_POLICIES
            )
            normal = ResourceScenario(
                batch["region"], settings["staffing_percent"]
            ).label
            for name in MATRIX_POLICIES:
                if normal == label and name not in ("B", "C"):
                    pairs.append(compare((reference, name), (normal, name)))
                if label != normal and (normal != reference or name not in ("B", "C")):
                    pairs.append(compare((normal, name), (label, name)))
    # 후보별로 실제로 검사한 조건만 요약한다. 미실행 편성으로 보간하지 않는다.
    staffing = {}
    if batch["region"] == "seoul":
        for name in ("E0-A", "T0", "T", "T+E0-A"):
            passed = [
                batch["matrix"][p["condition"]]["staffing_percent"]
                for p in pairs
                if p["base_condition"] == reference
                and p["base"] == "C"
                and p["policy"] == name
                and p["screen"] == "허용 범위"
                and batch["matrix"][p["condition"]]["response_multiplier"] == 1
                and batch["matrix"][p["condition"]].get("behavior", "regional")
                == "regional"
            ]
            staffing[name] = min(passed, default=None)
    return {"summary": summary, "pairs": pairs, "min_tested_staffing": staffing}


def pairs_csv(analysis):
    stream = StringIO(newline="")
    columns = [k for k in analysis["pairs"][0] if k != "centers"]
    writer = csv.DictWriter(stream, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(analysis["pairs"])
    return stream.getvalue()
