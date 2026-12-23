"""대여·반납은 시도 수로 가중한다. 재탐색 성공은 첫 시도 실패를 상쇄하지 않는다."""

from collections import Counter, defaultdict
from itertools import product

from .day import ratio

PAIRS = ("BA", "CB", "DC", "ED", "FE", "GE")
DIRECTIONS = ("rental", "return")
SCENARIOS = "ABCDEFG"


def _rates(counts):
    rates = {}
    for kind in DIRECTIONS:
        rates[kind + "_failure_rate"] = ratio(counts[kind + "_failed"], counts[kind])
        attempts = counts[kind + "_retry"]
        successes = attempts - counts[kind + "_retry_failed"]
        rates[kind + "_retry_successes"] = successes
        rates[kind + "_retry_success_rate"] = ratio(successes, attempts)
    rates["failure_rate"] = ratio(
        sum(counts[k + "_failed"] for k in DIRECTIONS),
        sum(counts[k] for k in DIRECTIONS),
    )
    return rates


def _locations(rows, mapping):
    groups = defaultdict(Counter)
    for key, row in rows.items():
        groups[mapping.get(key) or "unknown"].update(row)
    return {key: {**counts, **_rates(counts)} for key, counts in groups.items()}


def _totals(result):
    counts = Counter()
    for kind in DIRECTIONS:
        for suffix, field in (
            ("", "first_" + kind),
            ("_retry", "rental_retry" if kind == "rental" else "retry"),
        ):
            counts[kind + suffix] = result[field]["attempts"]
            counts[kind + suffix + "_failed"] = result[field]["failures"]
    counts.update(result["reward"]["seoul"])
    for key in ("accepted_above_racks", "over_rack_station_slots", "excess_bike_slots"):
        counts[key] = result["return_capacity"][key]
    for key in ("unassigned_units", "cancellations", "cancelled_m", "distance_m"):
        counts[key] = result["operations"][key]
    # 정산 중 반납은 실패율 분모에 넣지 않는다. 보상에는 실제 실패와 승인 비용이 남는다.
    extra = (result.get("settlement") or {}).get("reward", {})
    if (
        counts["failures"] - extra.get("failures", 0)
        != sum(counts[k + "_failed"] for k in DIRECTIONS)
        or counts["approved_points"] - extra.get("approved_points", 0)
        != result["mileage"]["approved_points"]
    ):
        raise ValueError("서울 보상과 첫 실패 또는 승인액 집계가 다릅니다.")
    # 성공 판정의 실패 건수는 당일 서비스 분모와 맞춘다.
    counts["settlement_failures"] = extra.get("failures", 0)
    counts["failures"] -= counts["settlement_failures"]
    return counts


def _deltas(metrics):
    return {
        f"{left}-{right}": {
            k: v - metrics[right][k]
            if v is not None and metrics[right][k] is not None
            else None
            for k, v in metrics[left].items()
        }
        for left, right in PAIRS
    }


def _harm(before, after):
    # 분모가 사라진 곳은 개선으로 세지 않는다. 전체 합산으로 가려지는 지점을 남긴다.
    changes = {}
    for key, old in before.items():
        new = after[key]
        worse = {}
        for kind in DIRECTIONS:
            field = kind + "_failure_rate"
            a, b = old[field], new[field]
            if (a is not None and b is not None and b > a) or new.get(
                kind + "_failed", 0
            ) > old.get(kind + "_failed", 0):
                worse[kind] = {
                    "E": a,
                    "F": b,
                    "extra_failures": new.get(kind + "_failed", 0)
                    - old.get(kind + "_failed", 0),
                }
        if worse:
            changes[key] = worse
    return changes


def summarize_case(case, training_seed):
    """보존용 일별 상세에 지역별 수치를 더하고, 반복 집계에는 작은 합계만 넘긴다."""
    totals = {}
    limits = {case["scenarios"][name]["return_capacity"]["limit"] for name in SCENARIOS}
    if len(limits) != 1:
        raise ValueError("A~G 시나리오의 시민 반납 상한이 다릅니다.")
    for name in SCENARIOS:
        result = case["scenarios"][name]
        totals[name] = _totals(result)
        stations = result["station_attempts"]
        result["by_center"] = _locations(stations, case["centers"])
        result["by_district"] = _locations(stations, case["districts"])
        for key, row in stations.items():
            stations[key] = {**row, **_rates(Counter(row))}
    e, f = (case["scenarios"][name] for name in "EF")
    case["worsened"] = {
        key: _harm(e[key], f[key])
        for key in ("station_attempts", "by_center", "by_district")
    }
    case["training_seed"] = training_seed
    metrics = {name: {**counts, **_rates(counts)} for name, counts in totals.items()}
    case["differences"] = _deltas(metrics)
    return {
        "date": case["date"],
        "return_limit": limits.pop(),
        "training_seed": training_seed,
        "citizen_seed": case["citizen_seed"],
        "opening_remaining": (f["mileage"].get("budget") or {}).get(
            "opening_remaining"
        ),
        "totals": totals,
        "affected": len(case["worsened"]["station_attempts"]),
        "forecast_ready": all(
            r["coverage"]["forecast_and_range"] > 0
            and r["coverage"]["forecast_120m"] > 0
            for r in case["scenarios"].values()
        ),
    }


def _aggregate(rows):
    metrics = {}
    for name in SCENARIOS:
        total = Counter()
        for row in rows:
            # Counter + 는 음수인 보상 점수를 버린다.
            total.update(row["totals"][name])
        metrics[name] = {**total, **_rates(total)}
    return {"metrics": metrics, "differences": _deltas(metrics)}


def _ranges(groups):
    def bounds(values):
        if None in values:
            return None
        return [min(values), max(values)]

    return {
        pair: {
            key: bounds([group["differences"][pair][key] for group in groups])
            for key in groups[0]["differences"][pair]
        }
        for pair in groups[0]["differences"]
    }


def compare(rows, *, budget):
    """같은 날짜 × 학습 시드 × 시민 시드의 완전한 조합만 비교한다."""
    axes = ("date", "training_seed", "citizen_seed")
    keys = [tuple(r[k] for k in axes) for r in rows]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or set(keys) != set(product(*(set(col) for col in zip(*keys, strict=True))))
    ):
        raise ValueError("비어 있거나 중복 또는 누락된 날짜·시드 조합입니다.")
    if type(budget) is not int or budget < 0:
        raise ValueError("검증용 월 예산을 지정하세요.")
    limits = {row.get("return_limit", "100%") for row in rows}
    if len(limits) != 1:
        raise ValueError("시민 반납 상한이 다른 실험은 합산할 수 없습니다.")
    report = _aggregate(rows)
    report["return_limit"] = limits.pop()
    for axis in axes:
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row[axis])].append(row)
        summaries = {key: _aggregate(group) for key, group in grouped.items()}
        report["by_" + axis] = summaries
        if axis != "date":
            report[axis + "_ranges"] = _ranges(list(summaries.values()))
    delta = report["differences"]["F-E"]
    checks = {
        "fewer_failures": delta["failures"] < 0,
        **{
            k: None if delta[k] is None else delta[k] <= 0
            for k in ("rental_failure_rate", "return_failure_rate")
        },
        "distance_m": delta["distance_m"] <= 0,
        "monthly_budget": all(
            r["totals"]["F"]["approved_points"]
            <= min(
                budget,
                r["opening_remaining"]
                if r.get("opening_remaining") is not None
                else budget,
            )
            for r in rows
        ),
        "forecast_ready": all(r["forecast_ready"] for r in rows),
    }
    affected = sum(row["affected"] for row in rows)
    if None in checks.values() or not checks["forecast_ready"]:
        verdict = "산출 불가"
    elif not all(checks.values()):
        verdict = "미통과"
    elif affected:
        verdict = "지점별 검토 필요"
    else:
        verdict = "통과"
    report["decision"] = {
        "F_vs_E": checks,
        "worsened_station_cases": affected,
        "verdict": verdict,
        "recommendation": "F 검증 후보" if verdict == "통과" else "E 또는 D 유지",
    }
    return report
