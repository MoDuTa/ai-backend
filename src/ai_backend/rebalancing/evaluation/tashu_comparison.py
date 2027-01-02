"""등록된 대전 두 주의 조건표와 동결 정책 쌍의 공통 요청 검증."""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, timedelta
from math import isfinite

from ..engine.events import Outcome
from ..resource_scenario import TashuResources, comparison_scenarios
from .independent_decisions import DecisionAudit, application
from .independent_metrics import (
    MATRIX_POLICIES,
    POLICIES,
    SERVICE,
    _metrics,
    _validate,
    check_service_counts,
    common_matrix,
    weekly_boundaries_match,
)
from .p68 import Criteria
from .policy_analysis import PAIRS as ALL_PAIRS
from .policy_analysis import (
    _compare,
    enough_tashu_samples,
    tashu_evidence,
    tashu_screen,
)

PROTOCOL = "tashu-comparison-v1"
JOINT = "T+E0-A"
PAIRS = (("C", "E0-A"), ("C", "T"), ("C", JOINT), ("E0-A", JOINT), ("T", JOINT))


def schedule(
    *, truck, roster, candidate, stress, sweep, carry_mode, daily_budget, budget_pair
):
    if (
        candidate not in (("E0-A", "T", JOINT) if truck else ("E0-A",))
        or roster not in ("TRK-01", "TRK-02")
        or sweep not in ("selected", "sensitivity", "tashu_factors")
        or carry_mode not in ("basic", "full")
        or any(type(v) is not bool for v in (stress, truck, daily_budget, budget_pair))
    ):
        raise ValueError("대전 후보·편성·이월·민감도·일 한도 조건을 확인하세요.")
    target = TashuResources("daejeon", tashu_roster=roster)
    required = ("C", "E0-A", "T", JOINT) if candidate == JOINT else ("C", candidate)
    stock = tuple(dict.fromkeys(("C", "E0-A", *required)))
    cases = {}

    def add(label, names, *, dj=5, mode="basic", resources=target, on=daily_budget):
        cases[label] = {
            "policies": list(names),
            "dj": dj,
            "carry_mode": mode,
            "daily_budget": on,
            "resources": asdict(resources),
        }

    add("baseline", MATRIX_POLICIES if truck else POLICIES)
    if stress:
        add("DJ-A", stock, dj=3)
        add("DJ-C", stock, dj=7)
    if stress or carry_mode == "full":
        add("full", required, mode="full")
    if stress or sweep != "selected":
        for item in comparison_scenarios(
            target,
            "tashu_factors" if sweep == "tashu_factors" else "sensitivity",
            operating=True,
        )[1:]:
            add(item.behavior, required, resources=item)
    if budget_pair:
        add(
            "limit_off" if daily_budget else "limit_on",
            MATRIX_POLICIES if truck else POLICIES,
            on=not daily_budget,
        )
    return cases


class Exposure:
    def __init__(self, snapshot):
        self.initial = snapshot
        self.totals = Counter(above_upper_minutes=0.0, at_least_400_minutes=0.0)

    def step(self, result):
        changes = defaultdict(list)
        for e in result.events:
            if e.outcome is Outcome.APPLIED and e.before != e.after:
                changes[e.station_no].append(e)
        ranges = result.plan.decision.observation.ranges
        for s in self.initial.stations:
            if not s.operating or s.inventory is None or not s.capacity:
                continue
            start, stock = self.initial.at, s.inventory
            bounds = ranges.get(s.station_no)
            for e in (*changes[s.station_no], None):
                stop = e.at if e else result.snapshot.at
                minutes = (stop - start).total_seconds() / 60
                if bounds and stock > bounds.maximum:
                    self.totals["above_upper_minutes"] += minutes
                if stock >= 4 * s.capacity:
                    self.totals["at_least_400_minutes"] += minutes
                if e:
                    start, stock = stop, e.after
        self.initial = result.snapshot


def matched_rows(groups, cases, carry):
    """각 조건의 전체 교집합과 조건 사이 동일 쌍의 교집합을 섞지 않는다."""
    rows = {}
    for label, samples in groups.items():
        names = tuple(cases[label]["policies"])
        for r in common_matrix(
            {label: samples}, carry.setdefault(label, {}), policies=names
        ):
            rows[label, r["policy"]] = {**r, "matched": {}}
    for label in sorted(groups.keys() - {"baseline"}):
        if label.startswith("limit_"):
            # 일 한도 대조는 같은 정책들에 공통인 요청으로만 비교한다.
            names = tuple(cases[label]["policies"])
            selected = {k: groups[k] for k in ("baseline", label)}
            for r in common_matrix(
                selected, carry.setdefault("limits", {}), policies=names
            ):
                rows[r["condition"], r["policy"]]["matched"]["limits"] = {
                    k: r[k] for k in SERVICE
                }
            continue
        for pair in PAIRS:
            if not set(pair) <= set(cases[label]["policies"]):
                continue
            selected = {
                k: [s for s in groups[k] if s.meta["policy"] in pair]
                for k in ("baseline", label)
            }
            key = "/".join((label, *pair))
            for r in common_matrix(selected, carry.setdefault(key, {}), policies=pair):
                rows[r["condition"], r["policy"]]["matched"][key] = {
                    k: r[k] for k in SERVICE
                }
    return rows.values()


def _check_matched(rows, conditions, policies, key):
    """같은 운영일의 정책·조건 전체가 동일한 교집합을 사용해야 한다."""
    series = [rows[c, p] for c in conditions for p in policies]
    for daily in zip(*series, strict=True):
        sizes = set()
        for row in daily:
            matched = row.get("matched")
            bucket = matched.get(key) if isinstance(matched, dict) else None
            check_service_counts(bucket)
            if set(bucket) != set(SERVICE) or any(
                bucket[field] > row["full"][direction]["original"]
                for field, direction in (
                    ("rental_attempts", "rental"),
                    ("return_attempts", "return"),
                    ("requests", "rental"),
                )
            ):
                raise ValueError("공통 표본의 항목 또는 원 요청 수가 잘못되었습니다.")
            sizes.add(tuple(bucket[k] for k in SERVICE[::2]))
        if len(sizes) != 1:
            raise ValueError("조건·정책 간 운영일별 공통 분모가 다릅니다.")


def _direction(rows, label, pair):
    key = "/".join((label, *pair))
    _check_matched(rows, ("baseline", label), pair, key)
    changes = []
    enough = True
    for condition in ("baseline", label):
        a, b = ([r["matched"][key] for r in rows[condition, p]] for p in pair)
        denominators = {k: sum(r[k] for r in a) for k in SERVICE[::2]}
        differences = {}
        for n, f in zip(SERVICE[::2], SERVICE[1::2], strict=True):
            original = "return" if n == "return_attempts" else "rental"
            size = sum(r[n] for r in a)
            enough &= size >= 1000 and all(
                5 * size
                >= 4 * sum(r["full"][original]["original"] for r in rows[condition, p])
                for p in pair
            )
            differences[f] = sum(r[f] for r in b) - sum(r[f] for r in a)
        for k in ("approved_points", "distance_m"):
            differences[k] = sum(r[k] for r in rows[condition, pair[1]]) - sum(
                r[k] for r in rows[condition, pair[0]]
            )
        changes.append(differences)
    return {
        "enough": enough,
        "common": denominators,
        "reversed": [k for k, v in changes[0].items() if v * changes[1][k] < 0],
        "changes": changes,
    }


def _check_day(row, previous):
    policy = row["policy"]
    first, second = row["calendar_days"]
    tomorrow = (date.fromisoformat(row["day"]) + timedelta(days=1)).isoformat()
    if (
        first["date"] != row["day"]
        or second["date"] != tomorrow
        or row["operating_day"]["start"] != row["day"] + "T01:00:00+09:00"
        or row["operating_day"]["end"] != tomorrow + "T01:00:00+09:00"
        or row["opening_remaining"] != first["opening_remaining"]
        or row["remaining_after_settlement"] != second["closing_remaining"]
    ):
        raise ValueError("대전 운영일과 달력일 원장 경계가 다릅니다.")
    if previous:
        closing = previous["calendar_days"][-1]
        if (
            closing["date"] != first["date"]
            or closing["limit"] != first["limit"]
            or closing["closing_remaining"] != first["opening_remaining"]
            or (closing["daily"] is None) != (first["daily"] is None)
            or (
                closing["daily"] is not None
                and (
                    closing["daily"]["limit"] != first["daily"]["limit"]
                    or closing["daily"]["closing_remaining"]
                    != first["daily"]["opening_remaining"]
                )
            )
        ):
            raise ValueError("대전 01시 월·일 잔액 인계가 다릅니다.")
    if (
        row["previous_replay"] != (previous["replay_id"] if previous else None)
        or row["operating_day"]["history"] != ("U4" if previous else "U2")
        or (previous and row["operating_day"]["handover"]["source"] != "U4")
    ):
        raise ValueError("정책별 주간 이월 연결이 다릅니다.")
    audit = DecisionAudit(policy)
    components = row.get("policy_decisions", {}).get("components", {})
    if set(components) != {
        k for k in (audit.mileage, "T" if audit.truck else None) if k
    }:
        raise ValueError("정책별 판단 구성 누락")
    for component in components.values():
        rates = component["application"]
        if rates["day"] != application(component["counts"]) or any(
            rates[b]
            != {
                **application(rates[b]["counts"], peak=True),
                "counts": rates[b]["counts"],
                "reasons": rates[b]["reasons"],
            }
            for b in ("am", "pm")
        ):
            raise ValueError("정책 적용률 근거가 다릅니다.")


def _distribution(group):
    hist = Counter()
    for r in group:
        for seconds, n in r["movement_histogram"].items():
            value = float(seconds)
            if not isfinite(value) or value < 0 or type(n) is not int or n <= 0:
                raise ValueError("대전 공통 요청의 이동 시간 분포가 잘못되었습니다.")
            hist[value] += n
    total = sum(hist.values())
    cumulative = 0
    for seconds in sorted(hist):
        cumulative += hist[seconds]
        if cumulative * 100 >= total * 95:
            return {"p95_seconds": seconds, "max_seconds": max(hist)}
    return {"p95_seconds": None, "max_seconds": None}


def _budget_comparison(rows, cases):
    comparisons = []
    for label in cases:
        if not label.startswith("limit_"):
            continue
        off, on = (
            ("baseline", label) if cases[label]["daily_budget"] else (label, "baseline")
        )
        _check_matched(rows, (off, on), cases[label]["policies"], "limits")
        for name in cases[label]["policies"]:
            for a, b in zip(rows[off, name], rows[on, name], strict=True):
                comparisons.append(
                    {
                        "day": a["day"],
                        "policy": name,
                        **{
                            mode: {
                                **r["matched"]["limits"],
                                **{
                                    k: r[k]
                                    for k in (
                                        "potential_points",
                                        "approved_points",
                                        "remaining_after_settlement",
                                        "exhausted_at",
                                    )
                                },
                                "daily": r.get("daily"),
                            }
                            for mode, r in (("off", a), ("on", b))
                        },
                    }
                )
    return comparisons


def results(batch, days):
    cases = schedule(**batch["options"])
    truck = "truck_model" in batch
    if (
        batch["protocol"] != PROTOCOL
        or batch["options"]["truck"] != truck
        or cases != batch["cases"]
        or any(
            batch[k] != batch["options"][k]
            for k in ("sweep", "daily_budget", "carry_mode")
        )
        or truck
        and batch["matrix"] != {k: v["resources"] for k, v in cases.items()}
        or set(cases) != {r["condition"] for r in batch["rows"]}
        or len({r["replay_id"] for r in batch["rows"]}) != len(batch["rows"])
        or len(days) != 14
    ):
        raise ValueError("대전 비교 조건·필수 정책이 다릅니다.")
    expected = [(str(day), batch["seed"]) for day in days]
    criteria = Criteria(**batch["criteria"])
    rows = {}
    reports = {}
    insufficient = set()
    pairs = []
    for label, case in cases.items():
        group = [r for r in batch["rows"] if r["condition"] == label]
        names = tuple(case["policies"])
        by_key = _validate(group, expected, names, operating=True)
        if not weekly_boundaries_match(group, expected):
            raise ValueError("주간 정산 경계가 다릅니다.")
        metrics = {}
        for name in names:
            series = rows[label, name] = [by_key[d, s, name] for d, s in expected]
            previous = None
            for r in series:
                operating = r["operating_day"]
                model = (
                    batch["truck_model"]["run_id"]
                    if name.startswith("T")
                    else batch["model_id"]
                    if name == "E0-A"
                    else None
                )
                if (
                    r["model_id"] != model
                    or r["region"] != "daejeon"
                    or ("daily" in r) != case["daily_budget"]
                    or operating["mode"] != case["carry_mode"]
                    or operating["dj"] != case["dj"]
                    or operating["terminal"] != r["terminal"]
                    or operating["conflict"] != batch["conflict"]
                ):
                    raise ValueError("정책 모델·지역·운영일 실행 조건이 다릅니다.")
                _check_day(r, previous)
                previous = None if r["terminal"] else r
            metrics[name] = {
                **_metrics(series),
                "weekly": [_metrics(series[:7]), _metrics(series[7:])],
                **_distribution(series),
                **{
                    k: sum(r[k] for r in series)
                    for k in (
                        "empty_minutes",
                        "above_upper_minutes",
                        "excess_minutes",
                        "at_least_400_minutes",
                    )
                },
            }
        reports[label] = {"metrics": metrics, "judgment": {"verdict": "사람 검토"}}
        if not all(map(enough_tashu_samples, metrics.values())):
            insufficient.add(label)
        for a, b in ALL_PAIRS:
            if a not in names or b not in names:
                continue
            args = (metrics[a], metrics[b], rows[label, a], rows[label, b], criteria)
            diff = _compare(*args, expected)
            if (a, b) not in PAIRS or label.startswith("limit_"):
                pairs.append(
                    {
                        **diff,
                        "screen": "대조",
                        "reason": "일 한도 진단"
                        if label.startswith("limit_")
                        else "지급·배차 대조",
                        "service": None,
                        "efficiency": None,
                    }
                )
                continue
            screen = tashu_screen(*args)
            if label != "baseline":
                check = _direction(rows, label, (a, b))
                if not check["enough"] or check["reversed"]:
                    screen["screen"] = "보류"
                    screen["reason"] += " 조건 간 표본 부족 또는 방향 반전"
                screen["matched"] = check
            pairs.append({**diff, **screen})
        if (
            any(p["screen"] == "보류" and p["condition"] == label for p in pairs)
            or not all(map(tashu_evidence, group))
            or label in insufficient
        ):
            reports[label]["judgment"]["verdict"] = "보류"
        if label.startswith("limit_"):
            reports[label]["judgment"]["verdict"] = "진단 전용"
    candidate = batch["options"]["candidate"]
    holds = [p for p in pairs if p["policy"] == candidate and p["screen"] == "보류"]
    if (
        not batch["options"]["stress"]
        or holds
        or any(not label.startswith("limit_") for label in insufficient)
        or batch["daily_budget"]
        or batch["purpose"] != "main"
        or not all(
            tashu_evidence(r)
            for r in batch["rows"]
            if not r["condition"].startswith("limit_")
        )
    ):
        verdict = "보류"
    else:
        verdict = "진단 전용" if candidate == "T" else "사람 검토"
    reports["baseline"]["judgment"]["verdict"] = verdict
    return {
        "reports": reports,
        "analysis": {
            "pairs": pairs,
            "budget_comparison": _budget_comparison(rows, cases),
            "summary": {
                "candidate": candidate,
                "verdict": verdict,
                "truck_requires_rule_service": truck,
            },
            "min_tested_staffing": {},
        },
        "costs": [],
    }
