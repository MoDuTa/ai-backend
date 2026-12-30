"""P68 · 검증용 규칙 D의 변동과 허용치를 학습 정책 실행 전에 기록한다."""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

from ..regions import SEOUL
from ..version import ENVIRONMENT_VERSION
from .periods import KST
from .recording import read_report


@dataclass(frozen=True)
class Criteria:
    min_count: int
    min_coverage: float
    min_data_coverage: float
    min_application_rate: float
    max_extra_seconds: float
    max_center_pp: float
    max_points_per_day: int
    max_km_per_day: float
    rental_reduction: float = 0.05
    tolerance_pp: float = 0.1
    cost_growth: float = 0.10
    cost_reduction: float = 0.10

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"P68 기준값 오류 · {key}")
        if (
            type(self.min_count) is not int
            or not self.min_count
            or type(self.max_points_per_day) is not int
        ):
            raise ValueError("공통 표본 하한은 양의 정수, P 상한은 정수여야 합니다.")
        if not all(
            0 < v <= 1
            for v in (
                self.min_coverage,
                self.min_data_coverage,
                self.min_application_rate,
                self.rental_reduction,
                self.cost_reduction,
            )
        ):
            raise ValueError("확보율과 최소 감소율은 0 초과 1 이하여야 합니다.")
        if max(self.max_center_pp, self.tolerance_pp) > 100:
            raise ValueError("허용 악화 폭은 100%p 이하여야 합니다.")

    def allows_distance(self, meters: int) -> bool:
        # JSON에 기록한 십진 km를 기준으로 비교한다. 1m 미만의 여유를 올림하지 않는다.
        return meters <= Decimal(str(self.max_km_per_day)) * 1000


def baseline(ids):
    """개별 검증의 체크섬을 검사하고 날짜·시민 시드별 측정값을 유지한다."""
    if (
        not isinstance(ids, list)
        or len(ids) < 2
        or any(not isinstance(key, str) for key in ids)
    ):
        raise ValueError("서로 다른 D 검증 기록을 두 개 이상 지정하세요.")
    rows = []
    seen = set()
    conditions = None
    for key in ids:
        meta, report = read_report(key, SEOUL)
        if (
            "requests" not in report
            or meta.get("phase") != "validation"
            or meta.get("preset") != "D"
            or meta.get("predictor") != "model-c"
            or meta.get("minutes") != 10
            or meta.get("execution", {}).get("environment_version")
            != ENVIRONMENT_VERSION
            or meta.get("policy", {}).get("kind") != "rule"
        ):
            raise ValueError("현행 서울 D 기본 예측·배차의 검증 기록만 사용하세요.")
        pair = meta["day"], meta["seed"]
        if pair in seen:
            raise ValueError("D 기준선의 날짜·시민 시드가 중복됩니다.")
        seen.add(pair)
        config = {
            k: meta[k]
            for k in ("purpose", "experiment", "budget", "intercept", "code_sha256")
        }
        config["model"] = meta["forecast"]["model"]
        if conditions is not None and config != conditions:
            raise ValueError("D 기준선의 모델·실험 조건이 다릅니다.")
        conditions = config
        req = report["requests"]
        rows.append(
            {
                "id": key,
                "day": pair[0],
                "seed": pair[1],
                "sha256": meta["files"]["report.json"],
                "rental": req["rental"]["failure_rate"],
                "return": req["return"]["failure_rate"],
                "abandonment": req["abandonment_rate"],
                "seconds": req["seconds_per_request"],
                "points": report["mileage"]["episode_approved_points"],
                "km": report["reward"]["seoul"]["distance_km"],
            }
        )
    spread = {}
    for field in ("rental", "return", "abandonment", "seconds", "points", "km"):
        values = [r[field] for r in rows]
        if None in values or not all(isfinite(x) for x in values):
            raise ValueError(f"D 기준선의 {field} 지표를 산출할 수 없습니다.")
        spread[field] = {
            "min": min(values),
            "max": max(values),
            "mean": mean(values),
            "std": pstdev(values),
        }
    return {"conditions": conditions, "rows": rows, "spread": spread}


CHECK_NAMES = {"no_leakage", "legal_actions", "payment_integrity"}


def _validate_checks(checks):
    if (
        not isinstance(checks, dict)
        or set(checks) != CHECK_NAMES
        or any(type(v) is not bool for v in checks.values())
    ):
        raise ValueError("P68 사전 검증 결과를 확인하세요.")


def read_checks(path: Path, registration, *, validation_id, days, seeds, records):
    """시험 개봉 전 확인한다. G는 E 가중치를 쓰더라도 별도 배차 조건으로 검사한다."""
    if not registration:
        raise ValueError("P68 기준을 등록한 실행에만 검증 근거를 지정하세요.")
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    baseline_conditions = registration["baseline"]["conditions"]
    scope = {
        "phase": "final" if validation_id is not None else "validation",
        "validation_id": validation_id,
        "dates": sorted(day.isoformat() for day in days),
        "citizen_seeds": sorted(seeds),
        "purpose": baseline_conditions["purpose"],
        "monthly_budget": baseline_conditions["budget"],
        "model": baseline_conditions["model"],
        "code_sha256": baseline_conditions["code_sha256"],
    }
    if not isinstance(spec, dict) or "candidates" not in spec:
        raise ValueError("P68 검증 근거에 candidates 객체가 필요합니다.")
    candidates = spec.pop("candidates", None)
    # bool과 정수가 같은 값으로 비교되는 경우도 거부한다.
    if (
        spec != scope
        or type(spec["monthly_budget"]) is not int
        or any(type(s) is not int for s in spec["citizen_seeds"])
    ):
        raise ValueError(
            "P68 검증 근거의 실행 범위가 다릅니다. 단계·검증 ID·날짜·시드·용도·예산·모델·코드를 확인하세요."
        )
    if not isinstance(candidates, dict) or not candidates.keys() <= {"E", "F", "G"}:
        raise ValueError("P68 후보는 E, F, G 중에서 지정하세요.")
    for name, evidence in candidates.items():
        if not isinstance(evidence, dict) or set(evidence) != {
            "policies",
            "reference",
            "checks",
        }:
            raise ValueError(f"P68 {name} 정책·근거·검사 결과를 확인하세요.")
        if (
            not isinstance(evidence["reference"], str)
            or not evidence["reference"].strip()
        ):
            raise ValueError(f"P68 {name} 검증 근거 식별자가 필요합니다.")
        key = "E" if name == "G" else name
        expected = {
            str(seed): {
                "run_id": pair[key]["run_id"],
                "steps": pair[key]["steps"],
                "policy_sha256": pair[key]["sha256"]["policy.pt"],
            }
            for seed, pair in records.items()
        }
        if evidence["policies"] != expected or any(
            type(row["steps"]) is not int for row in evidence["policies"].values()
        ):
            raise ValueError(f"P68 {name} 학습 시드 또는 정책 판본이 다릅니다.")
        _validate_checks(evidence["checks"])
    return {**scope, "candidates": candidates}


def register(path: Path, conditions, reserved):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"baseline_ids", "criteria"}
    if not isinstance(spec, dict) or set(spec) not in (required, required | {"checks"}):
        raise ValueError("P68 파일의 baseline_ids, criteria를 확인하세요.")
    try:
        criteria = Criteria(**spec["criteria"])
    except TypeError as exc:
        raise ValueError(
            "P68 필수 기준이 누락되었거나 알 수 없는 항목이 있습니다."
        ) from exc
    # 구판 공통 checks는 적용 범위를 확인할 수 없으므로 판정에 쓰지 않는다.
    if "checks" in spec:
        _validate_checks(spec["checks"])
    reference = baseline(spec["baseline_ids"])
    if reference["conditions"] != conditions:
        raise ValueError("D 기준선과 일괄 평가의 입력 모델·실험 조건이 다릅니다.")
    if (
        reserved
        and max(row["day"] for row in reference["rows"]) >= min(reserved).isoformat()
    ):
        raise ValueError("D 기준선은 최종 시험 기간보다 앞서야 합니다.")
    return {
        "registered_at": datetime.now(KST).isoformat(),
        "baseline": reference,
        "criteria": asdict(criteria),
        "aggregation": "paired-counts-v1",
    }


def judge(report, rows, candidate, criteria, checks):
    """방향별 공통 표본으로 서비스를, 정산 포함 전체 실적으로 운영비를 판정한다."""
    if checks is None:
        return {
            "verdict": "보류",
            "reason": f"{candidate} 후보의 해당 실행 검증 근거 없음",
        }
    _validate_checks(checks)
    pair = report["matched"][candidate + "-D"]
    rental, returned, abandoned = pair["rental"], pair["return"], pair["abandonment"]
    metrics = report["metrics"]
    new, base = metrics[candidate], metrics["D"]
    worst = pair["worst_center"]
    n = pair["counts"]["resolved_rentals"]
    if (
        any(
            d["count"] < criteria.min_count
            or d["coverage"] is None
            or d["coverage"] < criteria.min_coverage
            for d in (rental, returned)
        )
        or n < criteria.min_count
        or n < criteria.min_coverage * pair["counts"]["rental_original"]
        or worst is None
        or any(
            r["data_coverage"] is None
            or r["data_coverage"] < criteria.min_data_coverage
            for r in rows
        )
        or any(
            (r["requests"][k]["application_rate"] or 0) < criteria.min_application_rate
            for r in rows
            for k in (candidate, "D")
        )
    ):
        return {
            "verdict": "보류",
            "reason": "공통 표본·입력·정책 적용률 또는 센터 근거 부족",
        }
    burden = (
        new["requests"]["seconds_per_request"] - base["requests"]["seconds_per_request"]
    )
    guards = {
        **checks,
        "forecast_ready": all(row["forecast_ready"] for row in rows),
        "movement": burden <= criteria.max_extra_seconds,
        "center": worst["change_pp"] <= criteria.max_center_pp,
        "points": all(
            row["totals"][candidate]["approved_points"] <= criteria.max_points_per_day
            for row in rows
        ),
        "distance": all(
            criteria.allows_distance(row["totals"][candidate]["distance_m"])
            for row in rows
        ),
        "return": returned["change_pp"] <= criteria.tolerance_pp,
        "abandonment": abandoned["candidate_rate"] <= abandoned["baseline_rate"],
    }
    costs = ("approved_points", "distance_m")

    # 규칙 정책의 기준값이 0이면 증감량만 표시한다.
    def relative(key):
        return (new[key] - base[key]) / base[key] if base[key] else None

    # 분모 0은 상대 개선의 근거로 쓰지 않는다. 0에서 양수로 늘면 비용 상한을 넘는다.
    service = (
        rental["baseline_rate"] > 0
        and rental["candidate_rate"]
        <= rental["baseline_rate"] * (1 - criteria.rental_reduction)
        and all(new[k] <= base[k] * (1 + criteria.cost_growth) for k in costs)
    )
    efficiency = (
        rental["change_pp"] <= criteria.tolerance_pp
        and all(new[k] <= base[k] for k in costs)
        and any(
            base[k] > 0 and new[k] <= base[k] * (1 - criteria.cost_reduction)
            for k in costs
        )
    )
    ok = all(guards.values())
    verdict = "통과" if ok and (service or efficiency) else "미통과"
    if (
        not service
        and not efficiency
        and ok
        and (not rental["baseline_rate"] or not any(base[k] for k in costs))
    ):
        verdict = "보류"
    return {
        "verdict": verdict,
        "guards": guards,
        "A": ok and service,
        "B": ok and efficiency,
        "extra_seconds_per_request": burden,
        "points_delta": new["approved_points"] - base["approved_points"],
        "km_delta": (new["distance_m"] - base["distance_m"]) / 1000,
        "points_change_rate": relative("approved_points"),
        "distance_change_rate": relative("distance_m"),
        "worst_center": worst,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_ids", nargs="+")
    try:
        reference = baseline(parser.parse_args().baseline_ids)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            reference,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
