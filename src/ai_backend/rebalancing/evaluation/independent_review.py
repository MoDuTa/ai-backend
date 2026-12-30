"""독립형 본 실험의 사후 검토. 기존 비교표와 배포 포인터는 수정하지 않는다."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from ..independent_run import preregistration
from ..regions import get_region
from .independent_comparison import POLICIES, read_batch, validation_days
from .independent_metrics import (
    BATCH_SCHEMA,
    BOUNDARY_MISMATCH,
    SAFETY_CHECKS,
    aggregate_days,
    settlement_status,
    weekly_boundaries_match,
)
from .independent_overlap import _CASES, compare_sensitivity, service_reversals
from .independent_preflight import load_independent_preflight
from .p68 import Criteria
from .recording import encode


def review_template(batch):
    if "resources" in batch:
        raise ValueError("운영 자원 진단 결과는 공식 채택에 사용할 수 없습니다.")
    if batch["schema"] != BATCH_SCHEMA:
        raise ValueError("이전 비교표는 조회 전용입니다. 새 기준으로 다시 비교하세요.")
    return {
        "region": batch["region"],
        "batch_id": batch["batch_id"],
        "summary_sha256": sha256(encode(batch).encode("utf8")).hexdigest(),
        "reviewer": "",
        "checks": {key: {"passed": None, "evidence": ""} for key in SAFETY_CHECKS},
    }


def _review(batch, evidence, registration):
    expected = review_template(batch)
    if (
        not isinstance(evidence, dict)
        or set(evidence) != set(expected)
        or any(
            evidence[key] != expected[key]
            for key in ("region", "batch_id", "summary_sha256")
        )
    ):
        raise ValueError("검토서와 비교표 지역·ID·체크섬이 일치하지 않습니다.")
    if (
        batch["purpose"] != "main"
        or batch["phase"] != "validation"
        or registration["purpose"] != "main"
        or any(
            batch[key] != registration[key]
            for key in ("region", "split", "seed", "criteria")
        )
        or batch["preflight_sha256"] != registration["sha256"]
    ):
        raise ValueError("본 실험 사전 등록과 일치하는 검증 기록만 판정합니다.")
    checks = evidence["checks"]
    if (
        not isinstance(evidence["reviewer"], str)
        or not evidence["reviewer"].strip()
        or not isinstance(checks, dict)
        or set(checks) != set(SAFETY_CHECKS)
    ):
        raise ValueError("검토자와 모든 안전 조건이 필요합니다.")
    safety = {}
    for key, item in checks.items():
        if (
            not isinstance(item, dict)
            or set(item) != {"passed", "evidence"}
            or type(item["passed"]) is not bool
            or not isinstance(item["evidence"], str)
            or not item["evidence"].strip()
        ):
            raise ValueError(f"{key} 검사 결과와 확인 근거가 필요합니다.")
        safety[key] = item["passed"]

    region = batch["region"]
    rows = batch["rows"]
    sensitivity = compare_sensitivity(region, rows)
    if not sensitivity["complete"] or sensitivity != batch["sensitivity"]:
        raise ValueError("동일 실험의 전체 민감도 결과가 필요합니다.")
    dates = [(day.isoformat(), batch["seed"]) for day in validation_days(region)]
    criteria = Criteria(**registration["criteria"])
    invalid_boundaries = []
    for condition in _CASES[region]:
        baseline = condition == "baseline"
        case_rows = [r for r in rows if r["condition"] == condition]
        report = aggregate_days(
            case_rows,
            expected=dates,
            policies=POLICIES if baseline else POLICIES[1:],
            criteria=criteria,
            safety=safety if baseline else None,
        )
        if baseline:
            decision = report["judgment"]
        # 추가 조건은 진단 전용이라 기본 조건의 판정만 사용하면 마감 누락을 놓친다.
        if not weekly_boundaries_match(case_rows, dates):
            invalid_boundaries.append(condition)
    if invalid_boundaries:
        decision = {
            "verdict": "보류",
            "A": False,
            "B": False,
            "reason": BOUNDARY_MISMATCH,
            "invalid_boundaries": invalid_boundaries,
        }
        return {"review": evidence, "model_id": batch["model_id"], "judgment": decision}
    reversals = service_reversals(sensitivity)
    if reversals:
        decision = {
            "verdict": "보류",
            "A": False,
            "B": False,
            "reason": "민감도 조건에서 서비스 개선 효과 반전",
            "service_reversals": [
                {"condition": case, "metric": key} for case, key in reversals
            ],
        }
    pending = [
        {
            k: r[k]
            for k in (
                "day",
                "policy",
                "condition",
                "unsettled_trips",
                "unsettled_points",
            )
        }
        for r in rows
        if r["terminal"]
        and (settlement_status(r) != "정산 완료" or r["settled"] is not True)
    ]
    if pending:
        decision = {
            **decision,
            "A": False,
            "B": False,
            "verdict": "보류",
            "reason": "주간 마감 후 운행 또는 금액 미정산",
            "unsettled": pending,
        }
    return {"review": evidence, "model_id": batch["model_id"], "judgment": decision}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=tuple(_CASES))
    parser.add_argument("batch_id")
    parser.add_argument(
        "--review", type=Path, help="검토자·항목별 결과와 근거를 입력한 JSON"
    )
    args = parser.parse_args(argv)
    try:
        batch = read_batch(args.region, args.batch_id)
        if batch["purpose"] != "main" or not batch["sensitivity"]["complete"]:
            raise ValueError("민감도까지 실행한 본 실험 기록이 필요합니다.")
        if args.review:
            registration = load_independent_preflight(
                preregistration(get_region(args.region), batch["model_id"]),
                region=args.region,
                expected_digest=batch["preflight_sha256"],
                require_main=True,
            )
            result = _review(
                batch,
                json.loads(args.review.read_text(encoding="utf-8-sig")),
                registration,
            )
        else:
            result = review_template(batch)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
