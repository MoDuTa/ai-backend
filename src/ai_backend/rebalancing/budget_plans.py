"""운영 원장과 분리된 모의 월 배정표의 미리보기·등록·대조."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from .engine.budget import allocate_month, load_plan, save_plan


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"중복 설정 항목 · {key}")
        result[key] = value
    return result


def build_plans(source: Path):
    """회계 누적액은 직접 입력한다. 전월 배정·승인·잠재액을 혼동하지 않는다."""
    entries = json.loads(
        source.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique
    )
    if not isinstance(entries, list) or not entries:
        raise ValueError("월별 자료를 JSON 배열로 입력하세요.")
    result = {}
    for row in entries:
        if (
            not isinstance(row, dict)
            or not {
                "month",
                "station_counts",
                "source",
                "as_of",
                "paid_ytd",
                "expired_ytd",
                "previous_allocations",
                "previous_potential",
            }
            <= row.keys()
        ):
            raise ValueError(
                "대상 월, 시점, 출처, 대여소 수, 회계 누계, 전월 배정 지역과 잠재액 표가 필요합니다."
            )
        prior = row["previous_allocations"]
        if (
            not isinstance(prior, list)
            or not all(isinstance(k, str) and k.strip() for k in prior)
            or len(prior) != len(set(prior))
            or not isinstance(row["previous_potential"], dict)
            or not isinstance(row["station_counts"], dict)
            or not isinstance(row.get("adjustments", {}), dict)
        ):
            raise ValueError(
                "전월 배정 지역은 중복 없는 배열, 나머지 지역별 값은 객체로 지정하세요."
            )
        plan = allocate_month(**{**row, "as_of": datetime.fromisoformat(row["as_of"])})
        if plan.month in result:
            raise ValueError("한 계획에 동일한 대상 월이 있습니다.")
        result[plan.month] = plan
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="월별 배정 근거 JSON")
    parser.add_argument("--drive", type=Path, help="bike-ai 루트")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--publish",
        action="store_true",
        help="검토한 표만 등록 (기존 판본 덮어쓰기 금지)",
    )
    action.add_argument(
        "--verify", action="store_true", help="저장한 전국·지역 표와 입력 근거 대조"
    )
    args = parser.parse_args(argv)
    if (args.publish or args.verify) and (not args.drive or not args.drive.is_dir()):
        parser.error("등록·대조에는 기존 --drive 경로가 필요합니다.")
    try:
        plans = build_plans(args.source)
        for month, plan in sorted(plans.items()):
            if args.publish or args.verify:
                root = args.drive.resolve() / "config" / "rebalancing" / "budgets"
                if (root / month).resolve() != root / month:
                    raise ValueError("외부로 연결된 예산표 경로입니다.")
                if args.publish:
                    save_plan(root, plan)
                load_plan(root, month, expected_digest=plan.digest)
            print(
                month,
                plan.basis,
                plan.national_limit,
                "P",
                ", ".join(f"{r.region} {r.amount:,}P" for r in plan.allocations),
                plan.digest,
            )
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
