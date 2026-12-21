"""서울 대여이력 수집기를 되돌리기 전에 수집일별 미완료 보완을 점검한다."""

import argparse
import json
from datetime import date, datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.collection import rental_backfill as backfill
from ai_backend.collection.rental_history import rental_tasks
from ai_backend.collection.sources import KST


def _inconsistent(key, known, qualities):
    partial = backfill.marker(key, "partial") in known
    reported = backfill.marker(key, "reported") in known
    failed = backfill.marker(key, "failed") in known
    if key not in known:
        return partial or reported
    # 원본을 읽지 못하거나 기존 상태가 실제 품질과 모순되면 완료로 판정하지 않는다.
    if key not in qualities:
        return True
    return (
        failed
        or (partial and reported)
        or partial != backfill.needs_retry(qualities[key])
    )


def _inspect(day, plan, output, receipts, drive=None):
    existing = set()
    if drive is not None:
        existing = {
            path
            for key, _ in plan
            for path in backfill.lookup_keys(key)
            if (drive / path).is_file()
        }
    known, qualities, *_ = backfill.restore(
        plan, existing, output, receipts, drive, day.isoformat(), verify_quality=True
    )
    # 수집기와 같은 판본·실패 차감 규칙으로 다음 조회 번호를 결정한다.
    issues = []
    for (base, _), (next_key, _) in zip(
        plan, backfill.retry_plan(plan, known), strict=True
    ):
        paths = list(backfill.variants(base))
        hour = datetime.strptime(Path(base).name, "%Y%m%d_%H.json.gz")
        item = {"rental_hour_kst": hour.strftime("%Y-%m-%d %H:00")}
        if base not in known:
            item["status"] = "missing_base"
        elif any(_inconsistent(key, known, qualities) for key in paths):
            item["status"] = "unknown"
        elif next_key not in known:
            remaining = sum(
                key not in known and backfill.marker(key, "failed") not in known
                for key in paths[1:]
            )
            item.update(status="pending", next_key=next_key, remaining=remaining)
        elif backfill.marker(next_key, "partial") in known:
            item.update(status="exhausted", remaining=0)
        else:
            continue
        issues.append(item)
    return {
        "collection_day_kst": day.isoformat(),
        "checked_hours": len(plan),
        "complete_hours": len(plan) - len(issues),
        "issues": issues,
    }


def check(day, *, drive=None, output=None, receipts=None):
    # 점검 실행 시각과 무관하게 해당 수집일의 전날 보정 대상 24개를 확인한다.
    start = datetime.combine(day, time(4), tzinfo=KST)
    plan = [task for task in rental_tasks(start) if "/backfill/" in task[0]]
    if drive is not None:
        # 동기화된 Drive는 Actions의 기존 파일 목록과 --prior로만 사용한다.
        # 로컬 원본으로 취급하면 원격 failed 표시 대신 로컬 해시를 찾게 된다.
        with TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            return _inspect(day, plan, scratch / "raw", scratch / "receipts", drive)
    return _inspect(day, plan, output, backfill.receipt_root(output, receipts))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--day", required=True, type=date.fromisoformat, help="수집일(KST)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--drive-root", type=Path, help="동기화된 MoDuTa-Realtime 루트")
    source.add_argument("--output", type=Path, help="로컬 수집에 사용한 원본 폴더")
    parser.add_argument(
        "--receipts", type=Path, help="로컬 수집에 사용한 별도 상태 폴더"
    )
    args = parser.parse_args(argv)
    if args.drive_root and args.receipts:
        parser.error("--receipts는 --output과 함께 사용하세요.")
    if not (args.drive_root or args.output).is_dir():
        parser.error("수집 원본 폴더를 확인하세요.")
    report = check(
        args.day, drive=args.drive_root, output=args.output, receipts=args.receipts
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
