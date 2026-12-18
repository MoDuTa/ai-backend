"""Actions 실행 결과와 Drive의 지역별 전일 재고 슬롯을 기록한다."""

import argparse
import json
import os
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ai_backend.collection.rental_backfill import confirmed_receipts
from ai_backend.collection.sources import KST

REGIONS = ("seoul", "daejeon")


def timestamp(value):
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError("시간대가 있는 시각을 지정하세요")
    return moment.astimezone(KST)


def scheduled_time(cron, event_time, created_at):
    if not cron:
        return None, "manual"
    if event_time:
        return timestamp(event_time), "event"
    if not created_at:
        return None, "unknown"
    # GitHub의 schedule 페이로드는 보통 cron만 포함한다. 워커 시작 시각은
    # 대기열 지연이 있으므로 실행 생성 시각 이전의 가장 가까운 회차로 추정한다.
    minute, hour, *days = cron.split()
    if days != ["*", "*", "*"]:
        raise ValueError(f"지원하지 않는 수집 주기: {cron}")
    created = timestamp(created_at).astimezone(UTC)
    hours = range(24) if hour == "*" else [int(h) for h in hour.split(",")]
    # Minute lists are used by older runs; the new inventory schedule uses a stepped range.
    if "/" in minute:
        bounds, step = minute.split("/")
        first, last = map(int, bounds.split("-"))
        minutes = range(first, last + 1, int(step))
    else:
        minutes = [int(value) for value in minute.split(",")]
    candidates = [
        (created - timedelta(days=days_ago)).replace(
            hour=h, minute=m, second=0, microsecond=0
        )
        for days_ago in (0, 1)
        for h in hours
        for m in minutes
    ]
    return max(t for t in candidates if t <= created).astimezone(
        KST
    ), "estimated_from_run_created_at"


def inventory_slots(day):
    start = datetime.combine(day, datetime.min.time(), tzinfo=KST)
    return {
        region: {
            f"{region}/inventory/{day}/{slot:%H%M}.json.gz": slot
            for slot in (start + timedelta(minutes=10 * i) for i in range(144))
        }
        for region in REGIONS
    }


def due_inventory_times(expected, as_of):
    """슬롯 시작 3분 뒤인 GitHub 예약 시각부터 확보·누락을 집계한다."""
    return [slot for slot in expected.values() if slot + timedelta(minutes=3) <= as_of]


def coverage(slots, existing):
    result = {}
    for region, expected in slots.items():
        missing = [
            slot.strftime("%H:%M")
            for key, slot in expected.items()
            if key not in existing
        ]
        result[region] = {
            "expected": len(expected),
            "present": len(expected) - len(missing),
            "missing_count": len(missing),
            "missing_slots_kst": missing,
        }
    return result


def write_report(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def audit_inventory(day, root, run):
    slots = inventory_slots(day)
    # 필터 파일은 공개할 보고서 디렉터리 밖에 둔다. rclone 오류를 빈 결과로 처리하지 않는다.
    keys = root.parent / "inventory-audit-keys.txt"
    keys.write_text(
        "".join(f"{key}\n" for expected in slots.values() for key in expected),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            "rclone",
            "lsf",
            "gdrive:",
            "--recursive",
            "--files-only",
            "--files-from",
            str(keys),
            "--drive-root-folder-id",
            os.environ["DRIVE_FOLDER_ID"],
            "--retries",
            "3",
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    report = {
        "date_kst": day.isoformat(),
        "checked_at": datetime.now(KST).isoformat(),
        "run": run,
    }
    if result.returncode:
        report.update(status="lookup_failed", exit_code=result.returncode)
    else:
        report.update(
            status="checked", regions=coverage(slots, set(result.stdout.splitlines()))
        )
    write_report(root, f"metadata/inventory_coverage/{day}/{run}.json", report)
    if result.returncode:
        raise SystemExit(result.returncode)
    for region, stats in report["regions"].items():
        message = (
            f"{day} {region}: {stats['present']}/144, 누락 {stats['missing_count']}회"
        )
        print(message)
        if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(step_summary).open("a", encoding="utf-8") as stream:
                stream.write(f"- {message}\n")


def record_run(root, run, started, kind):
    env = os.environ
    cron = env.get("SCHEDULE", "")
    scheduled, source = scheduled_time(
        cron, env.get("SCHEDULED_AT"), env.get("CREATED_AT")
    )
    summary_file = root.parent / "collection-summary.json"
    summary = (
        json.loads(summary_file.read_text(encoding="utf-8"))
        if summary_file.exists()
        else None
    )
    result = {
        "kind": kind,
        "run": run,
        "event": env["GITHUB_EVENT_NAME"],
        "cron_utc": cron or None,
        "scheduled_at": scheduled.isoformat() if scheduled else None,
        "scheduled_at_source": source,
        "run_created_at": env.get("CREATED_AT") or None,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(KST).isoformat(),
        "start_delay_seconds": (started - scheduled).total_seconds()
        if scheduled
        else None,
        "drive_lookup": env["LOOKUP_STATUS"],
        "collection": env["COLLECT_STATUS"],
        "upload": env["UPLOAD_STATUS"],
        "inventory_audit": env["AUDIT_STATUS"],
        "collection_summary": summary,
    }
    write_report(root, f"metadata/runs/{kind}/{started:%Y-%m-%d}/{run}.json", result)
    if kind == "rental_history":
        # 보고서가 게시되더라도 수집 요약을 남기지 못한 파일은 다음 회차에 복구한다.
        paths = confirmed_receipts(
            root.parent / "receipts", result["collection_summary"]
        )
        (root.parent / "rental-receipts.txt").write_text(
            "".join(f"{path}\n" for path in paths), encoding="utf8"
        )
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "record"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat)
    args = parser.parse_args()
    started = timestamp(os.environ["JOB_STARTED_AT"])
    run = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if args.action == "coverage":
        day = args.date or started.date() - timedelta(days=1)
        audit_inventory(day, args.root, run)
    else:
        record_run(args.root, run, started, os.environ["KIND"])


if __name__ == "__main__":
    main()
