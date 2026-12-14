"""Drive에서 누락을 확인한 뒤 해당 시각으로 조회할 수 있는 원본만 복구한다."""

import argparse
import json
import os
import subprocess
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.collection.audit import inventory_slots
from ai_backend.collection.publish_status import Drive, rclone
from ai_backend.collection.realtime import collect_plan, tasks
from ai_backend.collection.sources import KST

GRIDS = Path(__file__).with_name("grids.csv")
LABELS = {
    "seoul/inventory": "서울 10분 재고",
    "daejeon/inventory": "대전 10분 재고",
    "seoul/hourly_inventory": "서울 시간별 재고",
    "weather/observation": "기상 실황",
    "weather/ultra_short_forecast": "초단기예보",
    "weather/short_forecast": "단기예보",
    "seoul/station_info": "서울 대여소 정보",
    "daejeon/station_info": "대전 대여소 정보",
}


def check_dates(start, end, today):
    if not today - timedelta(days=6) <= start <= end <= today:
        raise ValueError(
            "오늘을 포함한 최근 7일 안에서 시작일과 종료일을 선택해 주세요."
        )


def plan(start, end, now, grids=GRIDS):
    """값이 None인 원본은 확인만 한다. 과거 재고에 현재 응답을 넣지 않는다."""
    check_dates(start, end, now.date())
    daily = dict(tasks("daily", now, grids))
    expected = {}
    for offset in range((end - start).days + 1):
        day = end - timedelta(days=offset)
        for slots in inventory_slots(day).values():
            for key, instant in slots.items():
                if instant + timedelta(minutes=10) <= now:
                    expected[key] = None
        for city in ("seoul", "daejeon"):
            key = f"{city}/station_info/{day}.json.gz"
            if day < now.date() or (now.hour, now.minute) >= (0, 30):
                expected[key] = daily.get(key)
        for key, read in daily.items():
            if key.startswith(f"seoul/hourly_inventory/{day}/"):
                expected[key] = read

        # 정규 수집과 동일한 발표 회차·격자 계산을 재사용한다.
        # 10분의 업로드 여유를 둬서 진행 중인 수집을 누락으로 보지 않는다.
        for hour in range(24):
            for kind, minute in (("weather", 52), ("forecast", 22)):
                if kind == "forecast" and hour % 3 != 2:
                    continue
                scheduled = datetime(
                    day.year, day.month, day.day, hour, minute, tzinfo=KST
                )
                if scheduled + timedelta(minutes=10) <= now:
                    expected.update(tasks(kind, scheduled, grids))
    return expected


def present(root, keys):
    """동명 Drive 폴더까지 합산한다. 조회 실패를 빈 폴더로 처리하지 않는다."""
    drive = Drive(root)
    if not drive.folders("metadata", "runs"):
        raise ValueError("Drive 수집 루트를 확인할 수 없습니다.")
    found = set()
    # 날씨는 날짜 폴더 아래에 발표 시각별 하위 폴더가 있다.
    prefixes = set()
    for key in keys:
        depth = 2 if key.startswith("weather/") else 1
        prefixes.add(tuple(key.split("/")[:-depth]))
    for parts in sorted(prefixes):
        for parent in drive.folders(*parts):
            names = rclone(
                "lsf", parent, "--files-only", "--recursive", "--max-depth", "2"
            )
            found.update("/".join((*parts, name)) for name in names.splitlines())
    return found.intersection(keys)


def upload(root, directory):
    subprocess.run(
        [
            "rclone",
            "copy",
            str(directory),
            "gdrive:",
            "--drive-root-folder-id",
            root,
            "--retries",
            "3",
            "--immutable",
            "--no-traverse",
            "--include",
            "*.json.gz",
        ],
        check=True,
    )


def recover(root, expected, now, *, budget_seconds=2400):
    until = time.monotonic() + budget_seconds
    before = present(root, expected)
    missing = expected.keys() - before
    pending = [(key, read) for key, read in expected.items() if key in missing and read]
    attempted = set()
    failed = {}
    # 일부 API가 느리더라도 완료한 묶음은 먼저 Drive에 보존한다.
    for index in range(0, len(pending), 100):
        if time.monotonic() >= until:
            break
        with TemporaryDirectory() as temp:
            base = Path(temp)
            batch = pending[index : index + 100]
            raw = base / "raw"
            summary = base / "summary.json"
            collect_plan("recovery", now, raw, set(), batch, summary)
            result = json.loads(summary.read_text(encoding="utf-8"))
            failed.update({entry["key"]: entry["error"] for entry in result["failed"]})
            attempted.update(key for key, _ in batch)
            if result["written"]:
                try:
                    upload(root, raw)
                except subprocess.CalledProcessError:
                    # 일부만 전송됐을 수 있으므로 아래에서 실제 Drive 상태로 판정한다.
                    for key, _ in batch:
                        failed.setdefault(key, "Drive 전송 실패")

    # 전송 명령의 성공만으로 복구 완료로 집계하지 않는다.
    verified = present(root, missing) if missing else set()
    groups = {}
    for prefix, label in LABELS.items():
        keys = {key for key in missing if key.startswith(prefix + "/")}
        if not keys and not any(key.startswith(prefix + "/") for key in expected):
            continue
        left = keys - verified
        groups[label] = {
            "missing": len(keys),
            "verified": len(keys & verified),
            "unavailable": sum(expected[k] is None for k in left),
            "failed": len(left & attempted),
            "deferred": sum(
                expected[k] is not None and k not in attempted for k in left
            ),
        }
    return {
        "groups": groups,
        "remaining": {
            key: (
                "과거 조회 불가"
                if expected[key] is None
                else "시간 제한으로 미시도"
                if key not in attempted
                else failed.get(key, "Drive 업로드 미확인")
            )
            for key in sorted(missing - verified)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    now = datetime.now(KST)
    expected = plan(args.start, args.end, now)
    result = recover(os.environ["DRIVE_FOLDER_ID"], expected, now)
    result.update(
        start=str(args.start),
        end=str(args.end),
        checked_at=datetime.now(KST).isoformat(),
    )
    args.report.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(f"### {args.start} ~ {args.end} (KST) Drive 대조 결과", file=out)
            print(
                "| 항목 | 누락 | 복구 확인 | 과거 조회 불가 | 실패 | 미시도 |", file=out
            )
            print("|---|---:|---:|---:|---:|---:|", file=out)
            for name, counts in result["groups"].items():
                print(
                    f"| {name} | " + " | ".join(map(str, counts.values())) + " |",
                    file=out,
                )
    if any(row["failed"] or row["deferred"] for row in result["groups"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
