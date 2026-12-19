"""Drive 원본은 내려받지 않고 파일 이름과 실행 보고서로 공개 현황을 만든다."""

import argparse
import json
import os
import subprocess
import time
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.collection.audit import due_inventory_times, inventory_slots, timestamp
from ai_backend.collection.public_status import RUN_ID, decode_day, public_run
from ai_backend.collection.realtime import (
    KINDS,
    expired_observation,
    grid_fingerprint,
    tasks,
)
from ai_backend.collection.rental_backfill import COUNTS
from ai_backend.collection.sources import KST
from ai_backend.collection.status import rental_attempts
from ai_backend.collection.time_limit import remaining_seconds, time_limit

GRIDS = Path(__file__).with_name("grids.csv")


def rclone(command, folder, *args):
    result = subprocess.run(
        [
            "rclone",
            command,
            "gdrive:",
            *args,
            "--drive-root-folder-id",
            folder,
            "--retries",
            "3",
        ],
        check=True,
        timeout=remaining_seconds(),
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    return result.stdout


class Drive:
    def __init__(self, root):
        self.root = root
        self.directories = cache(self._directories)
        self.weather_files = cache(self._weather_files)

    @staticmethod
    def _directories(parent):
        # Drive는 같은 이름의 폴더를 허용한다. 경로 문자열 대신 부모 ID로 열거한다.
        return json.loads(
            rclone("lsjson", parent, "--dirs-only", "--no-modtime", "--no-mimetype")
        )

    def folders(self, *parts):
        parents = [self.root]
        for part in parts:
            parents = [
                d["ID"]
                for parent in parents
                for d in self.directories(parent)
                if d["Name"] == part
            ]
        return parents

    def inventory(self, region, day):
        names = set()
        for parent in self.folders(region, "inventory", str(day)):
            names.update(rclone("lsf", parent, "--files-only").splitlines())
        return names

    def _weather_files(self, product, day, hour):
        # 같은 이름의 발표 폴더가 여러 개여도 격자별 파일은 한 번만 센다.
        names = set()
        for parent in self.folders("weather", product, day, hour):
            names.update(rclone("lsf", parent, "--files-only").splitlines())
        return names

    def reports(self, kind, day, known):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            excluded = base / "existing.txt"
            excluded.write_text(
                "".join(f"- /{run}.json\n" for run in sorted(known))
                + "+ /*.json\n- **\n",
                encoding="utf-8",
            )
            for i, parent in enumerate(
                self.folders("metadata", "runs", kind, str(day))
            ):
                dest = base / str(i)
                rclone(
                    "copy",
                    parent,
                    str(dest),
                    "--max-depth",
                    "1",
                    "--filter-from",
                    str(excluded),
                )
                yield from dest.glob("*.json")


def check_weather(drive, record, now):
    """실패한 회차만 원래 발표 시각과 격자로 다시 확인한다. 최초 결과는 보존한다."""
    record.pop("weather_check", None)
    summary = record.get("collection_summary", {})
    if record["kind"] not in ("weather", "forecast") or not summary.get("started_at"):
        return
    if (
        record.get("collection") == "success"
        and record.get("upload") == "success"
        and not summary.get("failed")
    ):
        return
    started = timestamp(summary["started_at"])
    keys = [key for key, _ in tasks(record["kind"], started, GRIDS)]
    if (
        started > now
        or len(keys) != summary.get("planned")
        or grid_fingerprint(keys) != summary.get("grid_sha256")
    ):
        return  # 다른 격자 구성이나 불완전한 보고서로 완료를 추정하지 않는다.
    present = unavailable = 0
    for key in keys:
        _, product, day, hour, name = key.split("/")
        if name in drive.weather_files(product, day, hour):
            present += 1
        elif expired_observation(key, now):
            unavailable += 1
    record["weather_check"] = {
        "expected": len(keys),
        "present": present,
        "unavailable": unavailable,
    }


def _read_reports(drive, kind, day, runs):
    known = set()
    repair = set()
    for run, previous in runs.items():
        if previous["kind"] != kind:
            continue
        summary = previous.get("collection_summary") or {}
        if kind in ("weather", "forecast") and summary and "started_at" not in summary:
            continue  # 구버전 공개본에 없던 수집 기준 시각을 다시 읽는다.
        if (
            kind == "rental_history"
            and "quality_unavailable" not in summary
            and all(field in summary for field in COUNTS)
        ):
            # 네 품질 지표만 보존한 중간 버전의 실행 ID를 다시 조회한다.
            repair.add(run)
            continue
        known.add(run)

    added = {}
    unreadable = 0
    for file in drive.reports(kind, day, known):
        try:
            if not RUN_ID.fullmatch(file.stem):
                raise ValueError("잘못된 파일명")
            record = public_run(json.loads(file.read_text(encoding="utf-8")), kind, day)
            if record["run"] != file.stem:
                raise ValueError("실행 ID 불일치")
            if file.stem in repair:
                # public_run이 검증한 건수만 복구한다. 누락을 0으로 간주하지 않는다.
                count = record.get("collection_summary", {}).get("quality_unavailable")
                if count is None:
                    continue
                previous = runs[file.stem]
                record = {
                    **previous,
                    "collection_summary": {
                        **previous["collection_summary"],
                        "quality_unavailable": count,
                    },
                }
            added[file.stem] = record
        except (ValueError, KeyError, TypeError, AttributeError):
            unreadable += 1
    return added, unreadable


def _rental_carryover(drive, archive, day, now):
    """전날 시작해 자정을 넘긴 수집만 가져온다. 실행 이력은 원래 날짜에 둔다."""
    prior = day - timedelta(days=1)
    path = archive / f"{prior}.json"
    records = {}
    if path.exists():
        previous, checked = decode_day(json.loads(path.read_bytes()), prior)
        records = {r["run"]: r for r in previous.runs if r["kind"] == "rental_history"}
        # main은 날짜순으로 게시한다. 방금 확인한 전날은 다시 내려받지 않는다.
        if checked == now and previous.rental_available:
            return rental_attempts(records.values(), day)
    # 단독 과거 날짜 재게시나 구버전 아카이브에도 자정 회차를 복원한다.
    extra, _ = _read_reports(drive, "rental_history", prior, records)
    records.update(extra)
    return rental_attempts(records.values(), day)


def publish_day(drive, archive, day, now):
    if day > now.date():
        raise ValueError("미래 날짜는 게시할 수 없습니다.")
    path = archive / f"{day}.json"
    runs = {}
    carry = []
    if path.exists():
        previous, _ = decode_day(json.loads(path.read_text(encoding="utf-8")), day)
        runs = {r["run"]: r for r in previous.runs}
        carry = previous.rental_carryover
    present = {}
    for region, slots in inventory_slots(day).items():
        names = drive.inventory(region, day)
        present[region] = [
            s.strftime("%H:%M")
            for s in due_inventory_times(slots, now)
            if s.strftime("%H%M.json.gz") in names
        ]
    unreadable = 0
    rental_available = True
    for kind in KINDS:
        try:
            # 일부 폴더만 복사된 경우도 이전에 확인한 대여이력 전체를 보존한다.
            until = time.monotonic() + 120 if kind == "rental_history" else None
            with time_limit(until):
                added, skipped = _read_reports(drive, kind, day, runs)
                if kind == "rental_history":
                    carry = _rental_carryover(drive, archive, day, now)
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            if kind != "rental_history":
                raise
            rental_available = False
            print(f"서울 대여이력 보고서 조회 미확인: {day}")
            continue
        runs.update(added)
        unreadable += skipped
    for record in runs.values():
        try:
            check_weather(drive, record, now)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            # 기상 조회 장애를 누락으로 표시하거나 재고 게시까지 중단하지 않는다.
            print(f"기상 파일 대조 미확인: {record['run']}")
    ordered = sorted(runs.values(), key=lambda r: r["started_at"], reverse=True)
    payload = {
        "version": 1,
        "date_kst": str(day),
        "checked_at": now.isoformat(),
        "present": present,
        "runs": [r for r in ordered if r["kind"] != "rental_history"],
        "rental_available": rental_available,
        "rental_carryover": carry,
        "rental_runs": [r for r in ordered if r["kind"] == "rental_history"],
        "unreadable": unreadable,
    }
    decode_day(payload, day)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat)
    args = parser.parse_args()
    now = datetime.now(KST)
    drive = Drive(os.environ["DRIVE_FOLDER_ID"])
    if not drive.folders("metadata", "runs"):
        raise ValueError("공유 Drive에서 수집 실행 이력 폴더를 확인할 수 없습니다.")
    args.archive.mkdir(parents=True, exist_ok=True)
    days = {now.date(), now.date() - timedelta(days=1)}
    if args.date:
        days.add(args.date)
    for day in sorted(days):
        publish_day(drive, args.archive, day, now)


if __name__ == "__main__":
    main()
