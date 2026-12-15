"""Drive 원본은 내려받지 않고 파일 이름과 실행 보고서로 공개 현황을 만든다."""

import argparse
import json
import os
import subprocess
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.collection.audit import due_inventory_times, inventory_slots
from ai_backend.collection.public_status import RUN_ID, decode_day, public_run
from ai_backend.collection.realtime import KINDS
from ai_backend.collection.sources import KST
from ai_backend.collection.time_limit import remaining_seconds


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


def publish_day(drive, archive, day, now):
    if day > now.date():
        raise ValueError("미래 날짜는 게시할 수 없습니다.")
    path = archive / f"{day}.json"
    runs = {}
    if path.exists():
        previous, _ = decode_day(json.loads(path.read_text(encoding="utf-8")), day)
        runs = {r["run"]: r for r in previous.runs}
    present = {}
    for region, slots in inventory_slots(day).items():
        names = drive.inventory(region, day)
        present[region] = [
            s.strftime("%H:%M")
            for s in due_inventory_times(slots, now)
            if s.strftime("%H%M.json.gz") in names
        ]
    unreadable = 0
    for kind in KINDS:
        known = {k for k, r in runs.items() if r["kind"] == kind}
        for file in drive.reports(kind, day, known):
            try:
                if not RUN_ID.fullmatch(file.stem):
                    raise ValueError("잘못된 파일명")
                record = public_run(
                    json.loads(file.read_text(encoding="utf-8")), kind, day
                )
                if record["run"] != file.stem:
                    raise ValueError("실행 ID 불일치")
                runs[file.stem] = record
            except (ValueError, KeyError, TypeError):
                unreadable += 1
    payload = {
        "version": 1,
        "date_kst": str(day),
        "checked_at": now.isoformat(),
        "present": present,
        "runs": sorted(runs.values(), key=lambda r: r["started_at"], reverse=True),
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
