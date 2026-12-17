"""Read one KST day's synced collection reports without opening raw inventory files."""

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from ai_backend.collection.audit import due_inventory_times, inventory_slots, timestamp
from ai_backend.collection.realtime import KINDS
from ai_backend.collection.sources import KST


@dataclass(frozen=True)
class InventoryDay:
    expected: int
    missing: tuple[str, ...]
    last_slot: str | None


@dataclass
class CollectionDay:
    inventory: dict[str, InventoryDay]
    inventory_source: str
    runs: list[dict]
    unreadable: int
    rental_available: bool = True
    # 전날 시작한 실행은 당일 회차 집계에만 포함하고 실행 이력에는 복제하지 않는다.
    rental_carryover: list[dict] = field(default_factory=list)


def rental_attempts(records, day):
    attempts = []
    for record in records:
        if record["kind"] != "rental_history":
            continue
        summary = record.get("collection_summary") or {}
        if not isinstance(summary, dict):
            continue
        try:
            moment = timestamp(summary.get("started_at") or record["started_at"])
        except (ValueError, KeyError, TypeError):
            continue
        if moment.date() == day:
            attempts.append(record)
    return attempts


def _files(folder: Path):
    try:
        return [p for p in folder.iterdir() if p.is_file()]
    except FileNotFoundError:
        return []


def _reports(folder: Path, time_key: str):
    reports = []
    unreadable = 0
    for path in _files(folder):
        if path.suffix != ".json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            moment = timestamp(data[time_key])
        except (OSError, ValueError, KeyError, TypeError):
            unreadable += 1
            continue
        reports.append((moment, data))
    return sorted(reports, key=lambda row: row[0], reverse=True), unreadable


def read_collection_day(
    root: Path, day: date, now: datetime | None = None
) -> CollectionDay:
    now = (now or datetime.now(KST)).astimezone(KST)
    if day > now.date():
        raise ValueError("오늘 또는 이전 날짜를 선택해 주세요.")
    slots = inventory_slots(day)
    # Drive can expose different same-name folders with a numeric suffix.
    directories = list(root.iterdir()) if root.is_dir() else []
    inventory_dirs = {
        region: [
            path / "inventory"
            for path in directories
            if re.fullmatch(rf"{region}(?: \([0-9]+\))?", path.name)
            and (path / "inventory").is_dir()
        ]
        for region in slots
    }
    if not (root / "metadata").is_dir() and not any(inventory_dirs.values()):
        raise ValueError(
            "수집 폴더를 확인해 주세요. metadata 또는 지역별 inventory 폴더가 필요합니다."
        )

    inventory = {}
    unreadable = 0
    if day == now.date():
        source = "오늘 동기화된 파일"
        for region, expected in slots.items():
            # 라벨 07:10의 예약 시각은 07:13이다. 아직 도래하지 않은 회차는 제외한다.
            names = {
                path.name
                for folder in inventory_dirs[region]
                for path in _files(folder / str(day))
            }
            due = due_inventory_times(expected, now)
            present = [s for s in due if s.strftime("%H%M.json.gz") in names]
            missing = sorted(set(due) - set(present))
            inventory[region] = InventoryDay(
                len(due),
                tuple(s.strftime("%H:%M") for s in missing),
                present[-1].strftime("%H:%M") if present else None,
            )
    else:
        audits, unreadable = _reports(
            root / "metadata/inventory_coverage" / str(day), "checked_at"
        )
        source = "일일 점검 보고서 미확인"
        if audits:
            report = audits[0][1]
            if report.get("status") == "lookup_failed":
                source = "일일 점검의 Drive 조회 실패"
            elif report.get("status") == "checked" and report.get("date_kst") == str(
                day
            ):
                source = "일일 점검 결과"
                for region, expected in slots.items():
                    regions = report.get("regions")
                    stats = regions.get(region) if isinstance(regions, dict) else None
                    if not isinstance(stats, dict):
                        continue
                    times = [s.strftime("%H:%M") for s in expected.values()]
                    missing = stats.get("missing_slots_kst")
                    if not isinstance(missing, list) or not all(
                        isinstance(s, str) for s in missing
                    ):
                        continue
                    absent = set(missing)
                    if (
                        not absent.issubset(times)
                        or len(absent) != len(missing)
                        or stats.get("expected") != len(times)
                        or stats.get("present") != len(times) - len(absent)
                    ):
                        continue
                    present = [s for s in times if s not in absent]
                    inventory[region] = InventoryDay(
                        len(times),
                        tuple(sorted(absent)),
                        present[-1] if present else None,
                    )

    runs = []
    for kind in KINDS:
        records, skipped = _reports(
            root / "metadata/runs" / kind / str(day), "started_at"
        )
        unreadable += skipped
        runs.extend((moment, {**record, "kind": kind}) for moment, record in records)
    runs.sort(key=lambda row: row[0], reverse=True)
    previous = day - timedelta(days=1)
    prior, _ = _reports(
        root / "metadata/runs/rental_history" / str(previous), "started_at"
    )
    carry = rental_attempts(
        (
            {**r, "kind": "rental_history"}
            for moment, r in prior
            if moment.date() == previous
        ),
        day,
    )
    return CollectionDay(
        inventory,
        source,
        [record for _, record in runs],
        unreadable,
        rental_carryover=carry,
    )
