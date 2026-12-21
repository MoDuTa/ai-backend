"""날짜별 Pages 수집 현황의 공개 스키마와 인증 없는 조회."""

import json
import re
from datetime import date, datetime, timedelta
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from ai_backend.collection.audit import due_inventory_times, inventory_slots, timestamp
from ai_backend.collection.realtime import KINDS
from ai_backend.collection.sources import KST
from ai_backend.collection.status import CollectionDay, InventoryDay, rental_attempts

PAGES = "https://moduta.github.io/ai-backend/status"
RUN_ID = re.compile(r"[0-9]+-[0-9]+")
OUTCOMES = ("success", "failure", "cancelled", "skipped")


def public_run(record, kind, day, *, published=False):
    """화이트리스트만 복사한다. 실패 사유, URL, 파일 경로는 원본에만 보관한다."""
    started = timestamp(record["started_at"])
    run = record["run"]
    if started.date() != day or not RUN_ID.fullmatch(run) or kind not in KINDS:
        raise ValueError("실행 기록의 날짜 또는 ID가 일치하지 않습니다.")
    result = {"run": run, "kind": kind, "started_at": started.isoformat()}
    for key in ("scheduled_at", "finished_at"):
        if record.get(key):
            result[key] = timestamp(record[key]).isoformat()
    for key in ("collection", "upload", "inventory_audit"):
        if record.get(key) in OUTCOMES:
            result[key] = record[key]
    if record.get("event") in ("workflow_dispatch", "schedule"):
        result["event"] = record["event"]
    if record.get("scheduled_at_source") == "estimated_from_run_created_at":
        result["scheduled_at_source"] = "estimated_from_run_created_at"
    delay = record.get("start_delay_seconds")
    if type(delay) in (float, int) and abs(delay) < 10**10:
        result["start_delay_seconds"] = delay
    counts = record.get("collection_summary")
    if isinstance(counts, dict):
        summary = {}
        for key in ("written", "skipped", "failed"):
            n = counts.get(key)
            if key == "failed" and isinstance(n, list):
                n = len(n)
            if type(n) is int and n >= 0:
                summary[key] = n
        if kind in ("weather", "forecast") and counts.get("started_at"):
            # 작업 시작과 실제 수집 시작 사이에 발표 시각이 바뀔 수 있다.
            summary["started_at"] = timestamp(counts["started_at"]).isoformat()
            if type(counts.get("planned")) is int and counts["planned"] > 0:
                summary["planned"] = counts["planned"]
            digest = counts.get("grid_sha256")
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                summary["grid_sha256"] = digest
            check = record.get("weather_check")
            if published and "grid_sha256" in summary and isinstance(check, dict):
                keys = ("expected", "present", "unavailable")
                if (
                    all(type(check.get(k)) is int and check[k] >= 0 for k in keys)
                    and check["expected"] == summary.get("planned")
                    and check["present"] + check["unavailable"] <= check["expected"]
                ):
                    result["weather_check"] = {k: check[k] for k in keys}
        if kind == "rental_history":
            if counts.get("started_at"):
                summary["started_at"] = timestamp(counts["started_at"]).isoformat()
            for key in (
                "recent_files",
                "recent_rows",
                "backfill_files",
                "backfill_rows",
                "invalid_rows",
                "duplicate_rows",
                "return_conflicts",
                "total_changes",
                "quality_unavailable",
                "deferred",
            ):
                value = counts.get(key)
                if key in ("deferred", "quality_unavailable") and isinstance(value, list):
                    value = len(value)
                if type(value) is int and value >= 0:
                    summary[key] = value
        result["collection_summary"] = summary
    return result


def decode_day(payload, day):
    if payload["version"] != 1 or payload["date_kst"] != day.isoformat():
        raise ValueError("현황 파일의 날짜 또는 버전이 일치하지 않습니다.")
    as_of = timestamp(payload["checked_at"])
    if as_of.date() < day:
        raise ValueError("점검 시각이 조회일보다 이릅니다.")
    inventory = {}
    for region, slots in inventory_slots(day).items():
        due = {slot.strftime("%H:%M") for slot in due_inventory_times(slots, as_of)}
        # 기존 v1 파일에는 예약 전 3분 동안 조기 확보한 파일도 기록될 수 있다.
        started = {slot.strftime("%H:%M") for slot in slots.values() if slot <= as_of}
        found = payload["present"][region]
        if not isinstance(found, list) or not set(found).issubset(started):
            raise ValueError("재고 회차 형식이 올바르지 않습니다.")
        present = due.intersection(found)
        missing = tuple(sorted(due - present))
        inventory[region] = InventoryDay(len(due), missing, max(present, default=None))
    runs = [public_run(r, r["kind"], day, published=True) for r in payload["runs"]]
    # 구버전 화면은 알 수 없는 kind가 섞이면 날짜 전체를 읽지 못한다.
    runs.extend(
        public_run(r, "rental_history", day, published=True)
        for r in payload.get("rental_runs", [])
    )
    runs.sort(key=lambda r: r["started_at"], reverse=True)
    carry = [
        public_run(r, "rental_history", day - timedelta(days=1), published=True)
        for r in payload.get("rental_carryover", [])
    ]
    if len(rental_attempts(carry, day)) != len(carry) or len(
        {r["run"] for r in runs + carry}
    ) != len(runs) + len(carry):
        raise ValueError("자정을 넘긴 대여이력의 수집일 또는 실행 ID를 확인하세요.")
    source = "Drive 파일 대조"
    return CollectionDay(
        inventory,
        source,
        runs,
        payload["unreadable"],
        rental_carryover=carry,
        rental_available=payload.get("rental_available", True) is True,
    ), as_of


def read_public_day(day: date):
    if day > datetime.now(KST).date():
        raise ValueError("오늘 또는 이전 날짜를 선택해 주세요.")
    try:
        with urlopen(f"{PAGES}/{day}.json", timeout=12) as response:
            payload = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            raise ValueError(
                "이 날짜의 수집 현황이 아직 Pages에 게시되지 않았습니다."
            ) from exc
        raise ValueError(
            f"Pages 현황을 조회하지 못했습니다 (HTTP {exc.code})."
        ) from exc
    except (IncompleteRead, URLError, OSError) as exc:
        raise ValueError("Pages 연결에 실패했습니다. 잠시 후 새로고침하세요.") from exc
    except (UnicodeError, ValueError) as exc:
        raise ValueError("Pages의 현황 파일을 읽을 수 없습니다.") from exc
    try:
        return decode_day(payload, day)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("게시된 현황 파일의 형식을 확인해 주세요.") from exc
