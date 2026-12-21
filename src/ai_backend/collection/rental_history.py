"""서울 대여일·시간별 대여이력. 수집 전에 학습과 지연 분석에 필요한 열만 남긴다."""

import math
import re
from collections import Counter
from datetime import datetime, timedelta
from functools import partial
from urllib.parse import quote
from urllib.request import build_opener

from ai_backend.collection.rows import number, text_field
from ai_backend.collection.sources import (
    KST,
    SEOUL,
    NoRedirect,
    SourceError,
    api_key,
    fetch,
)

PAGE_SIZE = 1000


def rental_tasks(now):
    """매 회차 세 시간대를 다시 읽고, 04시 이후 전날 보정본은 없는 시간만 채운다."""
    slot = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
    root = f"seoul/rental_history/{slot:%Y-%m-%d}"
    for offset in range(3):
        hour = slot.replace(minute=0) - timedelta(hours=offset)
        yield (
            f"{root}/{slot:%H%M}/{hour:%Y%m%d_%H}.json.gz",
            partial(rental_pages, hour),
        )
    if slot.hour >= 4:
        yesterday = slot.replace(hour=0, minute=0) - timedelta(days=1)
        for offset in range(24):
            hour = yesterday + timedelta(hours=offset)
            yield (
                f"{root}/backfill/{hour:%Y%m%d_%H}.json.gz",
                partial(rental_pages, hour),
            )


def station_no(value):
    station = str(value).strip().lstrip("0")
    if not station or not station.isascii() or not station.isdecimal():
        raise ValueError("잘못된 대여소 번호")
    return station


def event_time(value):
    return datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)


class NoValidTrips(SourceError):
    def __init__(self, quality):
        super().__init__("대여이력 전체 행 검증 실패")
        self.quality = quality


def _trip(row, hour, received):
    # 사유 코드는 고정한다. 원본 값이나 예외 문구는 보고서에 쓰지 않는다.
    reason = "bike_id"
    try:
        bike = text_field(row, "BIKE_ID").strip()
        reason = "rent_station"
        station = station_no(row["RENT_ID"])
        reason = "rent_time"
        rented = event_time(text_field(row, "RENT_DT"))
        if rented.replace(minute=0, second=0) != hour or rented > received:
            raise ValueError
        reason = "return_time"
        returned = event_time(row["RTN_DT"]) if row.get("RTN_DT") else None
        if returned and not rented <= returned <= received:
            raise ValueError
        reason = "return_station"
        destination = station_no(row["RTN_ID"]) if row.get("RTN_ID") else None
        reason = "return_pair"
        if (returned is None) != (destination is None):
            raise ValueError
        reason = "use_minutes"
        minutes = number(row, "USE_MIN", int)
        if minutes is not None and minutes < 0:
            raise ValueError
        reason = "use_distance"
        distance = number(row, "USE_DST", float)
        if distance is not None and (not math.isfinite(distance) or distance < 0):
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
        raise ValueError(reason) from None
    return {
        "bike_id": bike,
        "rent_station_no": station,
        "rent_at": rented.isoformat(),
        "return_station_no": destination,
        "return_at": returned.isoformat() if returned else None,
        "use_minutes": minutes,
        "use_distance": distance,
    }


def _page_data(page, first):
    data = page["response"].get("rentData", page["response"])
    code = data.get("RESULT", {}).get("CODE")
    if code == "INFO-200" and data.get("row") in (None, []):
        if first:
            if number(data, "list_total_count", int) not in (None, 0):
                raise SourceError("대여이력 빈 응답과 총건수 불일치")
            return 0, []
        # 뒤 페이지의 빈 응답만으로는 총건수가 줄었는지 알 수 없다.
        return None, []
    if code != "INFO-000":
        if not isinstance(code, str) or not re.fullmatch(
            r"(?:INFO|ERROR)-[0-9]{3}", code
        ):
            raise SourceError("tbCycleRentData 응답 코드 오류")
        raise SourceError(f"tbCycleRentData 응답 오류 {code}")
    return number(data, "list_total_count", int, optional=False), data["row"]


def _read_page(hour, token, opener, offset, previous_received):
    start = offset + 1
    url = f"{SEOUL}/{token}/json/tbCycleRentData/{start}/{start + PAGE_SIZE - 1}/{hour:%Y-%m-%d/%H}"
    page = fetch(url, opener.open)
    received = datetime.fromisoformat(page["collected_at"])
    if received.tzinfo is None:
        raise SourceError("대여이력 수신 시각 오류")
    if previous_received is not None and received < previous_received:
        raise SourceError("대여이력 페이지 수신 시각 역전")
    count, rows = _page_data(page, offset == 0)
    if count is not None and (
        count < 0
        or not isinstance(rows, list)
        or len(rows) != min(PAGE_SIZE, max(0, count - offset))
    ):
        raise SourceError("대여이력 페이지 누락 또는 행 수 불일치")
    return received, count, rows


def _merge_trip(trips, key, trip, page, conflicts):
    if key not in trips:
        trips[key] = (trip, page)
        return
    old, first_page = trips[key]
    if not trip["return_at"] or key in conflicts:
        return
    if not old["return_at"]:
        # 반납을 확인한 페이지에 거래를 넣되 대여를 처음 본 시각은 유지한다.
        trip["rent_first_seen_at"] = first_page["collected_at"]
        trips[key] = (trip, page)
    elif (old["return_at"], old["return_station_no"]) != (
        trip["return_at"],
        trip["return_station_no"],
    ):
        # 서로 다른 반납을 확정하지 않는다. 다른 회차에서 다시 확인할 수 있다.
        conflicts.add(key)
        old.update(
            return_at=None, return_station_no=None, use_minutes=None, use_distance=None
        )


def rental_pages(hour):
    """한 대여 시간대의 유효 거래를 수신 페이지별로 묶고 제외 건수를 기록한다."""
    # 서울 재고와 같은 고정 주소를 사용하고 인증키를 다른 주소로 전달하지 않는다.
    opener = build_opener(NoRedirect())
    token = quote(api_key("SEOUL_API_KEY"), safe="")
    pages = []
    trips = {}
    conflicts = set()
    rejected = Counter()
    raw_count = 0
    changes = 0
    cross_page_duplicates = 0
    previous_received = None
    while True:
        # 중복·오류를 걸러낸 뒤에도 다음 페이지의 시작 번호는 원본 기준이다.
        received, count, rows = _read_page(
            hour, token, opener, raw_count, previous_received
        )
        if count is None:
            # 첫 페이지를 한 번만 재확인한다. 확인용 행을 합치면 최초 수신 시각과
            # 중복 건수가 바뀌므로 총건수만 사용하고 이전 거래는 그대로 둔다.
            received, count, _ = _read_page(hour, token, opener, 0, received)
            if count > raw_count:
                raise SourceError("대여이력 페이지 누락 (INFO-200)")
        previous_received = received
        if pages:
            changes += int(count != pages[-1]["response"]["reported_total"])
        else:
            # 계속 증가하는 최신 시간대는 첫 응답의 마지막 페이지까지만 읽는다.
            # 같은 마지막 페이지에 새로 붙은 행은 함께 보관한다.
            initial_total = count
        snapshot = {
            "collected_at": received.isoformat(),
            "response": {
                "rental_hour": hour.isoformat(),
                "reported_total": count,
                "raw_rows": len(rows),
                "rows": [],
            },
        }
        pages.append(snapshot)
        page_keys = set()
        for row in rows:
            try:
                trip = _trip(row, hour, received)
            except ValueError as error:
                rejected[str(error)] += 1
                continue
            key = trip["bike_id"], trip["rent_at"], trip["rent_station_no"]
            # 이전 페이지에도 있던 거래는 이번 페이지에서 처음 나타날 때만 센다.
            # 반납 정보가 갱신되어 저장 페이지가 바뀌어도 같은 기준으로 판정한다.
            if key in trips and key not in page_keys:
                cross_page_duplicates += 1
            page_keys.add(key)
            _merge_trip(trips, key, trip, snapshot, conflicts)
        raw_count += len(rows)
        if raw_count >= min(initial_total, count):
            break

    quality = {
        "raw_rows": raw_count,
        "invalid_rows": rejected.total(),
        "rejected_by_reason": dict(rejected),
        "duplicate_rows": raw_count - rejected.total() - len(trips),
        "cross_page_duplicates": cross_page_duplicates,
        "return_conflicts": len(conflicts),
        "total_changes": changes,
    }
    if raw_count and not trips:
        raise NoValidTrips(quality)
    pages[0]["response"]["quality"] = quality
    for trip, snapshot in trips.values():
        snapshot["response"]["rows"].append(trip)
    for snapshot in pages:
        # 월별 변환기의 total은 저장한 고유 거래 수다. 원천 총건수는 별도로 남긴다.
        snapshot["response"]["total"] = len(trips)
    return pages
