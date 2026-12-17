"""서울 대여일·시간별 대여이력. 수집 전에 학습과 지연 분석에 필요한 열만 남긴다."""

import math
import os
from datetime import datetime, timedelta
from functools import partial
from urllib.parse import quote
from urllib.request import build_opener

from ai_backend.collection.rows import number, text_field
from ai_backend.collection.sources import KST, NoRedirect, SourceError, api_key, fetch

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


def _trip(row, hour, received):
    rented = event_time(text_field(row, "RENT_DT"))
    if rented.replace(minute=0, second=0) != hour or rented > received:
        raise ValueError("대여 시각 불일치")
    # 빈 반납 필드는 미확정으로 보존한다. 0분 이용도 정상 운행일 수 있다.
    returned = event_time(row["RTN_DT"]) if row.get("RTN_DT") else None
    destination = station_no(row["RTN_ID"]) if row.get("RTN_ID") else None
    if (returned is None) != (destination is None) or (
        returned and not rented <= returned <= received
    ):
        raise ValueError("반납 정보 불일치")
    minutes = number(row, "USE_MIN", int)
    distance = number(row, "USE_DST", float)
    if (minutes is not None and minutes < 0) or (
        distance is not None and (not math.isfinite(distance) or distance < 0)
    ):
        raise ValueError("이용 시간 또는 거리 오류")
    return {
        "bike_id": text_field(row, "BIKE_ID").strip(),
        "rent_station_no": station_no(row["RENT_ID"]),
        "rent_at": rented.isoformat(),
        "return_station_no": destination,
        "return_at": returned.isoformat() if returned else None,
        "use_minutes": minutes,
        "use_distance": distance,
    }


def rental_pages(hour):
    """한 대여 시간대의 일관된 전체 페이지를 반환한다. 페이지 번호는 거래 키가 아니다."""
    # 재고 API의 HTTP 주소를 재사용하지 않는다. 호스트와 프로토콜은 고정한다.
    port = os.getenv("SEOUL_RENTAL_HTTPS_PORT", "").strip()
    if not (
        1 <= len(port) <= 5
        and port.isascii()
        and port.isdecimal()
        and 1 <= int(port) <= 65535
    ):
        raise SourceError("서울시에서 확인한 SEOUL_RENTAL_HTTPS_PORT 설정이 필요합니다")
    base = f"https://openapi.seoul.go.kr:{int(port)}"
    opener = build_opener(NoRedirect())
    token = quote(api_key("SEOUL_API_KEY"), safe="")
    pages = []
    seen = set()
    total = None
    while True:
        start = len(seen) + 1
        url = f"{base}/{token}/json/tbCycleRentData/{start}/{start + PAGE_SIZE - 1}/{hour:%Y-%m-%d/%H}"
        page = fetch(url, opener.open)
        received = datetime.fromisoformat(page["collected_at"])
        data = page["response"].get("rentData", page["response"])
        code = data.get("RESULT", {}).get("CODE")
        if code == "INFO-200" and not pages and not data.get("row"):
            count, rows = 0, []
        elif code == "INFO-000":
            count = number(data, "list_total_count", int, optional=False)
            rows = data["row"]
        else:
            raise SourceError("tbCycleRentData 응답 오류 " + str(code))
        if total is None:
            total = count
        if (
            count != total
            or not isinstance(rows, list)
            or len(rows) != min(PAGE_SIZE, total - len(seen))
        ):
            raise SourceError("대여이력 페이지 누락 또는 전체 건수 변경")
        clean = []
        for index, row in enumerate(rows, start):
            try:
                trip = _trip(row, hour, received)
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
                raise SourceError(
                    f"대여이력 {index}번째 행의 필수 값 또는 시각 오류"
                ) from None
            key = trip["bike_id"], trip["rent_at"], trip["rent_station_no"]
            if key in seen:
                raise SourceError("대여이력 페이지 내 또는 페이지 간 거래 중복")
            seen.add(key)
            clean.append(trip)
        # 원래 응답의 성별·생년·사용자 구분 등은 파일, 보고서, 로그에 남기지 않는다.
        pages.append(
            {
                "collected_at": received.isoformat(),
                "response": {
                    "rental_hour": hour.isoformat(),
                    "total": total,
                    "rows": clean,
                },
            }
        )
        if len(seen) == total:
            return pages
