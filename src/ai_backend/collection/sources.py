"""공공 API의 인증, 페이지 경계 및 원본 응답 검증."""

import json
import os
import time
from concurrent.futures import Future
from contextlib import suppress
from contextvars import copy_context
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from socket import SHUT_RDWR
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from ai_backend.collection.time_limit import remaining_seconds, time_limit

KST = timezone(timedelta(hours=9))
SEOUL = "http://openapi.seoul.go.kr:8088"
NATIONAL = "https://apis.data.go.kr/B551982/pbdo_v3"
KMA = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0"

# 실황·초단기예보 106페이지를 3개 워커로 처리할 때 업로드 시간도 남긴다.
WEATHER_PAGE_SECONDS = 60
WEATHER_RETRY_DELAYS = (1, 2, 4, 8)


class SourceError(Exception):
    """URL에 포함된 인증 정보는 오류 로그에 쓰지 않는다."""


class MissingApiKey(SourceError):
    """네트워크 요청 전에 발견한 설정 누락이다."""


class RetryDeadlineExceeded(TimeoutError):
    """다음 HTTP 재시도까지 기다리면 회차 마감을 넘긴다."""


def _read_json(opener, url, timeout):
    """제한이 있으면 연결부터 본문 해석까지 같은 마감 시각을 적용한다."""
    if remaining_seconds() is None:
        with opener(url, timeout=timeout) as response:
            return json.load(response)

    # urlopen의 timeout은 개별 I/O에만 적용된다. 조금씩 계속 오는 응답도
    # 수집 워커와 보고서 작성을 붙잡지 않도록 HTTP 읽기만 분리한다.
    result = Future()
    response = None

    def read():
        nonlocal response
        try:
            remaining_seconds()
            with opener(url, timeout=timeout) as response:
                remaining_seconds()
                body = json.load(response)
        except BaseException as error:  # noqa: BLE001 - 호출 스레드에서 원래 예외를 다시 발생시킨다.
            result.set_exception(error)
        else:
            result.set_result(body)

    # 풀의 종료 대기에 포함되지 않으며 파일 저장은 호출자만 수행한다.
    Thread(target=copy_context().run, args=(read,), daemon=True).start()
    try:
        body = result.result(timeout=remaining_seconds())
        remaining_seconds()  # 마감과 응답 완료가 겹친 경우도 저장하지 않는다.
        return body
    except TimeoutError:
        # 다른 스레드에서 close()하면 읽기 잠금을 기다릴 수 있다.
        # urllib 소켓이 열려 있으면 수신을 깨우고 close는 위의 with에 맡긴다.
        with suppress(AttributeError, OSError):
            response.fp.raw._sock.shutdown(SHUT_RDWR)
        raise


def fetch(url, open_url=None, *, deadline=None, weather=False):
    # HTTP 연결 실패와 기상청의 일시적인 NO_DATA가 번갈아 와도 한도를 공유한다.
    delays = WEATHER_RETRY_DELAYS if weather else (1, 2)
    for attempt in range(len(delays) + 1):
        timeout = min(15, remaining_seconds() or 15)
        if deadline is not None:
            remaining = (deadline - datetime.now(KST)).total_seconds()
            if remaining <= 0:
                raise SourceError("재고 수집 회차 종료")
            timeout = min(timeout, remaining)
        try:
            body = _read_json(open_url or urlopen, url, timeout)
            received = datetime.now(KST)
            if deadline is not None and received >= deadline:
                raise SourceError("재고 수집 중 다음 회차 진입")
            if weather and _weather_code(body) == "03":
                reason = "기상청 응답 오류 03"
            else:
                return {"collected_at": received.isoformat(), "response": body}
        except HTTPError as error:
            reason = f"HTTP {error.code}"
            if error.code != 429 and error.code < 500:
                break
        except (IncompleteRead, URLError, TimeoutError, OSError, ValueError) as error:
            reason = type(error).__name__
        if attempt < len(delays):
            delay = delays[attempt]
            left = remaining_seconds()
            if left is not None and left <= delay:
                raise RetryDeadlineExceeded("수집 재시도 시간 부족")
            time.sleep(delay)
    raise SourceError(reason)


def api_key(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingApiKey(f"{name} 설정이 필요합니다")
    return unquote(value)


def seoul_pages(hour=None, *, deadline=None):
    """서울 응답의 list_total_count는 해당 페이지 행 수일 수 있다."""
    service, envelope = (
        ("bikeListHist", "getStationListHist")
        if hour
        else ("bikeList", "rentBikeStatus")
    )
    key = quote(api_key("SEOUL_API_KEY"), safe="")
    start = 1
    seen = set()
    pages = []
    while True:
        url = f"{SEOUL}/{key}/json/{service}/{start}/{start + 999}/"
        url += hour or ""
        page = fetch(url, deadline=deadline) if deadline else fetch(url)
        obj = page["response"]
        data = obj.get(envelope, obj)
        code = data.get("RESULT", {}).get("CODE")
        if code == "INFO-200" and pages:
            return pages
        if code != "INFO-000" or not data.get("row"):
            raise SourceError(f"{service}: {code or '응답 구조 오류'}")
        for row in data["row"]:
            station = row["stationId"]
            if not station or station in seen or (hour and row["stationDt"] != hour):
                raise SourceError(f"{service}: 대여소 중복 또는 시각 불일치")
            if int(row["parkingBikeTotCnt"]) < 0:
                raise SourceError(f"{service}: 음수 재고")
            seen.add(station)
        pages.append(page)
        if len(data["row"]) < 1000:
            return pages
        start += 1000


TASHU = "https://bikeapp.tashu.or.kr:50041/v1/openapi/station"


class NoRedirect(HTTPRedirectHandler):
    """api-token을 다른 URL로 자동 전달하지 않는다."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def tashu_pages(*, deadline=None):
    url = TASHU
    seen_urls = set()
    seen_stations = set()
    pages = []
    total = None
    opener = build_opener(NoRedirect())
    while url:
        if (
            urlsplit(url)._replace(query="", fragment="").geturl().rstrip("/") != TASHU
            or url in seen_urls
        ):
            raise SourceError("타슈의 다음 페이지 URL이 유효하지 않습니다")
        seen_urls.add(url)
        request = Request(url, headers={"api-token": api_key("TASHU_API_KEY")})
        page = (
            fetch(request, opener.open, deadline=deadline)
            if deadline
            else fetch(request, opener.open)
        )
        obj = page["response"]
        if total is None:
            total = int(obj["count"])
        if int(obj["count"]) != total or not obj["results"]:
            raise SourceError("타슈 전체 건수 변경 또는 빈 페이지")
        for row in obj["results"]:
            if (
                not row["id"]
                or row["id"] in seen_stations
                or int(row["parking_count"]) < 0
            ):
                raise SourceError("타슈 대여소 중복 또는 잘못된 재고")
            seen_stations.add(row["id"])
        pages.append(page)
        url = urljoin(url, obj["next"]) if obj.get("next") else None
    if len(seen_stations) != total:
        raise SourceError("타슈 API 전체 건수 불일치")
    return pages


def daejeon_stations():
    operation = "inf_101_00010001_v3"
    params = {
        "serviceKey": api_key("DATA_GO_KR_API_KEY"),
        "type": "JSON",
        "lcgvmnInstCd": "3000000000",
        "numOfRows": 1000,
    }
    pages = []
    seen = set()
    total = None
    while True:
        page_no = len(pages) + 1
        page = fetch(
            f"{NATIONAL}/{operation}?" + urlencode(params | {"pageNo": page_no})
        )
        obj = page["response"]
        if obj.get("header", {}).get("resultCode") != "K0":
            raise SourceError("전국 공영자전거 API 응답 오류")
        body = obj["body"]
        if total is None:
            total = int(body["totalCount"])
        if (
            not body["item"]
            or int(body["totalCount"]) != total
            or int(body["pageNo"]) != page_no
        ):
            raise SourceError("대전 API 페이지 누락 또는 전체 건수 변경")
        for row in body["item"]:
            station = row["rntstnId"]
            if row["lcgvmnInstCd"] != "3000000000" or not station or station in seen:
                raise SourceError("대전 API 대여소 중복 또는 지역 불일치")
            seen.add(station)
        pages.append(page)
        if len(seen) == total:
            return pages
        if len(seen) > total:
            raise SourceError("대전 API 전체 건수 불일치")


WEATHER = {
    "observation": "getUltraSrtNcst",
    "ultra_short_forecast": "getUltraSrtFcst",
    "short_forecast": "getVilageFcst",
}


def _weather_code(payload):
    return payload.get("response", {}).get("header", {}).get("resultCode")


def weather_pages(product, base, nx, ny):
    params = {
        "serviceKey": api_key("DATA_GO_KR_API_KEY"),
        "dataType": "JSON",
        "nx": nx,
        "ny": ny,
        "base_date": base.strftime("%Y%m%d"),
        "base_time": base.strftime("%H%M"),
        "numOfRows": 1000,
    }
    pages = []
    seen = set()
    total = None
    while True:
        page_no = len(pages) + 1
        url = f"{KMA}/{WEATHER[product]}?" + urlencode(params | {"pageNo": page_no})
        # 이전 페이지는 그대로 두고 현재 격자·발표 시각의 같은 페이지만 재시도한다.
        with time_limit(time.monotonic() + WEATHER_PAGE_SECONDS):
            page = fetch(url, weather=True)
        code = _weather_code(page["response"])
        if code != "00":
            raise SourceError(f"기상청 응답 오류 {code}")
        body = page["response"]["response"]["body"]
        if total is None:
            total = int(body["totalCount"])
        if (
            not body["items"]["item"]
            or int(body["totalCount"]) != total
            or int(body["pageNo"]) != page_no
        ):
            raise SourceError("기상청 API 페이지 누락 또는 전체 건수 변경")
        for row in body["items"]["item"]:
            if (row["baseDate"], row["baseTime"], int(row["nx"]), int(row["ny"])) != (
                params["base_date"],
                params["base_time"],
                nx,
                ny,
            ):
                raise SourceError("기상청 응답 격자 또는 발표 시각 불일치")
            target = (row["category"], row.get("fcstDate"), row.get("fcstTime"))
            if target in seen:
                raise SourceError("기상청 중복 예보 항목")
            seen.add(target)
        pages.append(page)
        if len(seen) == total:
            return pages
        if len(seen) > total:
            raise SourceError("기상청 전체 건수 불일치")
