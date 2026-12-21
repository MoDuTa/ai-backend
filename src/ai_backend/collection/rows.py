"""원본 수집 검증과 월별 Parquet 변환에서 함께 사용하는 행 변환 규칙."""

import re
from datetime import datetime, timedelta

from ai_backend.collection.sources import KST


def timestamp(value):
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError("시간대가 있는 시각을 지정하세요")
    return moment.astimezone(KST)


def stamp(date, clock):
    return datetime.strptime(date + clock, "%Y%m%d%H%M").replace(tzinfo=KST)


def text_field(row, key):
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: 문자열 필요")
    return value


def number(row, key, parse, *, optional=True):
    value = row.get(key) if optional else row[key]
    if optional and value in (None, ""):
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"{key}: 숫자 필요")
    try:
        result = parse(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{key}: 숫자 변환 실패") from None
    if parse is int and (
        not -(2**63) <= result < 2**63 or isinstance(value, float) and result != value
    ):
        raise ValueError(f"{key}: int64 범위의 정수 필요")
    return result


def weather_value(row, key):
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{key}: 기상 요소 값 필요")
    return str(value)


def page_rows(source, page):
    group, product = source.split("/")
    received = datetime.fromisoformat(page["collected_at"])
    obj = page["response"]
    if group == "weather":
        for row in obj["response"]["body"]["items"]["item"]:
            forecast = product != "observation"
            yield {
                "product": product,
                "nx": int(row["nx"]),
                "ny": int(row["ny"]),
                "base_datetime": stamp(row["baseDate"], row["baseTime"]),
                "forecast_datetime": stamp(row["fcstDate"], row["fcstTime"])
                if forecast
                else None,
                "collected_at": received,
                "category": text_field(row, "category"),
                "value": weather_value(row, "fcstValue" if forecast else "obsrValue"),
            }
    elif source == "seoul/rental_history":
        for row in obj["rows"]:
            yield {**row, "collected_at": received}
    elif group == "seoul":
        hist = product == "hourly_inventory"
        for row in obj["getStationListHist" if hist else "rentBikeStatus"]["row"]:
            name = text_field(row, "stationName")
            match = re.match(r"\s*0*([1-9][0-9]*)\s*\.", name)
            yield {
                "source": "seoul_open_data",
                "region": group,
                "source_station_id": text_field(row, "stationId"),
                "station_no": match[1] if match else None,
                "station_name": name,
                "collected_at": received,
                "observed_at": stamp(row["stationDt"][:8], row["stationDt"][8:] + "00")
                if hist
                else None,
                "bike_count": number(row, "parkingBikeTotCnt", int, optional=False),
                "rack_count": number(row, "rackTotCnt", int),
                "latitude": number(row, "stationLatitude", float),
                "longitude": number(row, "stationLongitude", float),
            }
    elif "results" in obj:
        for row in obj["results"]:
            yield {
                "source": "tashu",
                "region": group,
                "source_station_id": text_field(row, "id"),
                "station_no": text_field(row, "id"),
                "station_name": text_field(row, "name"),
                "collected_at": received,
                "observed_at": None,
                "bike_count": number(row, "parking_count", int, optional=False),
                "rack_count": None,
                "latitude": number(row, "x_pos", float),
                "longitude": number(row, "y_pos", float),
            }
    else:
        for row in obj["body"]["item"]:
            yield {
                "source": "national_bike",
                "region": group,
                "source_station_id": text_field(row, "rntstnId"),
                "station_no": text_field(row, "rntstnId"),
                "station_name": text_field(row, "rntstnNm"),
                "collected_at": received,
                "observed_at": None,
                "bike_count": number(row, "bcyclTpkctNocs", int),
                "rack_count": None,
                "latitude": number(row, "lat", float),
                "longitude": number(row, "lot", float),
            }


def rental_snapshot_rows(data, hour, path):
    """대여 시간대별 거래를 검증한다. 마지막 행 이후 고유 거래 수까지 대조한다."""
    if data["schema_version"] != 1 or not data["pages"]:
        raise ValueError(f"지원하지 않는 대여이력 스냅샷: {path}")
    total = data["pages"][0]["response"]["total"]
    seen = set()
    for page in data["pages"]:
        obj = page["response"]
        if (
            type(obj["total"]) is not int
            or obj["total"] != total
            or timestamp(obj["rental_hour"]) != hour
            or not isinstance(obj["rows"], list)
        ):
            raise ValueError(f"대여 시각 또는 페이지 총건수 불일치: {path}")
        for row in page_rows("seoul/rental_history", page):
            rented = timestamp(row["rent_at"])
            returned = timestamp(row["return_at"]) if row["return_at"] else None
            received = row["collected_at"]
            first_rent = (
                timestamp(row.pop("rent_first_seen_at"))
                if "rent_first_seen_at" in row
                else received
            )
            key = row["bike_id"], rented, row["rent_station_no"]
            if (
                key in seen
                or not key[0]
                or not key[2]
                or not hour <= rented < hour + timedelta(hours=1)
                or received.tzinfo is None
                or not rented <= first_rent <= received
                or bool(returned) != bool(row["return_station_no"])
                or (returned and not rented <= returned <= received)
            ):
                raise ValueError(f"대여이력 중복 또는 값 오류: {path}")
            seen.add(key)
            yield key, {**row, "rent_at": rented, "return_at": returned}, first_rent
    if len(seen) != total:
        raise ValueError(f"대여이력 페이지 누락: {path}")
