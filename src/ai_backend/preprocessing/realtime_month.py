"""실시간 수집 원본 한 종류·한 달을 페이지별 수신 시각을 보존한 Parquet으로 변환한다."""

import argparse
import gzip
import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.collection.sources import KST, WEATHER

SOURCES = {
    "seoul/inventory",
    "daejeon/inventory",
    "seoul/hourly_inventory",
    "seoul/station_info",
    "daejeon/station_info",
} | {f"weather/{product}" for product in WEATHER}
STAMP = pa.timestamp("us", tz="Asia/Seoul")
BIKE_SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("region", pa.string()),
        ("source_station_id", pa.string()),
        ("station_no", pa.string()),
        ("station_name", pa.string()),
        ("collected_at", STAMP),
        ("observed_at", STAMP),
        ("bike_count", pa.int64()),
        ("rack_count", pa.int64()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
    ]
)
WEATHER_SCHEMA = pa.schema(
    [
        ("product", pa.string()),
        ("nx", pa.int32()),
        ("ny", pa.int32()),
        ("base_datetime", STAMP),
        ("forecast_datetime", STAMP),
        ("collected_at", STAMP),
        ("category", pa.string()),
        ("value", pa.string()),
    ]
)


def stamp(date, clock):
    return datetime.strptime(date + clock, "%Y%m%d%H%M").replace(tzinfo=KST)


def number(value, parse):
    return parse(value) if value not in (None, "") else None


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
                "category": row["category"],
                "value": str(row["fcstValue" if forecast else "obsrValue"]),
            }
    elif group == "seoul":
        hist = product == "hourly_inventory"
        for row in obj["getStationListHist" if hist else "rentBikeStatus"]["row"]:
            match = re.match(r"\s*0*([1-9][0-9]*)\s*\.", row["stationName"])
            yield {
                "source": "seoul_open_data",
                "region": group,
                "source_station_id": row["stationId"],
                "station_no": match[1] if match else None,
                "station_name": row["stationName"],
                "collected_at": received,
                "observed_at": stamp(row["stationDt"][:8], row["stationDt"][8:] + "00")
                if hist
                else None,
                "bike_count": int(row["parkingBikeTotCnt"]),
                "rack_count": number(row.get("rackTotCnt"), int),
                "latitude": number(row.get("stationLatitude"), float),
                "longitude": number(row.get("stationLongitude"), float),
            }
    elif "results" in obj:
        for row in obj["results"]:
            yield {
                "source": "tashu",
                "region": group,
                "source_station_id": row["id"],
                "station_no": row["id"],
                "station_name": row["name"],
                "collected_at": received,
                "observed_at": None,
                "bike_count": int(row["parking_count"]),
                "rack_count": None,
                "latitude": number(row.get("x_pos"), float),
                "longitude": number(row.get("y_pos"), float),
            }
    else:
        for row in obj["body"]["item"]:
            yield {
                "source": "national_bike",
                "region": group,
                "source_station_id": row["rntstnId"],
                "station_no": row["rntstnId"],
                "station_name": row["rntstnNm"],
                "collected_at": received,
                "observed_at": None,
                "bike_count": number(row.get("bcyclTpkctNocs"), int),
                "rack_count": None,
                "latitude": number(row.get("lat"), float),
                "longitude": number(row.get("lot"), float),
            }


def convert(root, source, month, output):
    if source not in SOURCES or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("지원하는 자료 종류와 YYYY-MM을 지정하세요")
    paths = sorted((root / source).glob(f"{month}-*/*.json.gz"))
    if source.startswith("weather/"):
        paths = sorted((root / source).glob(f"{month}-*/*/*.json.gz"))
    elif source.endswith("/station_info"):
        paths = sorted((root / source).glob(f"{month}-*.json.gz"))
    if not paths:
        raise ValueError(f"{source} {month} 원본이 없습니다")
    schema = WEATHER_SCHEMA if source.startswith("weather/") else BIKE_SCHEMA
    target = output / source / f"{month}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temp = Path(handle.name)
    count = 0
    try:
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for path in paths:
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    payload = json.load(stream)
                if payload["schema_version"] != 1:
                    raise ValueError(f"알 수 없는 수집 형식: {path}")
                for page in payload["pages"]:
                    table = pa.Table.from_pylist(
                        list(page_rows(source, page)), schema=schema
                    )
                    writer.write_table(table)
                    count += table.num_rows
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="MoDuTa-Realtime 폴더")
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path, rows = convert(args.root, args.source, args.month, args.output)
    print(f"{path} ({rows:,}행)")


if __name__ == "__main__":
    main()
