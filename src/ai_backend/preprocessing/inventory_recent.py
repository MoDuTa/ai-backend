"""서울 따릉이 최근 7일 재고 API 응답을 정각 실측 Parquet으로 정리합니다."""

import argparse
import gzip
import json
import re
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ai_backend.preprocessing.rental_10min import PROCESSING_ERRORS, publish

PAGE_NAME = re.compile(r"page_([0-9]+)\.json\.gz")
STATION_NUMBER = re.compile(r"\s*0*([1-9][0-9]*)\s*\.")
SCHEMA = pa.schema(
    [
        ("station_no", pa.string()),
        ("observed_at_kst", pa.timestamp("us")),
        ("stock_count", pa.int64()),
    ]
)


def read_page(path: Path, observed_at: datetime) -> dict[str, int]:
    """압축을 풀어 저장하지 않고 API 응답 한 페이지를 읽습니다."""
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
            response = json.load(stream)["getStationListHist"]
        if response["RESULT"]["CODE"] != "INFO-000":
            raise ValueError(f"API 오류 응답 {response['RESULT']['CODE']}")
        rows = response["row"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("재고 행이 없는 페이지입니다.")

        stocks = {}
        expected_time = observed_at.strftime("%Y%m%d%H")
        for row in rows:
            # stationId는 API 내부 ID입니다. 기존 학습셋 키는 대여소명 앞의 번호입니다.
            station = STATION_NUMBER.match(row["stationName"])
            stock = row["parkingBikeTotCnt"]
            if station is None or not re.fullmatch(r"[0-9]+", str(stock)):
                raise ValueError(f"대여소 번호나 재고값이 유효하지 않습니다. {row}")
            if str(row["stationDt"]) != expected_time:
                raise ValueError(f"폴더와 응답의 시각이 다릅니다. {row['stationDt']}")
            number = station[1]
            count = int(stock)
            if stocks.setdefault(number, count) != count:
                raise ValueError(f"대여소 {number}의 재고값이 서로 다릅니다.")
    except (OSError, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return stocks


def write_pages(pages: list[Path], output: Path) -> None:
    hours = total_rows = 0
    with pq.ParquetWriter(output, SCHEMA, compression="zstd") as writer:
        for folder, group in groupby(pages, key=lambda path: path.parent):
            clock = folder.name
            if not re.fullmatch(r"(?:[01][0-9]|2[0-3])00", clock):
                raise ValueError(f"정각 폴더 이름을 확인하세요. {folder}")
            observed_at = datetime.fromisoformat(f"{folder.parent.name}T{clock[:2]}:00")
            files = list(group)
            numbers = [PAGE_NAME.fullmatch(path.name) for path in files]
            if any(match is None for match in numbers):
                raise ValueError(f"페이지 파일명을 확인하세요. {folder}")
            page_numbers = [int(match[1]) for match in numbers if match is not None]
            if sorted(page_numbers) != list(range(1, len(files) + 1)):
                raise ValueError(
                    f"페이지 번호가 중복되었거나 중간에 비어 있습니다. {folder}"
                )

            stocks: dict[str, int] = {}
            for path in files:
                for number, count in read_page(path, observed_at).items():
                    if stocks.setdefault(number, count) != count:
                        raise ValueError(
                            f"{path}: 대여소 {number}의 재고값이 서로 다릅니다."
                        )
            writer.write_table(
                pa.Table.from_pydict(
                    {
                        "station_no": list(stocks),
                        "observed_at_kst": [observed_at] * len(stocks),
                        "stock_count": list(stocks.values()),
                    },
                    schema=SCHEMA,
                )
            )
            hours += 1
            total_rows += len(stocks)
            if hours % 24 == 0:
                print(f"{hours}시간 처리, {total_rows:,}행", flush=True)
    print(f"원본 {len(pages):,}개, {hours:,}시간, 재고 {total_rows:,}행", flush=True)


def write_inventory(source: Path, output: Path) -> None:
    """페이지 원본과 7일 CSV의 실제 관측만 대여소 번호·정각 기준으로 합칩니다."""
    pages = sorted(source.glob("*/*/page_*.json.gz"))
    exports = sorted(source.glob("seoul_bike_inventory_hourly_*.csv"))
    if not exports:
        if not pages:
            raise ValueError(f"시간대별 API 응답이나 CSV가 없습니다. {source}")
        write_pages(pages, output)
        return

    with TemporaryDirectory(prefix="recent-stock-") as temp, duckdb.connect() as conn:
        conn.execute("""
            CREATE TABLE observations (
                station_no VARCHAR NOT NULL CHECK (station_no <> ''),
                observed_at_kst TIMESTAMP NOT NULL,
                stock_count BIGINT NOT NULL CHECK (stock_count >= 0)
            )
        """)
        if pages:
            page_file = Path(temp) / "pages.parquet"
            write_pages(pages, page_file)
            conn.execute(
                "INSERT INTO observations SELECT * FROM read_parquet(?)",
                [str(page_file)],
            )
        for path in exports:
            # 서울시 내부 ID(ST-...)와 학습셋의 대여소 번호는 서로 다른 키입니다.
            conn.execute(
                r"""
                INSERT INTO observations
                SELECT regexp_extract(stationName, '^\s*0*([1-9][0-9]*)\s*\.', 1),
                       CASE WHEN regexp_full_match(stationDt, '[0-9]{10}')
                            THEN strptime(stationDt, '%Y%m%d%H') END,
                       CASE WHEN regexp_full_match(parkingBikeTotCnt, '[0-9]+')
                            THEN parkingBikeTotCnt::BIGINT END
                FROM read_csv(?, header=true, all_varchar=true)
                """,
                [str(path)],
            )
        conflict = conn.execute("""
            SELECT station_no, observed_at_kst FROM observations GROUP BY ALL
            HAVING min(stock_count) <> max(stock_count) LIMIT 1
        """).fetchone()
        if conflict:
            raise ValueError(
                f"대여소 {conflict[0]}의 {conflict[1]} 재고값이 서로 다릅니다."
            )
        conn.execute(
            """
            COPY (SELECT DISTINCT * FROM observations ORDER BY observed_at_kst, station_no)
            TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
            [str(output)],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="날짜별 원본 폴더를 포함하는 경로")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="기존 정제 파일 교체")
    args = parser.parse_args()
    try:
        with TemporaryDirectory(prefix="inventory-recent-") as temp:
            output = Path(temp) / "station_inventory_recent.parquet"
            write_inventory(args.input, output)
            csv_output = output.with_suffix(".csv")
            with csv_output.open("wb") as stream:
                stream.write(b"\xef\xbb\xbf")
                with pacsv.CSVWriter(stream, SCHEMA) as writer:
                    for batch in pq.ParquetFile(output).iter_batches():
                        writer.write_batch(batch)
            publish(
                [output, csv_output],
                args.output_dir,
                args.overwrite,
                lock_name=".inventory_recent.lock",
            )
    except (*PROCESSING_ERRORS, RuntimeError) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
