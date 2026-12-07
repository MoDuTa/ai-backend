"""서울 따릉이 정각 실측 재고를 대여소별 월간 Parquet으로 변환합니다."""

import argparse
import csv
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.preprocessing.rental_10min import (
    PROCESSING_ERRORS,
    csv_streams,
    input_files,
    publish,
    report_failure,
)

SOURCE_COLUMNS = ["일시", "대여소번호", "대여소명", "시간대", "거치대수량"]
VALUE_COLUMNS = ["일시", "대여소번호", "시간대", "거치대수량"]


def read_inventory(stream: BinaryIO, chunk_size: int):
    """헤더가 있는 CSV와 헤더 없이 데이터부터 나오는 2023년 CSV를 구분합니다."""
    first_line = stream.readline()
    if not first_line:
        raise ValueError("CSV가 비어 있습니다.")
    try:
        decoded = first_line.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        decoded = first_line.decode("cp949", errors="replace")
        encoding = "cp949"

    fields = ["".join(value.split()) for value in next(csv.reader([decoded]))]
    if all(fields.count(name) == 1 for name in VALUE_COLUMNS):
        names, header = fields, 0
    elif len(fields) == len(SOURCE_COLUMNS) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", fields[0]
    ):
        names, header = SOURCE_COLUMNS, None
    else:
        raise ValueError(
            "재고 CSV의 헤더 또는 날짜·대여소·시간·재고 열을 확인할 수 없습니다."
        )

    stream.seek(0)
    # 대여소명에 깨진 문자가 있어도 집계에 필요한 네 열은 별도로 검증합니다.
    with pd.read_csv(
        stream,
        header=header,
        names=names,
        usecols=VALUE_COLUMNS,
        dtype="string",
        encoding=encoding,
        encoding_errors="replace",
        chunksize=chunk_size,
    ) as reader:
        yield from reader


def normalize_inventory(chunk: pd.DataFrame) -> pd.DataFrame:
    """유효한 재고 행의 대여소 번호를 통일하고 날짜·시간대를 KST 시각으로 합칩니다."""
    station = chunk["대여소번호"].str.strip().str.lstrip("0")
    service_date = pd.to_datetime(
        chunk["일시"].str.strip(), format="%Y-%m-%d", errors="coerce"
    )
    raw_hour = chunk["시간대"].str.strip()
    hour = pd.to_numeric(raw_hour.str.extract(r"^(\d{1,2})(?::00(?::00)?)?$")[0])
    raw_stock = chunk["거치대수량"].str.strip()
    stock = pd.to_numeric(raw_stock.where(raw_stock.str.fullmatch(r"[0-9]+", na=False)))
    valid = (
        station.str.fullmatch(r"[1-9][0-9]*", na=False)
        & service_date.notna()
        & hour.between(0, 23).fillna(False)
        & stock.notna()
    )
    # 원본의 재고 0대도 유효합니다. 원본에 없는 대여소·시각은 따로 채우지 않습니다.
    return pd.DataFrame(
        {
            "station_no": station[valid],
            "observed_at_kst": service_date[valid]
            + pd.to_timedelta(hour[valid].astype(int), unit="h"),
            "stock_count": stock[valid].astype("int64"),
        }
    )


def stage_inventory(
    paths: list[Path], work_dir: Path, year: int, chunk_size: int
) -> set[str]:
    months = set()
    for path in paths:
        with TemporaryDirectory(dir=work_dir, prefix="source-") as temp:
            # Drive의 ZIP에서 여러 위치를 반복해서 읽는 대신 로컬에 먼저 순차 복사합니다.
            local_source = Path(temp) / path.name
            with (
                report_failure(f"원본 로컬 복사 [{path}]"),
                path.open("rb") as source,
                local_source.open("wb") as target,
            ):
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            for label, stream in csv_streams([local_source]):
                source_name = label.replace(str(local_source), str(path), 1)
                received = invalid = outside_year = 0
                print(f"읽기 시작: {source_name}", flush=True)
                with report_failure(f"재고 CSV 읽기·정리 [{source_name}]"):
                    for chunk in read_inventory(stream, chunk_size):
                        rows = normalize_inventory(chunk)
                        received += len(chunk)
                        invalid += len(chunk) - len(rows)
                        in_year = rows["observed_at_kst"].dt.year.eq(year)
                        outside_year += int((~in_year).sum())
                        rows = rows.loc[in_year]
                        for month, portion in rows.groupby(
                            rows["observed_at_kst"].dt.strftime("%Y-%m")
                        ):
                            month_dir = work_dir / month
                            month_dir.mkdir(exist_ok=True)
                            with NamedTemporaryFile(
                                dir=month_dir, suffix=".parquet", delete=False
                            ) as part:
                                part_path = Path(part.name)
                            portion.to_parquet(part_path, index=False)
                            months.add(month)
                print(
                    f"{source_name}: {received:,}행, 유효하지 않은 행 {invalid:,}건, "
                    f"{year}년 이외 {outside_year:,}건",
                    flush=True,
                )
    return months


def merge_months(work_dir: Path, months: set[str]) -> list[Path]:
    outputs = []
    with duckdb.connect(
        config={"temp_directory": str(work_dir), "memory_limit": duckdb_memory_limit()}
    ) as db:
        for month in sorted(months):
            files = [str(path) for path in sorted((work_dir / month).glob("*.parquet"))]
            output = work_dir / f"{month}.parquet"
            with report_failure(f"재고 기준 시각 중복 검사·저장 [{month}]"):
                # 같은 관측값의 중복은 한 행으로 합칩니다. 값이 충돌하면 로그에 남깁니다.
                db.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE stock_by_key AS
                    SELECT station_no, observed_at_kst, min(stock_count) AS stock_count,
                           max(stock_count) AS max_stock, count(*) AS copies
                    FROM read_parquet(?) GROUP BY 1, 2
                    """,
                    [files],
                )
                clean, duplicate, conflicts = db.execute(
                    """
                    SELECT count(*) FILTER (WHERE stock_count = max_stock),
                           coalesce(sum(copies - 1) FILTER (WHERE stock_count = max_stock), 0),
                           count(*) FILTER (WHERE stock_count <> max_stock)
                    FROM stock_by_key
                    """
                ).fetchall()[0]
                print(
                    f"{month}: 저장 {clean:,}행, 같은 값 중복 {duplicate:,}행 제거, "
                    f"재고값 충돌 {conflicts:,}개 키 제외",
                    flush=True,
                )
                if conflicts:
                    samples = db.execute(
                        """
                        SELECT station_no, observed_at_kst, stock_count, max_stock
                        FROM stock_by_key WHERE stock_count <> max_stock
                        ORDER BY observed_at_kst, station_no LIMIT 5
                        """
                    ).fetchall()
                    for station, at, lower, upper in samples:
                        print(
                            f"  충돌 예시 {station} / {at} / {lower}~{upper}대",
                            flush=True,
                        )
                if not clean:
                    raise ValueError("유효한 재고 관측값이 없습니다.")
                db.sql(
                    """
                    SELECT station_no, observed_at_kst, stock_count
                    FROM stock_by_key WHERE stock_count = max_stock
                    ORDER BY observed_at_kst, station_no
                    """
                ).write_parquet(str(output), compression="zstd")
            outputs.append(output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="재고 ZIP·CSV 또는 원본 폴더"
    )
    parser.add_argument("--year", type=int, required=True, help="저장할 연도")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--overwrite", action="store_true", help="같은 월의 기존 파일 교체"
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size는 1 이상이어야 합니다.")
    try:
        paths = input_files(args.inputs)
        with TemporaryDirectory(prefix="inventory-hourly-") as temp:
            work = Path(temp)
            months = stage_inventory(paths, work, args.year, args.chunk_size)
            if not months:
                raise ValueError(f"{args.year}년에 저장할 유효한 실측 재고가 없습니다.")
            publish(
                merge_months(work, months),
                args.output_dir,
                args.overwrite,
                lock_name=f".inventory_hourly_{args.year}.lock",
            )
    except (*PROCESSING_ERRORS, RuntimeError) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
