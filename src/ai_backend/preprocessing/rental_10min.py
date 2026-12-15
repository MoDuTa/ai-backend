"""따릉이 대여 이력 CSV·ZIP을 대여소별 월간 10분 실적 Parquet으로 변환합니다.

실행 예시
    python -m ai_backend.preprocessing.rental_10min RAW_DIR --output-dir OUTPUT_DIR

Drive 동기화 폴더를 출력 경로로 지정하면 완성된 월별 파일이 그곳에 저장됩니다.
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

import duckdb
import pandas as pd

from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.publication import publish_group
from ai_backend.scratch import scratch_root

SOURCE_COLUMNS = {
    "대여일시": "rental_time",
    "대여대여소번호": "rental_station_no",
    "반납일시": "return_time",
    "반납대여소번호": "return_station_no",
}
GROUP_COLUMNS = ["station_no", "bucket_start_kst"]
PROCESSING_ERRORS = (OSError, ValueError, BadZipFile, duckdb.Error)


@contextmanager
def report_failure(step: str) -> Iterator[None]:
    """운영체제 오류에도 실패 단계와 대상 파일을 함께 표시합니다."""
    try:
        yield
    except PROCESSING_ERRORS as exc:
        raise RuntimeError(f"{step}: {type(exc).__name__}: {exc}") from exc


def input_files(inputs: list[Path]) -> list[Path]:
    """파일과 폴더를 받아 CSV·ZIP 목록을 만들고 같은 경로는 한 번만 읽습니다."""
    paths = set()
    for source in inputs:
        if not source.exists():
            raise FileNotFoundError(source)
        candidates = source.rglob("*") if source.is_dir() else [source]
        paths.update(
            path.resolve()
            for path in candidates
            if path.is_file() and path.suffix.lower() in {".csv", ".zip"}
        )
    if not paths:
        raise ValueError("입력 경로에 CSV 또는 ZIP 파일이 없습니다.")
    return sorted(paths)


def source_month(filename: str, months: set[str]) -> str | None:
    """서울시 월별 원본 파일명 끝의 YYMM 표기를 출력 월과 연결합니다."""
    suffix = Path(filename).stem.rsplit("_", 1)[-1]
    return next(
        (
            month
            for month in months
            if suffix in {month, month.replace("-", ""), month[2:].replace("-", "")}
        ),
        None,
    )


def csv_streams(
    paths: list[Path], *, months: set[str] | None = None, require_months: bool = True
) -> Iterator[tuple[str, BinaryIO]]:
    """ZIP을 디스크에 풀지 않고 안에 있는 CSV를 하나씩 엽니다."""
    seen_months = set()

    def include(filename: str) -> bool:
        if months is None:
            return True
        month = source_month(filename, months)
        if month is None:
            return False
        if month in seen_months:
            raise ValueError(f"{month} 원본 CSV가 여러 개 있습니다: {filename}")
        seen_months.add(month)
        return True

    for path in paths:
        if path.suffix.lower() == ".csv":
            if not include(path.name):
                continue
            with report_failure(f"원본 CSV 열기 [{path}]"), path.open("rb") as stream:
                yield str(path), stream
            continue

        with report_failure(f"ZIP 열기 [{path}]"):
            archive = ZipFile(path, metadata_encoding="cp949")
        with archive:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir()
                and member.filename.lower().endswith(".csv")
                and not member.filename.startswith("__MACOSX/")
            ]
            if not members:
                raise ValueError(f"ZIP에 CSV가 없습니다: {path}")
            for member in members:
                if not include(member.filename):
                    continue
                source_name = f"{path} :: {member.filename}"
                with (
                    report_failure(f"ZIP 내부 CSV 열기 [{source_name}]"),
                    archive.open(member) as stream,
                ):
                    yield source_name, stream

    if require_months and months is not None and (missing := months - seen_months):
        raise ValueError(f"원본 CSV를 찾지 못한 월: {', '.join(sorted(missing))}")


def read_chunks(
    stream: BinaryIO, chunk_size: int, *, include_bike_no: bool = False
) -> Iterator[pd.DataFrame]:
    """헤더에서 인코딩과 필요한 네 열을 확인한 뒤 분할해서 읽습니다."""
    header = stream.readline()
    try:
        decoded = header.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        decoded = header.decode("cp949")
        encoding = "cp949"

    # 원본의 '대여 대여소번호'와 공백 없는 표기를 동일하게 처리합니다.
    header_columns = [
        (column, "".join(column.split())) for column in next(csv.reader([decoded]), [])
    ]
    counts = Counter(name for _, name in header_columns)
    invalid = [name for name in SOURCE_COLUMNS if counts[name] != 1]
    if invalid:
        raise ValueError(f"필수 열이 없거나 중복됐습니다: {', '.join(invalid)}")
    rename = {
        column: SOURCE_COLUMNS[name]
        for column, name in header_columns
        if name in SOURCE_COLUMNS
    }
    if include_bike_no and counts["자전거번호"] == 1:
        rename.update(
            {
                column: "bike_no"
                for column, name in header_columns
                if name == "자전거번호"
            }
        )

    stream.seek(0)
    with pd.read_csv(
        stream,
        encoding=encoding,
        usecols=list(rename),
        dtype="string",
        chunksize=chunk_size,
    ) as reader:
        for chunk in reader:
            yield chunk.rename(columns=rename)


def count_events(chunk: pd.DataFrame, stats: Counter[str]) -> pd.DataFrame:
    """대여와 반납을 각각 발생한 대여소·시각 기준으로 세고 합칩니다."""
    counts = []
    for event in ("rental", "return"):
        # 대여소번호의 선행 0은 표기 차이입니다. ST- 형식의 별도 ID와 구분합니다.
        raw_station = chunk[f"{event}_station_no"].str.strip()
        station_no = raw_station.str.lstrip("0")
        timestamp = pd.to_datetime(
            chunk[f"{event}_time"].str.strip(),
            format="ISO8601",
            errors="coerce",
        )
        valid = station_no.str.fullmatch(r"[1-9][0-9]*", na=False) & timestamp.notna()
        stats[f"{event}_excluded"] += int((~valid).sum())
        stats[event] += int(valid.sum())

        # 원본 시각은 한국 현지시각입니다. 07:20 정각은 07:20 구간에 들어갑니다.
        events = pd.DataFrame(
            {
                "station_no": station_no[valid],
                "bucket_start_kst": timestamp[valid].dt.floor("10min"),
            }
        )
        counts.append(events.groupby(GROUP_COLUMNS).size().rename(f"{event}_count"))

    # 한쪽 이벤트만 있는 구간의 반대쪽은 0입니다. 이벤트가 전혀 없는 구간은 생략합니다.
    return pd.concat(counts, axis=1).fillna(0).astype("int64").reset_index()


def stage_counts(
    paths: list[Path],
    work_dir: Path,
    chunk_size: int,
    from_month: str | None,
    to_month: str | None,
    *,
    january: date | None = None,
    source_months: set[str] | None = None,
) -> set[str]:
    """발생 월별로 부분 집계를 저장해 모든 원본을 RAM에 올리지 않습니다."""
    months = set()
    december = None
    if january is not None:
        december = date(january.year - 1, 12, 1)
        source_months = {december.strftime("%Y-%m"), january.strftime("%Y-%m")}
        from_month = to_month = january.strftime("%Y-%m")

    for source_name, stream in csv_streams(paths, months=source_months):
        stats = Counter()
        filename = source_name.rsplit(" :: ", 1)[-1]
        carryover = (
            december is not None
            and source_month(filename, {december.strftime("%Y-%m")}) is not None
        )
        print(f"읽기 시작: {source_name}", flush=True)
        chunk_number = 1
        step = "원본 CSV 읽기"
        try:
            for chunk in read_chunks(stream, chunk_size):
                step = "대여·반납 10분 집계"
                stats["rows"] += len(chunk)
                if december is not None:
                    # 두 CSV에 같은 이력이 있어도 12월 대여 행은 12월 원본에서만 셉니다.
                    rented_at = pd.to_datetime(
                        chunk["rental_time"].str.strip(),
                        format="ISO8601",
                        errors="coerce",
                    )
                    rented_in_december = rented_at.ge(
                        pd.Timestamp(december)
                    ) & rented_at.lt(pd.Timestamp(january))
                    chunk = chunk.loc[
                        rented_in_december if carryover else ~rented_in_december
                    ]
                counts = count_events(chunk, stats)
                for month, rows in counts.groupby(
                    counts["bucket_start_kst"].dt.strftime("%Y-%m")
                ):
                    if (from_month and month < from_month) or (
                        to_month and month > to_month
                    ):
                        continue
                    month_dir = work_dir / month
                    step = f"로컬 임시 Parquet 저장 [{month_dir}]"
                    month_dir.mkdir(exist_ok=True)
                    # tempfile 이름으로 서로 다른 원본과 청크의 부분 집계를 구분합니다.
                    with NamedTemporaryFile(
                        dir=month_dir, suffix=".parquet", delete=False
                    ) as temp:
                        part = Path(temp.name)
                    rows.to_parquet(part, engine="pyarrow", index=False)
                    months.add(month)
                    if carryover:
                        stats["carryover"] += int(rows["return_count"].sum())
                chunk_number += 1
                step = "원본 CSV 읽기"
        except PROCESSING_ERRORS as exc:
            raise RuntimeError(
                f"{step} / 청크 {chunk_number} / 원본 [{source_name}]: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        print(
            f"{source_name}: 원본 {stats['rows']:,}행, 대여 {stats['rental']:,}건, "
            f"반납 {stats['return']:,}건 "
            f"(유효한 번호·시각이 없어 제외: 대여 {stats['rental_excluded']:,}건, "
            f"반납 {stats['return_excluded']:,}건)",
            flush=True,
        )
        if carryover:
            print(
                f"{from_month}에 반영할 전년 12월 반납: {stats['carryover']:,}건",
                flush=True,
            )
    return months


def write_months(work_dir: Path, months: set[str]) -> list[Path]:
    """같은 대여소·시각이 여러 청크나 원본에 걸친 경우 DuckDB로 합산합니다."""
    outputs = []
    with duckdb.connect(
        config={"temp_directory": str(work_dir / "duckdb-spill")}
    ) as connection:
        for month in sorted(months):
            with report_failure(f"월별 Parquet 합산 [{month}]"):
                parts = [
                    str(part) for part in sorted((work_dir / month).glob("*.parquet"))
                ]
                output = work_dir / f"{month}.parquet"
                connection.read_parquet(parts).query(
                    "parts",
                    """
                    SELECT station_no, bucket_start_kst,
                           SUM(rental_count)::BIGINT AS rental_count,
                           SUM(return_count)::BIGINT AS return_count
                    FROM parts
                    GROUP BY station_no, bucket_start_kst
                    ORDER BY bucket_start_kst, station_no
                    """,
                ).write_parquet(str(output), compression="zstd")
            outputs.append(output)
    return outputs


def publish(
    outputs: list[Path],
    output_dir: Path,
    overwrite: bool,
    *,
    lock_name: str = ".rental_10min.lock",
) -> None:
    """완성본을 대상 폴더에 복사한 뒤 이름을 바꿔 불완전한 파일 노출을 피합니다."""
    if len(outputs) > 1:
        files = {Path(path.name): path for path in outputs}
        if len(files) != len(outputs):
            raise ValueError("같은 이름의 결과 파일이 중복됩니다.")
        publish_group(files, output_dir, overwrite, lock_name)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / lock_name
    with output_lock(lock):
        if not overwrite:
            existing = [
                path.name for path in outputs if (output_dir / path.name).exists()
            ]
            if existing:
                raise FileExistsError(
                    f"이미 저장된 월: {', '.join(existing)}. 교체하려면 --overwrite"
                )
        for output in outputs:
            destination = output_dir / output.name
            with report_failure(f"결과 파일 저장 [{destination}]"):
                with NamedTemporaryFile(
                    dir=output_dir, suffix=".tmp", delete=False
                ) as temp:
                    pending = Path(temp.name)
                try:
                    shutil.copyfile(output, pending)
                    pending.replace(destination)
                finally:
                    pending.unlink(missing_ok=True)
            print(f"저장: {destination}", flush=True)


def parse_month(value: str) -> str:
    """정렬과 범위 비교에 사용할 YYYY-MM 형식을 확인합니다."""
    try:
        month = date.fromisoformat(f"{value}-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("월은 YYYY-MM 형식이어야 합니다.") from exc
    return month.isoformat()[:7]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="따릉이 CSV·ZIP 또는 원본 폴더"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="월별 Parquet 저장 경로"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=250_000, help="한 번에 읽을 CSV 행 수"
    )
    parser.add_argument("--from-month", type=parse_month, help="첫 출력 월 (YYYY-MM)")
    parser.add_argument("--to-month", type=parse_month, help="마지막 출력 월 (YYYY-MM)")
    parser.add_argument(
        "--january",
        type=int,
        metavar="YEAR",
        help="전년 12월 반납을 포함해 해당 해 1월 재집계",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="이름이 같은 월별 결과 교체"
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size는 1 이상이어야 합니다.")
    if args.from_month and args.to_month and args.from_month > args.to_month:
        parser.error("--from-month는 --to-month보다 늦을 수 없습니다.")
    january = None
    if args.january is not None:
        if args.from_month or args.to_month:
            parser.error(
                "--january는 --from-month 또는 --to-month와 함께 쓸 수 없습니다."
            )
        if not 2 <= args.january <= 9999:
            parser.error(
                "--january에는 전년도와 함께 처리할 수 있는 연도를 지정해야 합니다."
            )
        january = date(args.january, 1, 1)

    # 범위는 출력 월에만 적용합니다. 직전 달에 대여해 이번 달에 반납한 건도 읽습니다.
    try:
        paths = input_files(args.inputs)
        with TemporaryDirectory(prefix="rental-10min-", dir=scratch_root()) as temp:
            work_dir = Path(temp)
            months = stage_counts(
                paths,
                work_dir,
                args.chunk_size,
                args.from_month,
                args.to_month,
                january=january,
            )
            if not months:
                raise ValueError("선택한 범위에 저장할 대여·반납 실적이 없습니다.")
            print(f"월별 Parquet 합산 시작: {len(months)}개월", flush=True)
            outputs = write_months(work_dir, months)
            with report_failure(f"출력 폴더 게시 [{args.output_dir}]"):
                publish(outputs, args.output_dir, args.overwrite)
    except (*PROCESSING_ERRORS, RuntimeError) as exc:
        parser.exit(1, f"오류: {exc}\n")
    except KeyboardInterrupt:
        print("사용자 입력으로 집계를 중단했습니다.", file=sys.stderr)
        parser.exit(130)


if __name__ == "__main__":
    main()
