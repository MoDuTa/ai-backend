"""서울 따릉이의 건별 원본에서 직전 기간의 대여소 간 이동 관계를 구한다."""

import csv
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.rental_10min import (
    SOURCE_COLUMNS,
    csv_streams,
    source_month,
)


def trip_reader(stream):
    """ZIP을 풀지 않고 서울 원본의 네 열만 읽는다. 나머지 한글 열은 디코딩하지 않는다."""
    header = stream.readline()
    try:
        decoded = header.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = header.decode("cp949")
    fields = next(csv.reader([decoded]))
    names = [
        SOURCE_COLUMNS.get("".join(field.split()), f"unused_{index}")
        for index, field in enumerate(fields)
    ]
    if any(names.count(column) != 1 for column in SOURCE_COLUMNS.values()):
        raise ValueError(
            "대여·반납 시각 또는 대여소 번호 열이 누락되거나 중복됐습니다."
        )
    # 시각과 번호는 ASCII다. 잘못된 바이트는 아래 숫자·시각 검사에서 제외한다.
    columns = {name: pa.binary() for name in SOURCE_COLUMNS.values()}
    return arrow_csv.open_csv(
        stream,
        read_options=arrow_csv.ReadOptions(column_names=names, block_size=4 * 1024**2),
        convert_options=arrow_csv.ConvertOptions(
            include_columns=list(columns), column_types=columns
        ),
    )


# 대여한 월로 분할한다. 월말에 출발한 건은 반납까지 끝난 적용 월부터 사용한다.
# 이동시간은 최종 선정된 쌍의 중앙값을 정확히 계산할 수 있게 건별 초 단위로 보존한다.
TRIPS_SQL = """
    WITH parsed AS (
        SELECT trim(rental_station_no::VARCHAR) AS a,
               trim(return_station_no::VARCHAR) AS b,
               try_cast(rental_time::VARCHAR AS TIMESTAMP) AS departure,
               try_cast(return_time::VARCHAR AS TIMESTAMP) AS arrival
        FROM raw_trips
    ), valid AS (
        SELECT try_cast(a AS INTEGER) AS origin, try_cast(b AS INTEGER) AS destination,
               departure, arrival
        FROM parsed
        WHERE regexp_full_match(a, '[0-9]+') AND regexp_full_match(b, '[0-9]+')
          AND arrival >= departure
    )
    SELECT origin, destination, date_trunc('month', arrival)::DATE AS returned_month,
           date_diff('second', departure, arrival) AS duration_s,
           date_trunc('month', departure)::DATE AS departure_month
    FROM valid
    WHERE origin > 0 AND destination > 0 AND origin <> destination
"""


def stage_source(path: Path, months: set[str], cache: Path):
    """고정 사본에서 만든 월별 이동만 원본 재확인 후 공개합니다."""
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        snapshot = Path(tmp) / path.name
        shutil.copyfile(path, snapshot)
        digest = checksum(snapshot)
        folder = cache / "trips-v2" / digest
        result = {}
        staged = {}
        with duckdb.connect(config={"threads": 1, "memory_limit": "384MB"}) as db:
            for name, stream in csv_streams(
                [snapshot], months=months, require_months=False
            ):
                month = source_month(name, months)
                target = folder / f"{month}.parquet"
                if not target.exists():
                    pending = Path(tmp) / target.name
                    db.register("raw_trips", trip_reader(stream))
                    try:
                        db.sql(TRIPS_SQL).write_parquet(
                            str(pending), compression="snappy"
                        )
                    finally:
                        db.unregister("raw_trips")
                    wrong_month = db.execute(
                        "SELECT count(*) FROM read_parquet(?) WHERE departure_month != ?::DATE",
                        [str(pending), f"{month}-01"],
                    ).fetchall()[0][0]
                    if wrong_month:
                        raise ValueError(f"{name}: 대여월 불일치 {wrong_month:,}건")
                    staged[target] = pending
                rows = pq.read_metadata(staged.get(target, target)).num_rows
                result[month] = (
                    target,
                    {
                        "source": path.name,
                        "sha256": digest,
                        "csv": name.split(" :: ")[-1] if " :: " in name else path.name,
                        "trips": rows,
                    },
                )
                print(f"{month} 대여소 간 이동 {rows:,}건 준비", flush=True)
        if checksum(path) != digest:
            raise ValueError(f"처리 중 원본 변경: {path}")
        folder.mkdir(parents=True, exist_ok=True)
        for target, pending in staged.items():
            pending.replace(target)
        return result


def prepare_trips(paths: list[Path], months: set[str], cache: Path):
    """연도 ZIP은 한 번씩만 읽고, 월 누락이나 원본 중복을 차단한다."""
    trips = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(stage_source, path, months, cache) for path in paths]
        for task in tasks:
            batch = task.result()
            if overlap := trips.keys() & batch.keys():
                raise ValueError(f"대여 원본 월 중복: {sorted(overlap)}")
            trips.update(batch)
    if missing := months - trips.keys():
        raise ValueError(f"대여 원본 월 누락: {sorted(missing)}")
    return trips


# 먼저 방향별 건수를 세고 양방향 합으로 순위를 매긴다. 분모는 상위 K개로
# 자르기 전, 적용 시점에 기준판에 남아 있는 모든 상대 대여소와의 이동량이다.
RANK_SQL = """
    CREATE OR REPLACE TEMP TABLE ranked AS
    WITH pairs AS (
        SELECT least(origin, destination) AS a, greatest(origin, destination) AS b,
               count(*) AS total_count, count(*) FILTER (origin < destination) AS a_to_b
        FROM trips GROUP BY 1, 2
    ), active AS (
        SELECT * FROM pairs
        WHERE a IN (SELECT id FROM stations) AND b IN (SELECT id FROM stations)
    ), directions AS (
        SELECT a AS station, b AS neighbor, a_to_b AS outbound_count,
               total_count - a_to_b AS inbound_count, total_count FROM active
        UNION ALL
        SELECT b, a, total_count - a_to_b, a_to_b, total_count FROM active
    )
    SELECT *, sum(total_count) OVER (PARTITION BY station)::BIGINT AS station_total,
           row_number() OVER (
               PARTITION BY station ORDER BY total_count DESC, neighbor
           ) AS rank
    FROM directions QUALIFY rank <= ?
"""

# 양방향 원본에서 선택한 쌍만 다시 읽어 월별 중앙값의 평균 대신 전체 중앙값을 구한다.
OD_SQL = """
    WITH selected AS (
        SELECT DISTINCT least(station, neighbor) AS a, greatest(station, neighbor) AS b
        FROM ranked
    ), duration AS (
        SELECT a, b, median(duration_s) / 60.0 AS median_duration_min
        FROM trips JOIN selected
          ON least(origin, destination) = a AND greatest(origin, destination) = b
        GROUP BY a, b
    )
    SELECT station::VARCHAR AS station_no, neighbor::VARCHAR AS neighbor_station_no,
           outbound_count, inbound_count, total_count, station_total,
           total_count / station_total AS movement_ratio, median_duration_min,
           rank, rank <= 10 AS is_default
    FROM ranked JOIN duration
      ON least(station, neighbor) = a AND greatest(station, neighbor) = b
    ORDER BY station, rank
"""


def od_neighbors(db, sources, snapshot, month, limit):
    """전체 기간 중 적용 월보다 먼저 출발·반납을 모두 마친 이동만 조회한다."""
    stations = (
        snapshot.points[["station_no"]]
        .astype("int32")
        .rename(columns={"station_no": "id"})
    )
    db.register("stations", stations)
    # 원본별 대여 월은 준비 단계에서 검증했다. 반납 월에는 이 조건이 추가로 필요하다.
    previous = db.read_parquet([str(path) for path in sources])
    previous.filter(f"returned_month < DATE '{month.isoformat()}'").create_view(
        "trips", replace=True
    )
    try:
        db.execute(RANK_SQL, [limit])
        return db.execute(OD_SQL).df()
    finally:
        db.unregister("stations")
