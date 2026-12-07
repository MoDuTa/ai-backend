"""정류장·역별 1시간 승하차 실적과 선택적으로 대여소 주변 실적을 만듭니다.

이 파일의 수치는 당일 실측입니다. 예측 피처를 만들 때는 이용 가능 시각을
제한하거나 과거 같은 요일·시간대부터 계산한 평균을 사용해야 합니다.
대여소별 집계에는 반경 안의 전체 장소 수와 실제 값이 있었던 장소 수를 함께
저장합니다. 정류장·역에 실적이 없었던 시간은 조회할 때 결측으로 남습니다.
"""

import argparse
import csv
import math
import re
import shutil
from datetime import date
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import duckdb

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.preprocessing.output_lock import output_lock

BUS_HOURS = range(24)
SUBWAY_HOURS = range(6, 24)


def sql_column(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def count_column(name: str) -> str:
    # 빈 문자열은 NULL로 읽습니다. 원본에 숫자 0이 있으면 0을 그대로 보존합니다.
    return f"CAST(NULLIF(trim({sql_column(name)}), '') AS INTEGER)"


def write_parquet(connection, query: str, params: list, path: Path) -> None:
    connection.sql(query, params=params).write_parquet(str(path), compression="zstd")


def unzip_bus(path: Path, output: Path) -> None:
    # 버스 월별 배포본마다 문자 인코딩이 다를 수 있어 로컬 UTF-8로 변환합니다.
    with ZipFile(path, metadata_encoding="cp949") as archive:
        members = [
            item
            for item in archive.infolist()
            if not item.is_dir() and item.filename.lower().endswith(".csv")
        ]
        if len(members) != 1:
            raise ValueError(f"{path}: ZIP 내부 승하차 CSV가 1개여야 합니다.")
        for encoding in ("utf-8-sig", "cp949"):
            try:
                with (
                    TextIOWrapper(
                        archive.open(members[0]), encoding=encoding, newline=""
                    ) as source,
                    output.open("w", encoding="utf-8", newline="") as target,
                ):
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                return
            except UnicodeDecodeError as exc:
                if encoding == "cp949":
                    raise ValueError(
                        f"{path}: ZIP 내부 CSV 인코딩 오류: {exc}"
                    ) from exc


def normalize_bus(connection, path: Path, year: int, month: int, output: Path) -> None:
    """일자별·시간대별 T-Data 승차와 하차를 정류장 단위로 합산합니다."""
    ride = [f"RIDE_PNSGER_CNT_{h:02}H" for h in BUS_HOURS]
    drop = [f"ALGH_PNSGER_CNT_{h:02}H" for h in BUS_HOURS]
    measurements = ", ".join(
        f"{count_column(name)} AS {sql_column(name)}" for name in ride + drop
    )
    with TemporaryDirectory(dir=output.parent) as temp:
        local_csv = Path(temp) / "bus.csv"
        unzip_bus(path, local_csv)
        # 노선이 같은 정류장을 두 번 지날 수 있어 정류장 순서(STA_SN)까지 보존합니다.
        # 동일 레코드는 한 번만 포함하고 같은 키에 다른 수치가 있으면 중단합니다.
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE bus_records AS
            SELECT DISTINCT strptime(trim(STDR_DE), '%Y%m%d')::DATE AS service_date,
                   trim(STA_ID) AS transit_id, trim(ROUTE_ID) AS route_id,
                   trim(STA_SN) AS stop_sequence, {measurements}
            FROM read_csv(?, header=true, all_varchar=true)
            WHERE regexp_full_match(trim(STA_ID), '[0-9]{{9}}')
              AND regexp_full_match(trim(ROUTE_ID), '[0-9]{{9}}')
              AND trim(ROUTE_ID) <> '000000000'
            """,
            [str(local_csv)],
        )
        conflict = connection.execute(
            """
            SELECT service_date, transit_id, route_id, stop_sequence
            FROM bus_records GROUP BY ALL HAVING count(*) > 1 LIMIT 1
            """
        ).fetchall()
        if conflict:
            raise ValueError(
                f"{path}: 노선·정류장 순서별 승하차 수치 충돌 {conflict[0]}"
            )
        months = connection.execute(
            "SELECT DISTINCT year(service_date), month(service_date) FROM bus_records"
        ).fetchall()
        if months != [(year, month)]:
            raise ValueError(
                f"{path}: CSV의 실제 수록 월이 파일명과 다릅니다: {months}"
            )
        # 48개 열을 먼저 정류장·날짜별로 합산한 뒤 펼쳐서 중간 데이터 크기를 줄입니다.
        sums = ", ".join(
            f"sum({sql_column(name)})::BIGINT AS {sql_column(name)}"
            for name in ride + drop
        )
        ride_list = ", ".join(map(sql_column, ride))
        drop_list = ", ".join(map(sql_column, drop))
        write_parquet(
            connection,
            f"""
            WITH by_stop AS (
                SELECT service_date, transit_id, {sums}
                FROM bus_records WHERE year(service_date) = ? GROUP BY 1, 2
            ), by_hour AS (
                SELECT service_date, transit_id, unnest(range(24)) AS hr,
                       unnest([{ride_list}]) AS boardings,
                       unnest([{drop_list}]) AS alightings
                FROM by_stop
            )
            SELECT service_date + hr * INTERVAL '1 hour' AS hour_start_kst,
                   'bus' AS transit_type, transit_id, boardings, alightings
            FROM by_hour WHERE boardings IS NOT NULL OR alightings IS NOT NULL
            """,
            [year],
            output,
        )
        connection.execute("DROP TABLE bus_records")


def find_column(columns: list[str], *choices: str) -> str:
    name = next((name for name in choices if name in columns), None)
    if name is None:
        raise ValueError(f"필수 열을 찾을 수 없습니다: {', '.join(choices)}")
    return name


def normalize_subway(connection, path: Path, year: int, output: Path) -> None:
    """서울교통공사 1~8호선 실적을 외부 역 코드와 시간대로 정리합니다."""
    with TemporaryDirectory(dir=output.parent) as temp:
        local_csv = Path(temp) / "subway.csv"
        with path.open(encoding="cp949", newline="") as source:
            fields = next(csv.reader(source))
            source.seek(0)
            with local_csv.open("w", encoding="utf-8", newline="") as target:
                shutil.copyfileobj(source, target)
        day = sql_column(find_column(fields, "수송일자", "날짜"))
        code = sql_column(find_column(fields, "고유역번호(외부역코드)", "역번호"))
        direction = sql_column(find_column(fields, "승하차구분", "구분"))
        hours = {}
        for name in fields:
            match = re.fullmatch(r"(\d{2})시?-(\d{2})(?:시간대|시)", name)
            if match and int(match[2]) == int(match[1]) + 1:
                hours[int(match[1])] = name
        # '06시 이전'과 '24시 이후'는 여러 시간대이므로 분할해 추정하지 않습니다.
        if set(hours) != set(SUBWAY_HOURS):
            raise ValueError(f"{path}: 06~23시의 정확한 1시간 열을 찾을 수 없습니다.")
        counts = ", ".join(count_column(hours[h]) for h in SUBWAY_HOURS)
        connection.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE subway_records AS
            SELECT DISTINCT CAST(trim({day}) AS DATE) AS service_date,
                   trim({code}) AS transit_id, trim({direction}) AS direction,
                   [{counts}] AS counts
            FROM read_csv(?, header=true, all_varchar=true)
            WHERE NULLIF(trim({code}), '') IS NOT NULL
              AND trim({direction}) IN ('승차', '하차')
            """,
            [str(local_csv)],
        )
        conflict = connection.execute(
            """
            SELECT service_date, transit_id, direction FROM subway_records
            WHERE year(service_date) = ?
            GROUP BY ALL HAVING count(*) > 1 LIMIT 1
            """,
            [year],
        ).fetchall()
        if conflict:
            raise ValueError(f"{path}: 역 코드와 승하차 구분별 수치 충돌 {conflict[0]}")
        valid = connection.execute(
            """
            SELECT 1 FROM subway_records
            WHERE year(service_date) = ? AND list_count(counts) > 0 LIMIT 1
            """,
            [year],
        ).fetchall()
        if not valid:
            raise ValueError(f"{path}: {year}년 유효한 지하철 승하차 실적이 없습니다.")
        write_parquet(
            connection,
            """
            WITH by_hour AS (
                SELECT service_date, transit_id, direction,
                       unnest(range(6, 24)) AS hr, unnest(counts) AS passengers
                FROM subway_records WHERE year(service_date) = ?
            )
            SELECT service_date + hr * INTERVAL '1 hour' AS hour_start_kst,
                   'subway' AS transit_type, transit_id,
                   max(passengers) FILTER (WHERE direction = '승차')::BIGINT AS boardings,
                   max(passengers) FILTER (WHERE direction = '하차')::BIGINT AS alightings
            FROM by_hour WHERE passengers IS NOT NULL GROUP BY 1, 2, 3
            """,
            [year],
            output,
        )
        connection.execute("DROP TABLE subway_records")


def normalize_year(connection, root: Path, year: int, output: Path) -> None:
    # 월별 시간대 합계와 승차 전용 자료는 날짜별 승·하차 실적에 섞지 않습니다.
    bus = sorted((root / "bus/ridership/tdata_archive" / str(year)).glob("*.zip"))
    subway = sorted((root / "subway/ridership/hourly" / str(year)).glob("*.csv"))
    if year in (2023, 2024) and len(bus) != 12:
        raise ValueError(
            f"{year}: T-Data 월별 ZIP 12개가 필요합니다. 현재 {len(bus)}개."
        )
    if not bus:
        print(f"{year}: 버스 날짜별·시간대별 승하차 실적 없음", flush=True)
    if len(subway) != 1:
        raise ValueError(f"{year}: 서울교통공사 시간대별 CSV가 1개여야 합니다.")

    parts, months = [], set()
    for path in bus:
        match = re.search(rf"_{year}(0[1-9]|1[0-2])$", path.stem)
        if match is None or int(match[1]) in months:
            raise ValueError(f"{path}: 파일명에서 고유한 수록 월을 확인할 수 없습니다.")
        month = int(match[1])
        months.add(month)
        print(f"정제 중: {path.name}", flush=True)
        part = output.parent / f"bus_{month:02d}.parquet"
        normalize_bus(connection, path, year, month, part)
        parts.append(str(part))
    print(f"정제 중: {subway[0].name}", flush=True)
    part = output.parent / "subway.parquet"
    normalize_subway(connection, subway[0], year, part)
    parts.append(str(part))
    print(f"{year}: 정류장·역별 실적 통합 중", flush=True)
    # 버스 파일은 월이 고유하고 지하철은 별도 수단이므로 다시 전체 정렬하지 않습니다.
    write_parquet(
        connection,
        "SELECT * FROM read_parquet(?)",
        [parts],
        output,
    )


def aggregate_nearby(
    connection,
    ridership: Path,
    station_map: Path,
    year: int,
    bus_radius_m: float,
    subway_radius_m: float,
    output: Path,
) -> None:
    """거리 매핑과 승하차 실적을 같은 ID로 연결하고 대여소별로 합산합니다."""
    parts = []
    with TemporaryDirectory(dir=output.parent) as temp:
        # 가능한 12개 월 모두 동일한 판본을 읽도록 원본을 한 번만 복사합니다.
        pinned_map = Path(temp) / "station-map.parquet"
        shutil.copyfile(station_map, pinned_map)
        mapping = connection.read_parquet(str(pinned_map))
        [(first_year, last_year)] = mapping.aggregate(
            "min(year(snapshot_date)), max(year(snapshot_date))"
        ).fetchall()
        if (first_year, last_year) != (year, year):
            raise ValueError(
                f"{station_map}: {year}년 기준판만 담긴 매핑 파일이 필요합니다."
            )
        if "candidate_radius_m" in mapping.columns:
            [(limit, largest)] = mapping.aggregate(
                "min(candidate_radius_m), max(candidate_radius_m)"
            ).fetchall()
            if limit != largest:
                raise ValueError(f"{station_map}: 후보 매핑 반경이 일치하지 않습니다.")
        else:
            # 기존 파일은 실제 링크의 최대 거리까지만 후보 반경을 확인할 수 있습니다.
            [(limit,)] = mapping.aggregate("max(distance_m)").fetchall()
        if (
            limit is None
            or not math.isfinite(limit)
            or max(bus_radius_m, subway_radius_m) > limit
        ):
            raise ValueError(
                f"{station_map}: 집계 반경을 확인할 수 있는 후보 범위({limit}m)를 "
                "초과했습니다. 충분한 --radius-m으로 매핑을 다시 생성하세요."
            )
        for month in range(1, 13):
            first_day = date(year, month, 1)
            next_month = date(year + month // 12, month % 12 + 1, 1)
            part = Path(temp) / f"{month:02d}.parquet"
            # 1년치를 한 번에 조인하면 중간 결과가 커지므로 한 달씩 합산합니다.
            print(f"{year}-{month:02d}: 대여소 주변 승하차 집계 중", flush=True)
            aggregate_nearby_month(
                connection,
                ridership,
                pinned_map,
                first_day,
                next_month,
                bus_radius_m,
                subway_radius_m,
                part,
            )
            parts.append(str(part))
        write_parquet(connection, "SELECT * FROM read_parquet(?)", [parts], output)


def aggregate_nearby_month(
    connection,
    ridership: Path,
    station_map: Path,
    first_day: date,
    next_month: date,
    bus_radius_m: float,
    subway_radius_m: float,
    output: Path,
) -> None:
    write_parquet(
        connection,
        """
        WITH raw_map AS (
            SELECT snapshot_date::DATE AS map_day, station_no, transit_type,
                   transit_id, distance_m FROM read_parquet(?)
        ), snapshots AS (
            SELECT DISTINCT map_day FROM raw_map
        ), nearby AS (
            SELECT DISTINCT map_day, station_no, transit_type, transit_id
            FROM raw_map
            WHERE station_no IS NOT NULL AND transit_id IS NOT NULL
              AND ((transit_type = 'bus' AND distance_m <= ?)
                OR (transit_type = 'subway' AND distance_m <= ?))
        ), mapped AS (
            SELECT map_day, station_no, transit_type, count(*) AS mapped_locations
            FROM nearby GROUP BY ALL
        ), month_ridership AS (
            SELECT * FROM read_parquet(?)
            WHERE hour_start_kst >= ? AND hour_start_kst < ?
        ), with_snapshot AS (
            SELECT r.*, snapshots.map_day
            FROM month_ridership AS r
            ASOF JOIN snapshots ON r.hour_start_kst::DATE >= snapshots.map_day
        ), totals AS (
            SELECT n.station_no, r.hour_start_kst, n.transit_type,
                   sum(r.boardings)::BIGINT AS boardings,
                   sum(r.alightings)::BIGINT AS alightings,
                   count(r.boardings) AS locations_with_boardings,
                   count(r.alightings) AS locations_with_alightings,
                   r.map_day AS snapshot_date
            FROM with_snapshot AS r
            JOIN nearby AS n USING (map_day, transit_type, transit_id)
            GROUP BY n.station_no, r.hour_start_kst, n.transit_type, r.map_day
        )
        SELECT totals.*, mapped.mapped_locations
        FROM totals JOIN mapped ON totals.snapshot_date = mapped.map_day
            AND totals.station_no = mapped.station_no
            AND totals.transit_type = mapped.transit_type
        ORDER BY hour_start_kst, station_no, transit_type
        """,
        [
            str(station_map),
            bus_radius_m,
            subway_radius_m,
            str(ridership),
            first_day,
            next_month,
        ],
        output,
    )


def publish(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Drive에도 완성 파일만 보이게 같은 폴더에서 임시 복사본을 이름 변경합니다.
    with NamedTemporaryFile(
        dir=destination.parent, suffix=".tmp", delete=False
    ) as file:
        pending = Path(file.name)
    try:
        shutil.copyfile(source, pending)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    print(f"저장: {destination}", flush=True)


def pending_publication(output_dir: Path, year: int) -> Path:
    return output_dir / f".transit_ridership_hourly_{year}.pending"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", required=True, type=int, choices=range(2022, 2026))
    parser.add_argument(
        "--transit-root", required=True, type=Path, help="raw/transit/seoul"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--station-map", type=Path, help="같은 연도의 대여소–교통 매핑 Parquet"
    )
    parser.add_argument("--bus-radius-m", type=float, default=300)
    parser.add_argument("--subway-radius-m", type=float, default=500)
    parser.add_argument(
        "--overwrite", action="store_true", help="기존 연도 결과를 다시 생성"
    )
    args = parser.parse_args()
    if any(
        not math.isfinite(radius) or radius <= 0
        for radius in (args.bus_radius_m, args.subway_radius_m)
    ):
        parser.error("검색 반경은 유한한 양수여야 합니다.")

    filename = f"{args.year}.parquet"
    transit = args.output_dir / "transit_hourly" / filename
    nearby = args.output_dir / "station_transit_hourly" / filename
    lock = args.output_dir / f".transit_ridership_hourly_{args.year}.lock"
    pending = pending_publication(args.output_dir, args.year)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with output_lock(lock):
            interrupted = pending.exists()
            if interrupted and args.station_map is None:
                raise ValueError(
                    "중단된 승하차 게시를 복구하려면 --station-map을 지정하세요."
                )
            build_transit = interrupted or args.overwrite or not transit.exists()
            build_nearby = args.station_map and (
                args.overwrite or build_transit or not nearby.exists()
            )
            if not build_transit and not build_nearby:
                print(f"이미 저장됨: {args.year}년 (--overwrite로 교체)")
                return
            if build_transit and nearby.exists() and args.station_map is None:
                raise ValueError(
                    "기존 대여소 주변 집계도 갱신하려면 --station-map을 지정하세요."
                )
            with TemporaryDirectory(prefix="transit-ridership-") as temp:
                work = Path(temp)
                with duckdb.connect(
                    config={
                        "memory_limit": duckdb_memory_limit(),
                        "threads": "4",
                        "temp_directory": temp,
                        "preserve_insertion_order": "false",
                    }
                ) as connection:
                    staged_transit = work / "transit.parquet"
                    staged_nearby = work / "nearby.parquet"
                    if build_transit:
                        normalize_year(
                            connection, args.transit_root, args.year, staged_transit
                        )
                    if build_nearby:
                        print(f"{args.year}: 대여소 주변 승하차 집계 중", flush=True)
                        aggregate_nearby(
                            connection,
                            staged_transit if build_transit else transit,
                            args.station_map,
                            args.year,
                            args.bus_radius_m,
                            args.subway_radius_m,
                            staged_nearby,
                        )
                    # Both files belong to one publication. Keep the marker on
                    # failure so a retry rebuilds both even when both paths exist.
                    if build_transit and build_nearby:
                        pending.touch()
                    if build_transit:
                        publish(staged_transit, transit)
                    if build_nearby:
                        publish(staged_nearby, nearby)
                    if build_transit and build_nearby:
                        pending.unlink()
    except (OSError, ValueError, BadZipFile, duckdb.Error) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
