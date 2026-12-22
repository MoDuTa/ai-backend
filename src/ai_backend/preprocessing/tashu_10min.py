"""대전 타슈 대여이력 ZIP을 대여소별 10분 실적으로 집계합니다."""

import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.rental_10min import parse_month, publish, write_months
from ai_backend.scratch import scratch_root

COLUMNS = {
    "대여일시": "start_at",
    "대여_대여소ID": "origin",
    "반납일시": "end_at",
    "반납_대여소ID": "dest",
}
# 일반 대여소의 입출고도 정비 이동과 섞이지 않도록 해당 이동 양쪽을 제외합니다.
# 2022.08~2026.10 이력의 명칭 기준입니다. 신규 공개본에서 ID 재사용 여부를 확인합니다.
INTERNAL = {
    "ST0000": "두드림(수선 추정)",
    "ST0001": "타슈관제센터 정비",
    "ST1097": "타슈관제센터(144)",
    "ST1219": "대전교통공사 대여소 테스트",
    "ST1220": "타슈관제센터",
    "ST1418": "타슈 시험용 대여소",
    "ST1536": "두드림 수선 대여소",
}


def archive_members(path: Path) -> dict[str, str]:
    """정제와 재생에서 같은 규칙으로 ZIP 내부의 월별 CSV 이름을 확인한다."""
    members = {}
    with ZipFile(path, metadata_encoding="cp949") as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv") or name.startswith("__MACOSX/"):
                continue
            match = re.search(r"(\d{2})년\s*(\d{1,2})월", name)
            if not match:
                raise ValueError(name)
            month = parse_month(f"20{match[1]}-{int(match[2]):02}")
            if month in members:
                raise ValueError(f"{month} 같은 공개일에 중복된 파일")
            members[month] = name
    return members


def select_sources(folder: Path):
    """같은 월은 공개일이 가장 늦은 ZIP을 사용합니다. 선택본의 실제 월은 집계 때 검사합니다."""
    sources, skipped = {}, []
    for path in sorted(folder.glob("*타슈*.zip")):
        release = re.search(r"_(\d{8})\.zip$", path.name)
        if not release:
            raise ValueError(f"공개일을 확인할 수 없습니다: {path.name}")
        for month, name in archive_members(path).items():
            candidate = (release[1], path, name)
            if month in sources:
                old = sources[month]
                if old[0] == candidate[0]:
                    raise ValueError(f"{month} 같은 공개일에 중복된 파일")
                older, candidate = sorted([old, candidate])
                skipped.append([month, older[1].name, older[2]])
            sources[month] = candidate
    if not sources:
        raise ValueError("타슈 ZIP이 없습니다.")
    return sources, skipped


def load_trips(db, path, name, month):
    """10분 집계와 OD가 같은 원본 열·제외 기준으로 월별 trips 임시 표를 읽습니다."""
    with (
        ZipFile(path, metadata_encoding="cp949") as archive,
        archive.open(name) as stream,
    ):
        header = stream.readline()
        try:
            header.decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            encoding = "cp949"
        fields = next(csv.reader([header.decode(encoding)]))
        if any(fields.count(col) != 1 for col in COLUMNS):
            raise ValueError(f"타슈 열 이름 오류: {name}")
        # 주소·명칭의 일부 깨진 글자는 집계에 쓰지 않습니다. ID와 시각은 아래에서 검사합니다.
        frame = pd.read_csv(
            stream,
            names=fields,
            usecols=list(COLUMNS),
            dtype=str,
            encoding=encoding,
            encoding_errors="replace",
        ).rename(columns=COLUMNS)
    db.register("raw_trips", frame)
    try:
        db.execute(
            """
            CREATE OR REPLACE TEMP TABLE trips AS
            WITH parsed AS (
                SELECT trim(origin) AS origin, trim(dest) AS dest,
                   try_cast(start_at AS TIMESTAMP) AS t1, try_cast(end_at AS TIMESTAMP) AS t2,
                   coalesce(trim(origin) IN (SELECT unnest(?)), false)
                   OR coalesce(trim(dest) IN (SELECT unnest(?)), false) AS internal
                FROM raw_trips
            )
            SELECT *,
                   NOT internal AND regexp_full_match(origin, 'ST[0-9]+')
                       AND isfinite(t1) AS valid_rental,
                   NOT internal AND regexp_full_match(dest, 'ST[0-9]+')
                       AND isfinite(t2) AND t2 >= t1 AS valid_return
            FROM parsed
        """,
            [list(INTERNAL), list(INTERNAL)],
        )
    finally:
        db.unregister("raw_trips")
    del frame
    rows, wrong, excluded, cross, first, last = db.execute(
        """
        SELECT count(*), count(*) FILTER (WHERE strftime(t1,'%Y-%m') IS DISTINCT FROM ?),
               count(*) FILTER (WHERE internal),
               count(*) FILTER (WHERE valid_return
                               AND strftime(t2,'%Y-%m') <> ?),
               min(t1),max(t1) FROM trips
    """,
        [month, month],
    ).fetchall()[0]
    if not rows or wrong:
        raise ValueError(f"{name}: 원본 {rows}행, 대여 시각/월 불일치 {wrong}행")
    return rows, excluded, cross, first, last


def stage_month(db, path, name, month, work):
    """CSV 하나만 메모리에 올리고, 월을 넘긴 반납은 실제 발생 월로 분리합니다."""
    rows, excluded, cross, first, last = load_trips(db, path, name, month)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT station_no, time_bucket(INTERVAL '10 minutes', event_time) AS bucket_start_kst,
               is_rental FROM (
            SELECT origin AS station_no, t1 AS event_time, true AS is_rental FROM trips WHERE valid_rental
            UNION ALL
            SELECT dest, t2, false FROM trips WHERE valid_return
        )
    """)
    db.execute("DROP TABLE trips")
    counts = {}
    for target, rentals, returns in db.sql("""
        SELECT strftime(bucket_start_kst, '%Y-%m') AS target, countif(is_rental),
               countif(NOT is_rental) FROM events GROUP BY target
    """).fetchall():
        counts[target] = [rentals, returns]
        (work / target).mkdir(exist_ok=True)
        db.sql(
            """
            SELECT station_no, bucket_start_kst, countif(is_rental) AS rental_count,
                   countif(NOT is_rental) AS return_count
            FROM events WHERE strftime(bucket_start_kst, '%Y-%m') = ?
            GROUP BY station_no, bucket_start_kst
        """,
            params=[target],
        ).write_parquet(str(work / target / f"{month}.parquet"), compression="zstd")
    db.execute("DROP TABLE events")
    return {
        "archive": path.name,
        "member": name,
        "rows": rows,
        "internal_trips": excluded,
        "first_rental": str(first),
        "last_rental": str(last),
        "cross_month_returns": cross,
        "invalid_events": [
            rows - excluded - sum(v[i] for v in counts.values()) for i in (0, 1)
        ],
        "by_event_month": counts,
    }


def finish(work, records, skipped, output, overwrite=False, *, archives):
    """모든 원본을 읽은 뒤 월 경계 반납을 합치고, 저장본을 다시 읽어 검증합니다."""
    months = sorted(records)
    expected = pd.period_range(months[0], months[-1], freq="M").astype(str).tolist()
    if months != expected:
        raise ValueError(f"원본 누락 월: {sorted(set(expected) - set(months))}")
    report = {
        "provider": "대전교통공사",
        "source_url": "https://www.data.go.kr/data/15137219/fileData.do",
        "region": "daejeon",
        "range": [months[0], months[-1]],
        "key": ["station_no", "bucket_start_kst"],
        "unit": "건",
        "bucket": "KST [시작, 시작+10분), 양쪽 모두 없는 구간은 생략. 미관측을 0으로 채우지 않음",
        "excluded_if_either_station": INTERNAL,
        "sources": records,
        "archive_sha256": {p.name: archives[p] for p in sorted(archives)},
        "count_order": ["rental", "return"],
        "skipped_older_releases": skipped,
        "outputs": {},
        "outside_months": sorted(
            {m for r in records.values() for m in r["by_event_month"]} - set(months)
        ),
        "script_sha256": checksum(Path(__file__)),
    }
    outputs = []
    with duckdb.connect(
        config={"threads": 3, "memory_limit": duckdb_memory_limit()}
    ) as db:
        for month in months:
            # 앞선 달에서 넘어온 반납까지 더한 값이 각 월의 총계와 일치해야 합니다.
            (path,) = write_months(work, {month})
            sums = [
                sum(r["by_event_month"].get(month, [0, 0])[i] for r in records.values())
                for i in (0, 1)
            ]
            rows, keys, bad, rentals, returns, first, last, days = db.execute(
                """
                SELECT count(*),count(DISTINCT (station_no,bucket_start_kst)),
                    count(*) FILTER (WHERE NOT regexp_full_match(station_no,'ST[0-9]+')
                       OR bucket_start_kst <> time_bucket(INTERVAL '10 minutes',bucket_start_kst)
                       OR strftime(bucket_start_kst,'%Y-%m') <> ?
                       OR rental_count < 0 OR return_count < 0 OR rental_count+return_count=0),
                    sum(rental_count),sum(return_count),min(bucket_start_kst),max(bucket_start_kst),
                    list(DISTINCT day(bucket_start_kst)) FILTER (WHERE rental_count>0)
                FROM read_parquet(?)
            """,
                [month, str(path)],
            ).fetchone()
            if not rows or bad or keys != rows or [rentals, returns] != sums:
                raise ValueError(f"{month} 키/시각/합계 검증 실패")
            report["outputs"][month] = {
                "file": path.name,
                "sha256": checksum(path),
                "rows": rows,
                "rentals": rentals,
                "returns": returns,
                "first": str(first),
                "last": str(last),
                "days_without_rentals": sorted(
                    set(range(1, pd.Period(month).days_in_month + 1)) - set(days or [])
                ),
            }
            outputs.append(path)
            print(f"{month} 검증 완료: {rows:,}행", flush=True)
        # 월 경계를 포함해 도시 전체에서 12시간 이상 대여가 없는 구간을 표시합니다.
        # 원본에 없는 거래를 추정하거나 운영 중단이라고 단정하지 않습니다.
        gaps = db.execute(
            """
            WITH slots AS (
                SELECT DISTINCT bucket_start_kst AS t FROM read_parquet(?)
                WHERE rental_count > 0
            ), edges AS (
                SELECT lag(t) OVER (ORDER BY t) + INTERVAL '10 minutes' AS gap_start,
                       t AS gap_end FROM slots
            )
            SELECT gap_start, gap_end FROM edges
            WHERE gap_end-gap_start >= INTERVAL '12 hours' ORDER BY gap_start
        """,
            [[str(p) for p in outputs]],
        ).fetchall()
        report["citywide_no_rentals_12h_kst_half_open"] = [
            [str(start), str(end)] for start, end in gaps
        ]
    manifest = work / "manifest.json"
    manifest.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if any(checksum(path) != digest for path, digest in archives.items()):
        raise ValueError("처리 중 타슈 원본 ZIP이 변경되었습니다.")
    publish([*outputs, manifest], output, overwrite)
    return report


def run(folder: Path, output: Path, overwrite: bool = False):
    # ZIP 멤버를 선택하기 전부터 게시 직전까지 같은 판본인지 확인합니다.
    versions = {p: checksum(p) for p in folder.glob("*타슈*.zip")}
    sources, skipped = select_sources(folder)
    records = {}
    with TemporaryDirectory(dir=scratch_root(), prefix="tashu-") as tmp:
        work = Path(tmp)
        with duckdb.connect(
            config={
                "threads": 4,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": str(work / "spill"),
            }
        ) as db:
            for i, (month, (_, path, name)) in enumerate(sorted(sources.items()), 1):
                print(f"[{i}/{len(sources)}] {month} {path.name} / {name}", flush=True)
                records[month] = stage_month(db, path, name, month, work)
        return finish(
            work,
            records,
            skipped,
            output,
            overwrite,
            archives={path: versions[path] for _, path, _ in sources.values()},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="전체 기간의 타슈 원본 ZIP 폴더")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--overwrite", action="store_true", help="같은 이름의 출력 교체"
    )
    args = parser.parse_args()
    run(args.folder, args.output_dir, args.overwrite)
