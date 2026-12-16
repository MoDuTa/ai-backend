"""타슈의 적용 월 직전 최대 12개월 이동 이력으로 양방향 이웃(OD)을 만든다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import tashu_10min
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.scratch import scratch_root

HISTORY = 12
LIMIT, DEFAULT_LIMIT = 20, 10


def stage_trips(db, archive, record, month, destination):
    """대여 월별로 한 번만 파싱한다. 실제 반납 월과 건별 이동시간을 유지한다."""
    rows, internal, *_ = tashu_10min.load_trips(db, archive, record["member"], month)
    if rows != record["rows"] or internal != record["internal_trips"]:
        raise ValueError(f"{month}: 10분 집계와 원본 행 수 또는 내부 제외 건수 불일치")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE classified AS
        SELECT origin, dest, t1, t2,
            CASE WHEN internal THEN 'internal'
                 WHEN NOT coalesce(regexp_full_match(origin, 'ST[0-9]+')
                               AND regexp_full_match(dest, 'ST[0-9]+')
                               AND isfinite(t2) AND t2 >= t1, false) THEN 'invalid'
                 WHEN origin = dest THEN 'self'
                 ELSE 'valid' END AS reason
        FROM trips
    """)
    db.execute("DROP TABLE trips")
    counts = dict(
        db.sql("SELECT reason, count(*) FROM classified GROUP BY reason").fetchall()
    )
    # a,b의 순서는 고정하고 실제 이동 방향을 별도 보존한다.
    db.sql("""
        SELECT least(origin, dest) AS a, greatest(origin, dest) AS b,
               origin < dest AS a_to_b, date_trunc('month', t2)::DATE AS returned_month,
               date_diff('second', t1, t2) AS duration_s
        FROM classified WHERE reason = 'valid'
    """).write_parquet(str(destination), compression="snappy")
    db.execute("DROP TABLE classified")
    return {"archive": archive.name, "member": record["member"], "rows": rows, **counts}


# 양쪽 역방향을 복원한 뒤 기준 대여소마다 순위를 따로 매긴다.
# 분모는 상위 20개로 자르기 전의 모든 유효한 상대 대여소와의 이동량이다.
RANK_SQL = """
    CREATE OR REPLACE TEMP TABLE ranked AS
    WITH pairs AS (
        SELECT a, b, count(*) AS total_count, count(*) FILTER (a_to_b) AS ab
        FROM completed GROUP BY a, b
    ), directions AS (
        SELECT a AS station_no, b AS neighbor_station_no, ab AS outbound_count,
               total_count - ab AS inbound_count, total_count FROM pairs
        UNION ALL
        SELECT b, a, total_count - ab, ab, total_count FROM pairs
    )
    SELECT *, sum(total_count) OVER (PARTITION BY station_no)::BIGINT AS station_total,
           row_number() OVER (
               PARTITION BY station_no ORDER BY total_count DESC, neighbor_station_no
           ) AS rank
    FROM directions QUALIFY rank <= ?
"""

# 월별 중앙값을 평균내면 표본 수와 분포가 달라진다. 선정된 쌍의 전체 건에서 계산한다.
MAP_SQL = """
    WITH selected AS (
        SELECT DISTINCT least(station_no, neighbor_station_no) AS a,
                        greatest(station_no, neighbor_station_no) AS b FROM ranked
    ), durations AS (
        SELECT a, b, median(duration_s) / 60.0 AS median_duration_min
        FROM completed JOIN selected USING (a, b) GROUP BY a, b
    )
    SELECT ? AS apply_month, ? AS history_start, ? AS history_end,
           station_no, neighbor_station_no, outbound_count, inbound_count,
           total_count, station_total, total_count / station_total AS movement_ratio,
           median_duration_min, rank, rank <= ? AS is_default
    FROM ranked JOIN durations
      ON least(station_no, neighbor_station_no) = a
     AND greatest(station_no, neighbor_station_no) = b
    ORDER BY station_no, rank
"""


def build_month(db, work, month, history, inputs):
    """적용 월 1일 00시 KST 미만에 반납까지 끝난 이동만 선택한다."""
    files = [str(work / f"{m}.parquet") for m in history]
    cutoff = month.start_time.date().isoformat()
    db.read_parquet(files).filter(f"returned_month < DATE '{cutoff}'").create_view(
        "completed", replace=True
    )
    db.execute(RANK_SQL, [LIMIT])
    frame = db.execute(
        MAP_SQL, [str(month), history[0], history[-1], DEFAULT_LIMIT]
    ).df()
    completed = db.sql("SELECT count(*) FROM completed").fetchall()[0][0]
    # 각 이동은 양쪽 대여소의 분모에 한 번씩 들어가야 한다.
    if (
        frame.loc[frame["rank"] == 1, "station_total"].sum() != 2 * completed
        or frame.duplicated(["station_no", "neighbor_station_no"]).any()
        or frame.station_no.eq(frame.neighbor_station_no).any()
        or not (frame.outbound_count + frame.inbound_count).eq(frame.total_count).all()
        or frame.isna().any().any()
    ):
        raise ValueError(f"{month}: OD 키 또는 이동량 검증 실패")
    return frame, {
        "history_start": history[0],
        "history_end": history[-1],
        "history_months": len(history),
        "cutoff_exclusive_kst": f"{cutoff}T00:00:00",
        "completed_trips": completed,
        "pending_trips": sum(inputs[m].get("valid", 0) for m in history) - completed,
        "rows": len(frame),
        "mapped_stations": frame.station_no.nunique(),
        "default_rows": int(frame.is_default.sum()),
    }


def run(folder: Path, trips: Path, output: Path, from_month: str, to_month: str):
    """10분 실적과 같은 ZIP 판본을 사용하며 중간 파일은 로컬 임시 폴더에 둔다."""
    manifest = trips / "manifest.json"
    digest = checksum(manifest)
    info = json.loads(manifest.read_text(encoding="utf-8"))
    first, last = info["range"]
    if (
        info["region"] != "daejeon"
        or info["excluded_if_either_station"] != tashu_10min.INTERNAL
    ):
        raise ValueError("타슈 지역 또는 내부 대여소 제외 기준 불일치")
    if not first <= from_month <= to_month <= last:
        raise ValueError(f"적용 월은 {first}~{last} 범위에서 지정하세요.")
    if not (output / PENDING).exists() and (
        (output / "manifest.json").exists() or any(output.glob("*.parquet"))
    ):
        raise FileExistsError(
            f"기존 매핑이 있습니다. 새 출력 폴더를 지정하세요: {output}"
        )

    windows = {}
    for month in pd.period_range(from_month, to_month, freq="M"):
        start = max(pd.Period(first, freq="M"), month - HISTORY)
        windows[month] = [str(m) for m in pd.period_range(start, month - 1, freq="M")]
    needed = sorted({m for months in windows.values() for m in months})
    sources, _ = tashu_10min.select_sources(folder)
    archives = {}
    for m in needed:
        record = info["sources"].get(m)
        if (
            not record
            or m not in sources
            or (sources[m][1].name, sources[m][2])
            != (record["archive"], record["member"])
        ):
            raise ValueError(f"{m}: 원본 누락 또는 10분 집계와 판본 불일치")
        archive = sources[m][1]
        if archive not in archives:
            archives[archive] = checksum(archive)
            if archives[archive] != info["archive_sha256"][archive.name]:
                raise ValueError(f"{archive.name}: 타슈 원본 해시 불일치")

    report = {
        "region": "daejeon",
        "method": "od",
        "timezone": "Asia/Seoul",
        "from_month": from_month,
        "to_month": to_month,
        "history_months": HISTORY,
        "limit": LIMIT,
        "default_limit": DEFAULT_LIMIT,
        "source_url": info["source_url"],
        "rental_manifest_sha256": digest,
        "trip_checksums": {m: info["outputs"][m]["sha256"] for m in needed},
        "archive_sha256": {p.name: h for p, h in archives.items()},
        "script_sha256": checksum(Path(__file__)),
        "reader_sha256": checksum(Path(tashu_10min.__file__)),
        "excluded_ids": sorted(tashu_10min.INTERNAL),
        "citywide_no_rentals_12h_kst_half_open": info[
            "citywide_no_rentals_12h_kst_half_open"
        ],
        "point_in_time_verified": False,
        "note": "거래 발생 시각 기준 회고 분석. 당시 원본 공개 시점과 대여소 운영 여부는 미확인.",
        "no_history": [str(m) for m, h in windows.items() if not h],
        "inputs": {},
        "outputs": {},
    }
    with TemporaryDirectory(dir=scratch_root(), prefix="tashu-od-") as tmp:
        work = Path(tmp)
        result = work / "result"
        result.mkdir()
        with duckdb.connect(
            config={
                "threads": 4,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": str(work / "spill"),
            }
        ) as db:
            for i, m in enumerate(needed, 1):
                print(f"[원본 {i}/{len(needed)}] {m}", flush=True)
                report["inputs"][m] = stage_trips(
                    db, sources[m][1], info["sources"][m], m, work / f"{m}.parquet"
                )
            for month, history in windows.items():
                if not history:
                    continue
                frame, stats = build_month(db, work, month, history, report["inputs"])
                path = result / f"{month}.parquet"
                frame.to_parquet(path, index=False, compression="zstd")
                report["outputs"][path.name] = {**stats, "sha256": checksum(path)}
                print(
                    f"{month} 후보 {len(frame):,}건 · 기본 {stats['default_rows']:,}건",
                    flush=True,
                )
        if checksum(manifest) != digest or any(
            checksum(p) != h for p, h in archives.items()
        ):
            raise ValueError("처리 중 원본 또는 집계 기록이 변경되었습니다.")
        target = result / "manifest.json"
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(result.glob("*.parquet")), target],
            output,
            False,
            lock_name=".daejeon_od.lock",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="타슈 ZIP 원본 폴더")
    parser.add_argument(
        "--trips", type=Path, required=True, help="10분 집계 manifest가 있는 폴더"
    )
    parser.add_argument("--output", type=Path, required=True, help="새 OD 출력 폴더")
    parser.add_argument("--from-month", type=parse_month, required=True)
    parser.add_argument("--to-month", type=parse_month, required=True)
    run(**vars(parser.parse_args()))
