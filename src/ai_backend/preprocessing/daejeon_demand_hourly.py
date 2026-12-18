"""대전 DC 실험용 10분 판정표를 정각별 V0·V3·V4 이용량으로 집계한다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_rental_status import history_start
from ai_backend.preprocessing.publication import PENDING, PUBLISH_LOCK
from ai_backend.preprocessing.rental_10min import parse_month, publish
from ai_backend.scratch import scratch_root

VERSIONS = ("V0", "V3", "V4")

# 실제 기록은 두 버전이 같고 V4는 V3의 추정 조건에 활동일 조건을 더한다.
# 추정치는 항상 0이므로 두 방향의 합계는 한 번만 구하고 버전별 유효성만 구분한다.
HOURLY_SQL = """
WITH slots AS (
    SELECT station_no, bucket_start_kst AS t, status_v3 AS s3, status_v4 AS s4,
           rental_count_v3 AS r3, return_count_v3 AS b3,
           rental_count_v4 AS r4, return_count_v4 AS b4
    FROM read_parquet(?)
), hours AS (
    SELECT station_no, date_trunc('hour', t) AS hour_start_kst,
           count(*) AS n, bit_or(1 << (minute(t)::INT // 10)) AS positions,
           bool_and((t = time_bucket(INTERVAL '10 minutes', t) AND (
               (s3 = 'observed' AND s4 = 'observed'
                AND r3 = r4 AND b3 = b4 AND r3 >= 0 AND b3 >= 0 AND (r3 > 0 OR b3 > 0))
               OR (s3 = 'estimated_zero' AND r3 = 0 AND b3 = 0 AND (
                   (s4 = 'estimated_zero' AND r4 = 0 AND b4 = 0) OR
                   (s4 = 'unknown' AND r4 IS NULL AND b4 IS NULL)))
               OR (s3 = 'unknown' AND s4 = 'unknown'
                   AND r3 IS NULL AND b3 IS NULL AND r4 IS NULL AND b4 IS NULL)
           )) IS TRUE) AS consistent,
           sum(r3)::BIGINT AS rentals, sum(b3)::BIGINT AS returns_count,
           count(*) FILTER (s3 = 'observed')::UTINYINT AS recorded_slots,
           count(*) FILTER (s3 = 'estimated_zero')::UTINYINT AS estimated_zero_slots_v3,
           count(*) FILTER (s4 = 'estimated_zero')::UTINYINT AS estimated_zero_slots_v4,
           count(*) FILTER (s3 = 'unknown')::UTINYINT AS unknown_slots_v3,
           count(*) FILTER (s4 = 'unknown')::UTINYINT AS unknown_slots_v4
    FROM slots GROUP BY station_no, hour_start_kst
)
SELECT station_no, hour_start_kst,
       CASE WHEN recorded_slots = 6 THEN rentals END AS rental_count_v0,
       CASE WHEN recorded_slots = 6 THEN returns_count END AS return_count_v0,
       CASE WHEN unknown_slots_v3 = 0 THEN rentals END AS rental_count_v3,
       CASE WHEN unknown_slots_v3 = 0 THEN returns_count END AS return_count_v3,
       CASE WHEN unknown_slots_v4 = 0 THEN rentals END AS rental_count_v4,
       CASE WHEN unknown_slots_v4 = 0 THEN returns_count END AS return_count_v4,
       recorded_slots, estimated_zero_slots_v3, estimated_zero_slots_v4,
       unknown_slots_v3, unknown_slots_v4
FROM hours
WHERE CASE
    WHEN n <> 6 OR positions IS DISTINCT FROM 63 THEN error('10분 칸 누락 또는 중복')
    WHEN NOT consistent THEN error('10분 시각 또는 상태와 건수 불일치')
    ELSE true END
ORDER BY station_no, hour_start_kst
"""


def build_month(db, source, target, month, entry, expected):
    """월 경계와 전체 대여소·시간 수를 검사하고 3단계의 유효 시간 수와 대조한다."""
    cutoff = (month + 1).start_time.isoformat()
    rows = entry["stations"] * month.days_in_month * 24
    if entry["cutoff_exclusive_kst"] != cutoff or entry["rows"] != rows * 6:
        raise ValueError(f"{month}: 10분 판정표의 마감 시각 또는 행 수 불일치")
    if checksum(source) != entry["sha256"]:
        raise ValueError(f"{month}: 10분 판정표 해시 불일치")
    db.sql(HOURLY_SQL, params=[str(source)]).write_parquet(
        str(target), compression="zstd"
    )
    result = db.execute(
        """
        SELECT count(*), count(DISTINCT station_no),
               count(*) FILTER (station_no IS NULL OR NOT regexp_full_match(station_no,'ST[0-9]+')
                  OR strftime(hour_start_kst,'%Y-%m') IS DISTINCT FROM ?),
               count(rental_count_v0), count(rental_count_v3), count(rental_count_v4),
               count(*) FILTER (estimated_zero_slots_v3 = 6),
               count(*) FILTER (estimated_zero_slots_v4 = 6)
        FROM read_parquet(?)
        """,
        [str(month), str(target)],
    ).fetchall()[0]
    if result[:3] != (rows, entry["stations"], 0):
        raise ValueError(f"{month}: 대여소·시간 키 또는 월 범위 불일치")
    complete = dict(zip(VERSIONS, result[3:6], strict=True))
    if complete != expected:
        raise ValueError(f"{month}: 3단계 유효 시간 불일치 {complete} / {expected}")
    return {
        "rows": rows,
        "stations": entry["stations"],
        "cutoff_exclusive_kst": cutoff,
        "complete_hours": complete,
        "all_estimated_hours": {"V3": result[6], "V4": result[7]},
        "input_sha256": entry["sha256"],
        **({"month_end_gaps": entry["month_end_gaps"]} if "month_end_gaps" in entry else {}),
        "sha256": checksum(target),
    }


def run(status: Path, output: Path, from_month: str, to_month: str):
    manifest = status / "manifest.json"
    digest = checksum(manifest)
    info = json.loads(manifest.read_text(encoding="utf-8"))
    first, last = info["range"]
    if (
        info["region"] != "daejeon"
        or info["timezone"] != "Asia/Seoul"
        or not first <= from_month <= to_month <= last
    ):
        raise ValueError("대전 10분 판정표의 지역·시간대·요청 월을 확인하세요.")
    if (
        not (output / PENDING).exists()
        and output.exists()
        and any(
            p.name not in {PUBLISH_LOCK, ".daejeon_hourly.lock"}
            for p in output.iterdir()
        )
    ):
        raise FileExistsError(f"새 출력 폴더를 지정하세요: {output}")
    comparison = status / "comparison.csv"
    if checksum(comparison) != info["reports"][comparison.name]:
        raise ValueError("3단계 비교표 해시 불일치")
    counts = pd.read_csv(comparison).groupby(["month", "version"]).complete_hours.sum()
    report = {
        "region": "daejeon",
        "timezone": "Asia/Seoul",
        "range": [from_month, to_month],
        "keys": ["station_no", "hour_start_kst"],
        "unit": "건",
        "purpose": "거래 월 다음 달부터 DC 이웃 선정 실험에만 사용. 온라인 피처와 정답에 사용 금지.",
        "point_in_time_verified": False,
        "input_manifest_sha256": digest,
        "script_sha256": checksum(Path(__file__)),
        "outputs": {},
    }
    months = pd.period_range(from_month, to_month, freq="M")
    with (
        TemporaryDirectory(dir=scratch_root()) as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": str(Path(tmp) / "spill"),
            }
        ) as db,
    ):
        work = Path(tmp)
        for i, month in enumerate(months, 1):
            name = f"{month}.parquet"
            if name not in info["outputs"] or any(
                (str(month), v) not in counts for v in VERSIONS
            ):
                raise ValueError(f"{month}: 3단계 판정표 또는 비교 기록 누락")
            expected = {v: int(counts.loc[str(month), v]) for v in VERSIONS}
            result = build_month(
                db, status / name, work / name, month, info["outputs"][name], expected
            )
            # 판정에 쓴 과거 월도 함께 전달합니다. 기존 3단계 보고서는 inputs에서 복원합니다.
            recorded = info["outputs"][name].get("trip_checksums")
            original = info.get("inputs", {})
            if recorded is None:
                first_input = str(history_start(month).to_period("M"))
                recorded = {
                    m: h for m, h in original.items() if first_input <= m <= str(month)
                }
            if not recorded.get(str(month)) or any(
                original.get(m) != h or m > str(month) for m, h in recorded.items()
            ):
                raise ValueError(f"{month} 판정표의 거래 판본을 확인하세요.")
            result["trip_checksums"] = recorded
            report["outputs"][name] = result
            print(
                f"[{i}/{len(months)}] {month} {result['rows']:,}행 · {expected}",
                flush=True,
            )
        if (
            checksum(manifest) != digest
            or checksum(comparison) != info["reports"][comparison.name]
            or any(
                checksum(status / name) != item["input_sha256"]
                for name, item in report["outputs"].items()
            )
        ):
            raise ValueError("집계 중 입력이 변경되었습니다.")
        target = work / "manifest.json"
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), target],
            output,
            False,
            lock_name=".daejeon_hourly.lock",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status", type=Path, required=True, help="3단계 10분 판정표 폴더"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="새 시간별 집계 폴더"
    )
    parser.add_argument("--from-month", type=parse_month, required=True)
    parser.add_argument("--to-month", type=parse_month, required=True)
    run(**vars(parser.parse_args()))
