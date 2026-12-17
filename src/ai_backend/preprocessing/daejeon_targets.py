"""대전 타슈 모델 C의 관측 근거가 있는 30분 정답 네 개를 생성한다."""

import argparse
import itertools
import json
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.training.build_targets import (
    RECORDED_TARGET_BASIS,
    write_recorded_targets,
)
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON

TARGETS = DEFAULT_HORIZON.target_columns


def split(month):
    if month < "2025-07":
        return "train"
    if month < "2026-01":
        return "validation"
    if month < "2026-07":
        return "test"
    return "reserve"


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def counts(db, path):
    # 네 타깃은 개별적으로 표본 수, 0건 수와 평균을 남긴다.
    fields = ", ".join(f"count({col}),countif({col}=0),avg({col})" for col in TARGETS)
    row = db.execute(
        f"""
        SELECT count(*),count(distinct (station_no,prediction_at_kst)),
            countif(target_rental_0_30 IS NOT NULL AND target_rental_30_60 IS NOT NULL),
            {fields} FROM read_parquet(?)
        """,
        [str(path)],
    ).fetchone()
    if row[0] != row[1]:
        raise ValueError("대여소·예측 시각 키 중복")
    return {
        "rows": row[0],
        "both_halves": row[2],
        "targets": {
            col: dict(
                zip(("valid", "zero", "mean"), row[3 + i * 3 : 6 + i * 3], strict=True)
            )
            for i, col in enumerate(TARGETS)
        },
    }


def training_coverage(db, current, previous, targets, month_start):
    """분모는 해당 월 실적 또는 정답이 있는 ID의 달력상 10분 시각 수다."""
    db.execute("CREATE OR REPLACE TEMP TABLE prior(station_no VARCHAR, daily DOUBLE)")
    if previous:
        days = monthrange(int(previous.stem[:4]), int(previous.stem[5:]))[1]
        db.execute(
            """
            INSERT INTO prior SELECT station_no,sum(rental_count+return_count)/?
            FROM read_parquet(?) GROUP BY station_no
        """,
            [days, str(previous)],
        )
    # 현재 월의 관측 ID는 진단 분모 산출에만 사용한다.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE bands AS
        SELECT station_no, CASE WHEN daily IS NULL THEN 'unknown'
            WHEN daily<10 THEN 'under_10' WHEN daily<50 THEN '10_to_under_50'
            ELSE '50_or_more' END AS band
        FROM (SELECT station_no FROM read_parquet(?) UNION SELECT station_no FROM read_parquet(?))
        LEFT JOIN prior USING(station_no)
    """,
        [str(current), str(targets)],
    )
    stations = dict(
        db.execute("SELECT band,count(*) FROM bands GROUP BY band").fetchall()
    )
    by_hour = db.execute(
        """
        SELECT band,hour(prediction_at_kst),count(target_rental_0_30),count(target_rental_30_60)
        FROM read_parquet(?) JOIN bands USING(station_no) GROUP BY 1,2
    """,
        [str(targets)],
    ).fetchall()
    observed = {(band, hour): (a, b) for band, hour, a, b in by_hour}
    days = monthrange(month_start.year, month_start.month)[1]
    return [
        {
            "band": band,
            "hour": hour,
            "stations": n,
            "calendar_slots": n * days * 6,
            "valid_first": observed.get((band, hour), (0, 0))[0],
            "valid_second": observed.get((band, hour), (0, 0))[1],
        }
        for band, n in sorted(stations.items())
        for hour in range(24)
    ]


def build_month(db, month, current, following, previous, folder, input_meta):
    start = date.fromisoformat(month + "-01")
    end = (start + timedelta(days=32)).replace(day=1)
    # 다음 분할의 첫 거래를 봐야 12시간을 채우는 공백은 소급 적용하지 않는다.
    cutoff = {
        "train": date(2025, 7, 1),
        "validation": date(2026, 1, 1),
        "test": date(2026, 7, 1),
        "reserve": date.max,
    }[split(month)]
    # 같은 분할일 때만 다음 달 첫 50분을 사용한다. 반개구간 끝이
    # 경계와 정확히 같으면 세 칸 모두 현재 분할에 있어 정답이 유효하다.
    paths = [current] + (
        [following] if following and split(following.stem) == split(month) else []
    )
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE source_counts AS
        SELECT station_no,bucket_start_kst,rental_count,return_count
        FROM read_parquet(?) WHERE bucket_start_kst>=?::DATE
          AND bucket_start_kst < ?::DATE + INTERVAL '50 minutes'
          AND NOT EXISTS (SELECT 1 FROM gaps WHERE bucket_start_kst>=lo AND bucket_start_kst<hi
                          AND lo + INTERVAL '12 hours' <= ?::DATE)
    """,
        [[str(p) for p in paths], start, end, cutoff],
    )
    folder.mkdir()
    target = folder / "targets.parquet"
    write_recorded_targets(db, start, end, target)
    details = {
        "month": month,
        "split": split(month),
        "gap_policy": "within_split",
        "region": "daejeon",
        "target_basis": RECORDED_TARGET_BASIS,
        "sources": {p.name: input_meta[p.stem]["sha256"] for p in paths},
        "sha256": checksum(target),
        **counts(db, target),
    }
    save_json(folder / "manifest.json", details)
    quality = (
        training_coverage(db, current, previous, target, start)
        if split(month) == "train"
        else []
    )
    return details, quality


def run(trips: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"새 버전 경로를 지정하세요: {output}")
    manifest = trips / "manifest.json"
    digest = checksum(manifest)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    months = sorted(source["outputs"])
    if (
        not months
        or source["range"] != [months[0], months[-1]]
        or source["region"] != "daejeon"
        or set(source["excluded_if_either_station"]) != set(INTERNAL)
    ):
        raise ValueError("대전 입력 기간 또는 제외 기준 오류")
    paths = [trips / f"{month}.parquet" for month in months]
    versions = file_versions(tuple(paths))
    for earlier, later in itertools.pairwise(months):
        next_month = (
            date.fromisoformat(earlier + "-01") + timedelta(days=32)
        ).strftime("%Y-%m")
        if next_month != later:
            raise ValueError("입력 월 누락")
    report = {
        "region": "daejeon",
        "range": source["range"],
        "target_basis": RECORDED_TARGET_BASIS,
        "unit": "건",
        "keys": ["station_no", "prediction_at_kst"],
        "input_manifest_sha256": digest,
        "script_sha256": checksum(Path(__file__)),
        "target_writer_sha256": checksum(
            Path(__file__).parents[1] / "training/build_targets.py"
        ),
        "gaps_kst_half_open": source["citywide_no_rentals_12h_kst_half_open"],
        "excluded_ids": sorted(INTERNAL),
        "outputs": {},
    }
    quality = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    # 완성된 버전 전체를 같은 볼륨에서 한 번에 게시한다.
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        work = Path(tmp) / "version"
        work.mkdir()
        db.execute("CREATE TEMP TABLE gaps(lo TIMESTAMP,hi TIMESTAMP)")
        if report["gaps_kst_half_open"]:
            db.executemany(
                "INSERT INTO gaps VALUES (?,?)", report["gaps_kst_half_open"]
            )
        for month, path in zip(months, paths, strict=True):
            validate_month(db, path, month, source["outputs"][month])
        for i, month in enumerate(months):
            details, coverage = build_month(
                db,
                month,
                paths[i],
                paths[i + 1] if i + 1 < len(paths) else None,
                paths[i - 1] if i else None,
                work / month,
                source["outputs"],
            )
            report["outputs"][month] = details
            if coverage:
                quality[month] = coverage
            print(
                f"[{i + 1}/{len(months)}] {month} · {details['rows']:,}행", flush=True
            )
        save_json(work / "training_coverage.json", quality)
        report["coverage_sha256"] = checksum(work / "training_coverage.json")
        if file_versions(tuple(paths)) != versions or checksum(manifest) != digest:
            raise ValueError("처리 중 입력 변경")
        save_json(work / "manifest.json", report)
        work.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
