"""대전 타슈 모델 C의 관측 근거가 있는 구간별 대여·반납 정답을 생성한다."""

import argparse
import itertools
import json
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.daejeon_periods import SPLIT_END, split
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.training.build_targets import (
    RECORDED_TARGET_BASIS,
    write_recorded_targets,
)
from ai_backend.training.daejeon_policy import WEIGHT
from ai_backend.training.prediction_horizons import (
    DEFAULT_HORIZON,
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)

TARGETS = DEFAULT_HORIZON.target_columns


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def append_long_targets(db, short, output, start, end, *, policy="A"):
    """검증된 10분 칸 6개가 연속할 때만 합산한다. 앞 두 구간과 키가 달라도 보존한다."""
    markers = ""
    if policy != "A":
        factor = WEIGHT if policy == "C" else 1.0
        markers = f""", n::UTINYINT AS estimated_slots_60_120,
            CASE WHEN n=0 THEN 1.0 WHEN n>0 THEN {factor} END::FLOAT AS weight_60_120"""
    # t는 세 번째 구간의 시작이다. 원본과 V4 모두 대여소·10분 시각 키가 유일하다.
    db.execute(
        f"""
        COPY (
          WITH complete AS (
            SELECT station_no, t - INTERVAL '60 minutes' AS prediction_at_kst,
                   sum(rentals) OVER w AS r, sum(returns) OVER w AS b,
                   countif(estimated) OVER w AS n
            FROM eligible_slots
            WHERE t >= ?::DATE + INTERVAL '60 minutes'
              AND t < ?::DATE + INTERVAL '110 minutes'
              AND (NOT estimated OR ?)
            WINDOW w AS (PARTITION BY station_no ORDER BY t
                         RANGE BETWEEN CURRENT ROW AND INTERVAL '50 minutes' FOLLOWING)
            QUALIFY count(rentals) OVER w=6 AND count(returns) OVER w=6
          )
          SELECT station_no, prediction_at_kst, s.* EXCLUDE(station_no,prediction_at_kst),
                 r::BIGINT AS target_rental_60_120, b::BIGINT AS target_return_60_120
                 {markers}
          FROM read_parquet(?) s FULL OUTER JOIN complete USING(station_no,prediction_at_kst)
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """,
        [start, end, policy != "A", str(short), str(output)],
    )


def counts(db, path, horizon: PredictionHorizon):
    columns = horizon.target_columns
    fields = ", ".join(f"count({col}),countif({col}=0),avg({col})" for col in columns)
    complete = " AND ".join(f"{col} IS NOT NULL" for col in columns)
    # 기존 both_halves는 계속 첫 60분만 센다. 30분 구성에는 두 번째 구간이 없다.
    first_hour = "target_rental_0_30 IS NOT NULL AND target_rental_30_60 IS NOT NULL"
    row = db.execute(
        f"""
        SELECT count(*),count(distinct (station_no,prediction_at_kst)),
            countif({complete}), countif({first_hour if horizon.max_minutes >= 60 else "false"}),
            {fields} FROM read_parquet(?)
        """,
        [str(path)],
    ).fetchone()
    if row[0] != row[1]:
        raise ValueError("대여소·예측 시각 키 중복")
    return {
        "rows": row[0],
        "all_intervals": row[2],
        **({"all_three_windows": row[2]} if horizon.max_minutes == 120 else {}),
        **({"both_halves": row[3]} if horizon.max_minutes >= 60 else {}),
        "targets": {
            col: dict(
                zip(("valid", "zero", "mean"), row[4 + i * 3 : 7 + i * 3], strict=True)
            )
            for i, col in enumerate(columns)
        },
    }


def training_coverage(
    db, current, previous, targets, month_start, horizon: PredictionHorizon
):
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
    # 기록 기반 정답은 같은 구간의 대여·반납이 함께 유효하다.
    fields = ", ".join(
        f"count(target_rental_{lo}_{hi})" for lo, hi in horizon.intervals
    )
    by_hour = db.execute(
        f"""
        SELECT band,hour(prediction_at_kst),{fields}
        FROM read_parquet(?) JOIN bands USING(station_no) GROUP BY 1,2
    """,
        [str(targets)],
    ).fetchall()
    observed = {(band, hour): values for band, hour, *values in by_hour}
    names = ("valid_first", "valid_second", "valid_third")[: len(horizon.intervals)]
    empty = [0] * len(names)
    days = monthrange(month_start.year, month_start.month)[1]
    return [
        {
            "band": band,
            "hour": hour,
            "stations": n,
            "calendar_slots": n * days * 6,
            **dict(zip(names, observed.get((band, hour), empty), strict=True)),
        }
        for band, n in sorted(stations.items())
        for hour in range(24)
    ]


def stage_next_station_numbers(db, identities, period, blocked):
    """다음 달의 실기록을 이번 달 번호로 역매핑한다. 월별 ID는 일대일 검증을 거친다."""
    if split(str(period)) != split(str(period + 1)):
        raise ValueError("대전 정답에 다음 분할의 기록을 사용할 수 없습니다.")
    current = {key: number for number, key in identities[period].items() if number not in blocked}
    aliases = {
        number: current[key] for number, key in identities[period + 1].items()
        if key in current
    }
    db.execute(
        """CREATE OR REPLACE TEMP TABLE next_station_numbers AS
           SELECT unnest(?::VARCHAR[]) AS next_no, unnest(?::VARCHAR[]) AS current_no""",
        [list(aliases), list(aliases.values())],
    )


def build_month(
    db,
    month,
    current,
    following,
    previous,
    folder,
    input_meta,
    *,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
    identities=None, include_120m=False,
):
    start = date.fromisoformat(month + "-01")
    end = (start + timedelta(days=32)).replace(day=1)
    # 다음 분할의 첫 거래를 봐야 12시간을 채우는 공백은 소급 적용하지 않는다.
    if include_120m:
        horizon = PredictionHorizon(120)
    cutoff = SPLIT_END[split(month)]
    paths = [current] + (
        [following] if following and split(following.stem) == split(month) else []
    )
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE source_counts AS
        SELECT station_no,bucket_start_kst,rental_count,return_count
        FROM read_parquet(?) WHERE bucket_start_kst>=?::DATE
          AND bucket_start_kst < ?::DATE + ? * INTERVAL '1 minute'
          AND bucket_start_kst < ?::DATE
          AND NOT EXISTS (SELECT 1 FROM gaps WHERE bucket_start_kst>=lo AND bucket_start_kst<hi
                          AND lo + INTERVAL '12 hours' <= ?::DATE)
    """,
        [
            [str(p) for p in paths],
            start,
            end,
            horizon.next_month_minutes,
            cutoff,
            cutoff,
        ],
    )
    if identities is not None:
        # 원본 번호가 다른 장소에 재사용되면 기준판의 대여소와 연결하지 않는다.
        period = pd.Period(month)
        this_month = identities[period]
        prior = identities.get(period - 1, {})
        changed = [s for s, key in this_month.items() if prior.get(s, key) != key]
        if len(paths) > 1:
            stage_next_station_numbers(db, identities, period, changed)
            # 한 번에 변환해야 서로 번호를 맞바꾼 두 장소도 섞이지 않는다.
            db.execute(
                """CREATE OR REPLACE TEMP TABLE source_counts AS
                   SELECT station_no, bucket_start_kst, rental_count, return_count
                   FROM source_counts WHERE bucket_start_kst < ?::DATE
                   UNION ALL
                   SELECT current_no, bucket_start_kst, rental_count, return_count
                   FROM source_counts JOIN next_station_numbers ON station_no = next_no
                   WHERE bucket_start_kst >= ?::DATE""",
                [end, end],
            )
        db.execute(
            "DELETE FROM source_counts WHERE station_no IN (SELECT unnest(?::VARCHAR[]))",
            [changed],
        )
    folder.mkdir()
    target = folder / "targets.parquet"
    write_recorded_targets(db, start, end, target, horizon=horizon)
    details = {
        "month": month,
        "split": split(month),
        "gap_policy": "within_split",
        "region": "daejeon",
        "target_basis": RECORDED_TARGET_BASIS,
        "sources": {p.name: input_meta[p.stem]["sha256"] for p in paths},
        "sha256": checksum(target),
        **({"excluded_changed_ids": sorted(changed)} if identities is not None else {}),
        "target_horizon_minutes": horizon.max_minutes,
        "max_minutes": horizon.max_minutes,
        **counts(db, target, horizon),
    }
    save_json(folder / "manifest.json", details)
    quality = (
        training_coverage(db, current, previous, target, start, horizon)
        if split(month) == "train"
        else []
    )
    return details, quality


def run(trips: Path, output: Path, *, max_minutes: int = DEFAULT_HORIZON.max_minutes):
    horizon = PredictionHorizon(max_minutes)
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
        "max_minutes": horizon.max_minutes,
        "target_columns": horizon.target_columns,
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
    identities = None
    if (trips.parent / "station_identity_v1/station_identity.parquet").is_file():
        from ai_backend.preprocessing import daejeon_rekey

        identity = trips.parent / "station_identity_v1/station_identity.parquet"
        release = trips.parent / "station_rekey_v1/manifest.json"
        identity_info = daejeon_rekey.read(release)
        if any(
            identity_info["trip_checksums"].get(m) != source["outputs"][m]["sha256"]
            for m in months
        ):
            raise ValueError("대전 실적과 내부 ID의 판본이 다릅니다.")
        identities = daejeon_rekey.identities(
            identity, expected_hash=identity_info["identity_sha256"]
        )
        report["identity_sha256"] = identity_info["identity_sha256"]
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
                horizon=horizon,
                identities=identities,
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
    parser.add_argument(
        "--max-minutes",
        type=int,
        choices=SUPPORTED_HORIZONS,
        default=DEFAULT_HORIZON.max_minutes,
        help="정답의 최대 예측 시간(분). 기존 결과와 다른 새 출력 경로를 사용하세요.",
    )
    run(**vars(parser.parse_args()))
