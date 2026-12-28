"""서울 모델 C의 고정 실측 평가셋. 모델이나 모델의 정답 파일은 읽지 않는다."""

import argparse
import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow.parquet as pq

from ai_backend.core import settings as storage_settings
from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, code_version
from ai_backend.features.monthly_inputs import station_query
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.features.rental_windows import load_counts
from ai_backend.local_job import local_job
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.storage.inputs import comparable_sources, input_path
from ai_backend.training.build_targets import write_recorded_targets
from ai_backend.training.inventory_benchmarks import PERIODS, load_history
from ai_backend.training.model_c_data import month_end
from ai_backend.training.prediction_horizons import PredictionHorizon

HORIZON = PredictionHorizon(120)
ROOT = storage_settings.EVALUATION
VERSION = "seoul-q04-v1"
KEYS = "station_no, prediction_at_kst"
FLAGS = (
    *HORIZON.targets,
    "inventory_60",
    "inventory_120",
    "inventory_common_60",
    "inventory_common_120",
)
STATION = Path("processed/bike/seoul/station/station_weather_grid_snapshots.csv")


def check_period(train_start, start, end):
    for month in (train_start, start, end):
        try:
            value = date.fromisoformat(f"{month}-01")
        except ValueError:
            raise ValueError("Q04 기간은 YYYY-MM 형식으로 입력하세요.") from None
        if value.isoformat()[:7] != month or not 1900 <= value.year <= 9998:
            raise ValueError("Q04 기간은 YYYY-MM 형식으로 입력하세요.")
    if train_start >= start:
        raise ValueError("이용량 집계 시작 월은 평가 시작 월보다 앞서야 합니다.")
    if start > end:
        raise ValueError("평가 월 순서를 확인하세요.")


def months_between(start, end):
    first = date.fromisoformat(start + "-01")
    last = date.fromisoformat(end + "-01")
    if first > last:
        raise ValueError("평가 월 순서를 확인하세요.")
    months = []
    while first <= last:
        months.append(first.isoformat()[:7])
        first = month_end(months[-1])
    return months


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )


def station_usage(db, paths):
    # 원본에 거래가 한 건 이상 있는 날짜만 분모에 포함한다. 미관측 일자를 0일로 세지 않는다.
    db.execute(
        """
        CREATE TEMP TABLE usage AS
        WITH daily AS (
            SELECT ltrim(trim(station_no::VARCHAR),'0') station_no,
                   bucket_start_kst::DATE AS day_kst, sum(rental_count+return_count) volume
            FROM read_parquet(?) WHERE bucket_start_kst >= ?::DATE AND bucket_start_kst < ?::DATE
            GROUP BY 1,2 HAVING sum(rental_count+return_count)>0
        )
        SELECT station_no,avg(volume) AS daily_volume FROM daily GROUP BY 1
    """,
        [[str(p) for p in paths], paths[0].stem + "-01", month_end(paths[-1].stem)],
    )
    low, high = db.execute(
        "SELECT quantile_cont(daily_volume,0.25),quantile_cont(daily_volume,0.75) FROM usage"
    ).fetchone()
    if low is None:
        raise ValueError("학습 기간의 거래 이력이 없습니다.")
    db.execute("""ALTER TABLE usage ADD COLUMN usage_group VARCHAR""")
    db.execute(
        """UPDATE usage SET usage_group=CASE WHEN ?=? THEN 'normal'
        WHEN daily_volume<=? THEN 'low' WHEN daily_volume>=? THEN 'high' ELSE 'normal' END""",
        [low, high, low, high],
    )
    return {
        "low_max": low,
        "high_min": high,
        "ties": "inclusive; equal thresholds: normal",
        "denominator": "days_with_positive_volume",
        "unseen": "unknown",
    }


def prepare_inventory(db, files, start, end, cutoff, rentals, evidence):
    # 월말에는 검증 기간 안의 다음 달 00시·01시만 참조한다.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE observed AS
        SELECT ltrim(trim(station_no::VARCHAR),'0') station_no, observed_at_kst AS ts,
            CASE WHEN min(stock_count)=max(stock_count) THEN max(stock_count) END stock
        FROM read_parquet(?) WHERE observed_at_kst>=? AND observed_at_kst<? AND stock_count>=0
          AND observed_at_kst=date_trunc('hour',observed_at_kst)
        GROUP BY 1,2
    """,
        [
            [str(p) for p in files],
            start,
            min(
                datetime.combine(cutoff, datetime.min.time()),
                datetime.combine(end, datetime.min.time()) + timedelta(hours=2),
            ),
        ],
    )
    conflicts = db.execute(
        "SELECT count(*) FROM observed WHERE stock IS NULL AND ts<?", [end]
    ).fetchone()[0]
    for minutes in (60, 120):
        if not load_history(db, rentals, start, evidence=evidence, minutes=minutes):
            raise ValueError("B02 계산에 필요한 직전 56일 자료가 없습니다.")
        db.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE pairs_{minutes} AS
            SELECT a.station_no,a.ts AS prediction_at_kst,a.stock AS current_stock,
                   b.stock AS actual_{minutes}, h.net_returns AS net_{minutes}
            FROM observed a JOIN observed b ON a.station_no=b.station_no
                AND b.ts=a.ts+INTERVAL '{minutes} minutes'
            LEFT JOIN inventory_history h ON a.station_no=h.station_no
                AND isodow(a.ts)=h.weekday AND hour(a.ts)=h.hour
            WHERE a.ts<? AND a.stock IS NOT NULL AND b.stock IS NOT NULL
        """,
            [end],
        )
    db.execute("""
        CREATE OR REPLACE TEMP TABLE stock_pairs AS
        SELECT station_no,prediction_at_kst,coalesce(a.current_stock,b.current_stock) current_stock,
            actual_60,net_60,actual_120,net_120
        FROM pairs_60 a FULL JOIN pairs_120 b USING(station_no,prediction_at_kst)
    """)
    return conflicts


def write_keys(db, station, start, end, targets, output):
    # 데이터셋 조합 C와 같은 기준판 및 게시 다음 날 규칙으로 전체 대여소 × 10분 키를 만든다.
    db.execute(
        "CREATE OR REPLACE TEMP TABLE active_days AS "
        + station_query()
        + """
        , days AS (SELECT day_kst,snapshot_month FROM range(?::DATE, ?::DATE, INTERVAL '1 day') t(day_kst)
            ASOF JOIN snapshots ON day_kst>=available_on)
        SELECT station_no, day_kst FROM days JOIN stations USING(snapshot_month)
        WHERE nullif(station_no,'') IS NOT NULL
    """,
        [str(station), start, end],
    )
    n, days = db.execute(
        "SELECT count(*),count(DISTINCT day_kst) FROM active_days"
    ).fetchone()
    if (
        days != (end - start).days
        or db.execute(
            "SELECT 1 FROM active_days GROUP BY station_no,day_kst HAVING count(*)>1 LIMIT 1"
        ).fetchone()
    ):
        raise ValueError("기준판 키 중복 또는 대여소 기준일 누락")
    stations = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT station_no FROM active_days ORDER BY 1"
        ).fetchall()
    ]
    flow = ", ".join(
        f"target_{t} IS NOT NULL AS {t}, target_{t}" for t in HORIZON.targets
    )
    # 전체 월을 한꺼번에 정렬하면 메모리가 급증하므로 대여소 순서대로 나눠 쓴다.
    writer = None
    try:
        for i in range(0, len(stations), 160):
            lo, hi = stations[i], stations[min(i + 159, len(stations) - 1)]
            batches = db.sql(
                f"""
                WITH candidates AS (
                    SELECT station_no,day_kst+slot*INTERVAL '10 minutes' AS prediction_at_kst
                    FROM active_days CROSS JOIN range(144) t(slot)
                    WHERE station_no BETWEEN ? AND ?
                )
                SELECT station_no,prediction_at_kst,coalesce(usage_group,'unknown') usage_group,
                    actual_60 IS NOT NULL AS inventory_60, actual_120 IS NOT NULL AS inventory_120,
                    net_60 IS NOT NULL AS inventory_common_60,net_120 IS NOT NULL AS inventory_common_120,
                    current_stock,actual_60,actual_120,net_60,net_120,{flow}
                FROM candidates LEFT JOIN usage USING(station_no)
                LEFT JOIN (SELECT * FROM stock_pairs WHERE station_no BETWEEN ? AND ?) p USING({KEYS})
                LEFT JOIN (SELECT * FROM read_parquet(?) WHERE station_no BETWEEN ? AND ?) y USING({KEYS})
                ORDER BY station_no,prediction_at_kst
            """,
                params=[lo, hi, lo, hi, str(targets), lo, hi],
            ).to_arrow_reader(100_000)
            if writer is None:
                writer = pq.ParquetWriter(output, batches.schema, compression="zstd")
            for batch in batches:
                writer.write_batch(batch)
    finally:
        if writer:
            writer.close()
    return n * 144


def audit(db, path, expected):
    # 각 행의 두 정수 키를 리틀엔디언으로 고정한다. Parquet 압축 방식과 무관하게 비교할 수 있다.
    digest = sha256()
    previous = None
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["station_no", "prediction_at_kst"]
    ):
        stations = batch.column(0).to_numpy(zero_copy_only=False)
        times = batch.column(1).to_numpy().astype("datetime64[us]").astype("<i8")
        if previous and previous >= (stations[0], times[0]):
            raise ValueError("평가 키 중복 또는 정렬 오류")
        if np.any(stations[1:] < stations[:-1]) or np.any(
            (stations[1:] == stations[:-1]) & (times[1:] <= times[:-1])
        ):
            raise ValueError("평가 키 중복 또는 정렬 오류")
        previous = stations[-1], times[-1]
        digest.update(
            np.column_stack((stations.astype("<i8"), times)).astype("<i8").tobytes()
        )
        count += len(stations)
    if count != expected:
        raise ValueError("예상한 대여소·시각 수와 저장된 행 수가 다릅니다.")
    counts = ", ".join(f"count(*) FILTER(WHERE {k}) AS {k}" for k in FLAGS)
    values = db.execute(
        f"SELECT {counts}, count(*) FILTER (WHERE minute(prediction_at_kst)=0) FROM read_parquet(?)",
        [str(path)],
    ).fetchone()
    return {
        "rows": count,
        "duplicates": 0,
        "key_sha256": digest.hexdigest(),
        "sha256": checksum(path),
        "counts": dict(zip(FLAGS, values[:-1])),
        "hourly_candidates": values[-1],
        "excluded_stock": {
            str(m): values[-1] - values[FLAGS.index(f"inventory_{m}")]
            for m in (60, 120)
        },
    }


@local_job()
def build_q04(
    drive: Path,
    output: Path = ROOT,
    *,
    train_start="2025-01",
    start="2025-07",
    end="2025-12",
    progress=print,
):
    check_period(train_start, start, end)
    months = months_between(start, end)
    before = date.fromisoformat(start + "-01")
    prior = months_between(train_start, (before - timedelta(days=1)).isoformat()[:7])
    cutoff = month_end(end)
    rentals = input_path(drive, "processed/bike/seoul/rental_10min")
    inventory = input_path(drive, "processed/bike/seoul/inventory")
    flow_files = {
        m: rentals / f"{m}.parquet"
        for m in months_between(
            min(train_start, (before - timedelta(days=56)).isoformat()[:7]), end
        )
    }
    stock_files = {m: inventory / f"{m}.parquet" for m in months}
    evidence = tuple(input_path(drive, p) for p in TARGET_EVIDENCE_FILES)
    evidence = evidence if all(p.is_file() for p in evidence) else None
    paths = [
        input_path(drive, STATION),
        *flow_files.values(),
        *stock_files.values(),
        *(evidence or ()),
    ]
    if missing := [str(p.relative_to(drive)) for p in paths if not p.is_file()]:
        raise ValueError("Q04 입력 누락 · " + ", ".join(missing))

    def inputs():
        # v1은 입력 키가 평가셋 ID에 포함된다. 실제 파일은 이동한 위치에서 읽되
        # ID 계산 전에 기존 판독기도 지원하는 서울 논리 경로로 기록한다.
        return comparable_sources(
            {p.relative_to(drive).as_posix(): checksum(p) for p in paths}
        )

    meta = {
        "version": VERSION,
        "months": months,
        "usage_months": prior,
        "cutoff_exclusive": str(cutoff),
        "inputs": inputs(),
        "periods": PERIODS,
        "sort": KEYS,
        "basis": "recorded_only",
        "code": code_version(),
        "generated_at": datetime.now().astimezone().isoformat(),
        "files": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".building-") as temp:
        scratch = Path(temp)
        folder = scratch / "set"
        folder.mkdir()
        with duckdb.connect(
            config={
                "temp_directory": str(scratch / "tmp"),
                "threads": 2,
                "memory_limit": duckdb_memory_limit(),
                "preserve_insertion_order": False,
            }
        ) as db:
            meta["usage"] = station_usage(db, [flow_files[m] for m in prior])
            for i, month in enumerate(months):
                progress(f"{month} · 공통 평가 키 생성 중 ({i + 1}/{len(months)})")
                first = date.fromisoformat(month + "-01")
                following = month_end(month)
                files = months[i : i + 2]
                dest = folder / month
                dest.mkdir()
                targets = scratch / f"{month}.parquet"
                db.execute(
                    "DROP TABLE IF EXISTS source_counts; DROP TABLE IF EXISTS source_months"
                )
                load_counts(
                    db,
                    [flow_files[m] for m in files],
                    first,
                    min(
                        datetime.combine(following, datetime.min.time())
                        + timedelta(minutes=110),
                        datetime.combine(cutoff, datetime.min.time()),
                    ),
                )
                write_recorded_targets(db, first, following, targets, horizon=HORIZON)
                conflicts = prepare_inventory(
                    db,
                    [stock_files[m] for m in files],
                    first,
                    following,
                    cutoff,
                    rentals,
                    evidence,
                )
                path = dest / "keys.parquet"
                expected = write_keys(
                    db, input_path(drive, STATION), first, following, targets, path
                )
                stats = audit(db, path, expected)
                stats["stock_conflicts"] = conflicts
                meta["files"][month] = stats
                progress(f"{month} · {expected:,}행 검사 완료")
        if inputs() != meta["inputs"]:
            raise ValueError("생성 중 입력 파일이 바뀌었습니다. 다시 생성하세요.")
        set_id = identity(meta)
        for month in months:
            dump(
                folder / month / "manifest.json",
                {
                    **meta,
                    "id": set_id,
                    "month": month,
                    "files": {month: meta["files"][month]},
                },
            )
        dump(folder / "manifest.json", {**meta, "id": set_id})
        final = output / set_id
        if final.exists():
            verify(final)
        else:
            commit_directory(folder, final)
        return final


def identity(meta):
    stable = {k: v for k, v in meta.items() if k not in ("id", "generated_at", "code")}
    return (
        "seoul-q04-"
        + sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:20]
    )


def read_manifest(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (
        meta["version"] != VERSION
        or meta["id"] != folder.name
        or identity(meta) != folder.name
    ):
        raise ValueError("공통 평가셋의 ID 또는 버전이 일치하지 않습니다.")
    months = meta["months"]
    if (
        not months
        or months != months_between(months[0], months[-1])
        or set(months) != set(meta["files"])
        or meta["basis"] != "recorded_only"
        or meta["cutoff_exclusive"] != str(month_end(months[-1]))
        or meta["periods"] != {k: list(v) for k, v in PERIODS.items()}
    ):
        raise ValueError("Q04 평가 기간 또는 실측 기준이 올바르지 않습니다.")
    return meta


def verify(folder):
    meta = read_manifest(folder)
    for month in meta["months"]:
        monthly = json.loads(
            (folder / month / "manifest.json").read_text(encoding="utf8")
        )
        if monthly != {**meta, "month": month, "files": {month: meta["files"][month]}}:
            raise ValueError(f"{month} 평가 명세가 변경됐습니다.")
        if checksum(folder / month / "keys.parquet") != meta["files"][month]["sha256"]:
            raise ValueError(f"{month} 평가 키 파일이 변경됐습니다.")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="서울 Q04 고정 실측 표본 생성")
    parser.add_argument("drive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--train-start", default="2025-01", help="이용량 그룹 산정 시작 월")
    parser.add_argument("--start", default="2025-07", help="평가 시작 월")
    parser.add_argument("--end", default="2025-12", help="평가 종료 월 포함")
    args = parser.parse_args(argv)
    try:
        print(build_q04(**vars(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
