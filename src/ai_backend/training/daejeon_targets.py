"""대전 월별 정답 A·B·C. 기존 두 구간을 보존하고 60~120분을 독립 집계한다."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ai_backend.features.daejeon_monthly import manifest, recorded_months, source_path
from ai_backend.features.daejeon_periods import SPLIT_END, split
from ai_backend.preprocessing import daejeon_rekey as rekey
from ai_backend.preprocessing import daejeon_rental_status as status
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.preprocessing.daejeon_targets import (
    append_long_targets,
    stage_next_station_numbers,
)
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.training.daejeon_policy import BASES, WEIGHT
from ai_backend.training.prediction_horizons import PredictionHorizon

LONG_HORIZON = PredictionHorizon(120)

def policy_inputs(root, inputs, policy="B"):
    """구 버전 DC 중간 산출물은 사용하지 않고 같은 판본의 10분 실적에서 V4를 만든다."""
    if policy not in BASES:
        raise ValueError("정답 정책은 A·B·C 중 하나여야 합니다.")
    if "station_identity" not in inputs.files:
        raise ValueError(
            "대전 120분 정답에는 내부 ID v1과 번호 변경 보정본이 필요합니다."
        )
    month = pd.Period(inputs.start, freq="M")
    trips = source_path(root, "rentals", str(month)).parent
    receipt = trips / "manifest.json"
    info = manifest(receipt)
    first, last = map(pd.Period, info["range"])
    if not first < month <= last or set(info["excluded_if_either_station"]) != set(
        INTERNAL
    ):
        raise ValueError("대전 10분 실적의 기간과 내부 대여소 제외 기준을 확인하세요.")
    lower = (
        month
        if policy == "A"
        else max(first, status.history_start(month).to_period("M"))
    )
    months = list(pd.period_range(lower, month))
    # 마지막 예측은 23:50이므로 같은 분할에서만 다음 달 01:40까지의 기록이 필요하다.
    months.extend(recorded_months(month, last)[1:])
    return (receipt, *(trips / f"{m}.parquet" for m in months))


def split_gaps_for(info, period):
    """해당 분할 안에서만 확정된 도시 전체 공백을 사용한다."""
    cutoff = pd.Timestamp(SPLIT_END[split(str(period))])
    return [
        (lo, hi) for lo, hi in info["citywide_no_rentals_12h_kst_half_open"]
        if pd.Timestamp(lo) + pd.Timedelta(hours=12) <= cutoff
    ]


def prebuilt_scope(inputs, report):
    """120분 A 사전 생성본에서 선택한 월의 정답과 계산 조건만 고정한다."""
    month = inputs.start.strftime("%Y-%m")
    outputs = report["outputs"]
    period = report.get("range")
    # 기간을 증명하지 못하는 구버전은 기존처럼 전체 명세 해시로만 비교한다.
    if not isinstance(period, list) or len(period) != 2 or period != [min(outputs), max(outputs)]:
        return None
    if sorted(outputs) != [str(p) for p in pd.period_range(*period, freq="M")]:
        return None
    start = pd.Timestamp(inputs.start)
    end = pd.Timestamp(inputs.end) + pd.Timedelta(minutes=LONG_HORIZON.next_month_minutes)
    cutoff = pd.Timestamp(SPLIT_END[split(month)])
    end = min(end, cutoff)
    gaps = []
    for lo, hi in report.get("gaps_kst_half_open", []):
        first = pd.Timestamp(lo)
        if (first < end and pd.Timestamp(hi) > start
                and first + pd.Timedelta(hours=12) <= cutoff):
            gaps.append((lo, hi))
    relevant = {
        key: value for key, value in report.items()
        if key not in {"range", "outputs", "input_manifest_sha256", "coverage_sha256",
                       "gaps_kst_half_open"}
    }
    relevant["first"] = period[0]
    relevant["outputs"] = {month: outputs[month]}
    relevant["gaps"] = gaps
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"last_month": period[1], "sha256": sha256(payload.encode()).hexdigest()}


def receipt_scope(inputs, paths):
    """전체 영수증이 연장돼도 실제로 읽는 월, 집계 조건, 적용 공백은 같아야 한다."""
    receipt, *counts = paths
    info = manifest(receipt)
    period = pd.Period(inputs.start, freq="M")
    start = pd.Period(counts[0].stem, freq="M").start_time
    end = pd.Timestamp(inputs.end)
    if counts[-1].stem > str(period):
        end += pd.Timedelta(minutes=110)
    gaps = [
        (lo, hi) for lo, hi in split_gaps_for(info, period)
        if pd.Timestamp(lo) < end and pd.Timestamp(hi) > start
    ]
    # 전체 원본 목록·보관 파일·미수록 월은 수집 시점마다 달라진다.
    relevant = {
        key: value for key, value in info.items()
        if key not in {
            "range", "outputs", "sources", "archive_sha256", "skipped_older_releases",
            "outside_months", "citywide_no_rentals_12h_kst_half_open",
        }
    }
    relevant["first"] = info["range"][0]
    relevant["outputs"] = {p.stem: info["outputs"][p.stem] for p in counts}
    relevant["gaps"] = gaps
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"last_month": info["range"][1], "sha256": sha256(payload.encode()).hexdigest()}


def write_augmented(db, inputs, paths, policy, output, *, horizon=LONG_HORIZON):
    """피처 시점에 알려지지 않은 상태 판정은 정답 생성에만 사용한다."""
    receipt, *counts = paths
    info = manifest(receipt)
    period = pd.Period(inputs.start, freq="M")
    identity, _, release = inputs.files["station_identity"]
    ids = rekey.identities(identity)
    versions = manifest(release)["trip_checksums"]
    original, baseline = inputs.files["rentals"]
    source = manifest(baseline)
    for path in counts:
        entry = info["outputs"][path.stem]
        if versions.get(path.stem) != entry["sha256"] or (
            path.stem >= str(period)
            and source["sources"].get(path.name) != entry["sha256"]
        ):
            raise ValueError(f"{path.stem} 대전 실적·내부 ID·정답 판본이 다릅니다.")
        validate_month(db, path, path.stem, entry)

    # 변경 전후 같은 번호가 다른 장소를 뜻하면 이전 위치의 정답으로 쓰지 않는다.
    prior, current = ids[period - 1], ids[period]
    blocked = [s for s, k in current.items() if s in prior and prior[s] != k]
    if set(blocked) != set(source.get("excluded_changed_ids", [])):
        raise ValueError("내부 ID 변경 대여소와 기록 기반 정답의 제외 기준이 다릅니다.")
    # 이후 분할에서야 확인되는 공백으로 이미 관측한 반납을 지우지 않는다.
    split_gaps = split_gaps_for(info, period)
    db.fetchall()
    if policy == "A":
        db.execute(
            """CREATE TEMP TABLE eligible_slots AS
            SELECT station_no,bucket_start_kst AS t,rental_count AS rentals,
                   return_count AS returns,false AS estimated
            FROM read_parquet(?) WHERE station_no NOT IN (SELECT unnest(?::VARCHAR[]))""",
            [str(receipt.parent / f"{period}.parquet"), blocked],
        )
    else:
        # 월말에 V4를 동결한 후 최종 정답에서만 분할 전체의 공백을 제외한다.
        month_gaps = status.gaps_at_month_end(split_gaps, period)
        stage_v4(db, ids, period, counts, receipt, output, month_gaps, blocked)
    if counts[-1].stem > str(period):
        if split(counts[-1].stem) != split(str(period)):
            raise ValueError("대전 정답에 다음 분할의 기록을 사용할 수 없습니다.")
        stage_next_station_numbers(db, ids, period, blocked)
        # 다음 달 V4는 판정 시점이 더 늦으므로 실제 기록만 연결한다.
        db.execute(
            """INSERT INTO eligible_slots
            SELECT current_no,bucket_start_kst,rental_count,return_count,false
            FROM read_parquet(?) JOIN next_station_numbers ON station_no = next_no
            WHERE bucket_start_kst < ?::DATE + INTERVAL '110 minutes'""",
            [str(counts[-1]), inputs.end],
        )
    # 분할이 끝나기 전에 12시간을 채운 도시 전체 공백은 다음 달 실적에도 적용한다.
    for lo, hi in split_gaps:
        db.execute("DELETE FROM eligible_slots WHERE t >= ? AND t < ?", [lo, hi])
    return merge_windows(db, original, output, inputs.start, inputs.end, policy, horizon=horizon)


def stage_v4(db, ids, period, counts, receipt, output, gaps, blocked):
    history = [pd.Period(p.stem) for p in counts if p.stem <= str(period)]
    remapped = rekey.remap_history(
        db, ids, period, history, receipt.parent, output.parent / "history"
    )
    status_file = output.parent / "v4.parquet"
    status.build_month(
        db,
        remapped,
        period,
        min(ids),
        gaps,
        status_file,
    )
    db.execute(
        """CREATE TEMP TABLE eligible_slots AS
        SELECT station_no, bucket_start_kst AS t, rental_count_v4 AS rentals,
               return_count_v4 AS returns, status_v4='estimated_zero' AS estimated
        FROM read_parquet(?) WHERE status_v4 IN ('observed','estimated_zero')
        AND station_no NOT IN (SELECT unnest(?::VARCHAR[]))""",
        [str(status_file), blocked],
    )


def merge_windows(db, original: Path, output: Path, start, end, policy: str, *, horizon=LONG_HORIZON):
    """A의 각 반쪽을 보존한다. 거래가 드문 달에도 미확인 칸은 0으로 채우지 않는다."""
    if policy not in BASES:
        raise ValueError("정답 정책은 A·B·C 중 하나여야 합니다.")
    if policy == "A":
        append_long_targets(db, original, output, start, end)
        db.execute("DROP TABLE eligible_slots")
        return {}
    # 각 30분 창은 정각 여부와 무관하게 10분 실적 세 칸이 모두 필요하다.
    db.execute("""
        CREATE TEMP TABLE estimated_windows AS
        SELECT station_no, t, sum(rentals) OVER w AS r, sum(returns) OVER w AS b,
               countif(estimated) OVER w AS n
        FROM eligible_slots
        WINDOW w AS (PARTITION BY station_no ORDER BY t
                     RANGE BETWEEN CURRENT ROW AND INTERVAL '20 minutes' FOLLOWING)
        QUALIFY count(*) OVER w=3 AND n>0
        """)
    windows = tuple(f"{lo}_{hi}" for lo,hi in horizon.intervals)
    halves = windows[:2]
    parts = []
    for i, half in enumerate(halves):
        parts.append(f"""
            SELECT station_no,prediction_at_kst AS at_kst,{i} AS half,
                   target_rental_{half} AS r,target_return_{half} AS b,0 AS n
            FROM read_parquet(?) WHERE target_rental_{half} IS NOT NULL
            UNION ALL
            SELECT station_no,t - INTERVAL '{30 * i} minutes',{i},r,b,n FROM estimated_windows
        """)
    fields = []
    for i, half in enumerate(halves):
        fields.extend(
            [
                f"max(r) FILTER (half={i})::BIGINT AS target_rental_{half}",
                f"max(b) FILTER (half={i})::BIGINT AS target_return_{half}",
                f"max(n) FILTER (half={i})::UTINYINT AS estimated_slots_{half}",
            ]
        )
        factor = WEIGHT if policy == "C" else 1.0
        fields.append(
            f"""max(if(n>0,{factor},1.0)) FILTER (half={i})::FLOAT AS weight_{half}"""
        )
    with TemporaryDirectory(dir=output.parent) as temp:
        short = Path(temp) / "short.parquet"
        db.execute(
            f"""
        COPY (
          SELECT station_no,at_kst AS prediction_at_kst,{",".join(fields)}
          FROM ({" UNION ALL ".join(parts)})
          WHERE at_kst >= ?::DATE AND at_kst < ?::DATE
          GROUP BY station_no,at_kst
          HAVING CASE WHEN countif(half=0)>1 OR countif(half=1)>1
                      THEN error('recorded and estimated targets overlap') ELSE true END
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """,
            [ *([str(original)] * len(halves)), start, end, str(short)],
        )
        db.execute("DROP TABLE estimated_windows")
        if horizon.max_minutes == 120:
            append_long_targets(db, short, output, start, end, policy=policy)
        else:
            short.replace(output)
    db.execute("DROP TABLE eligible_slots")
    fields = ", ".join(f"countif(estimated_slots_{w}>0)" for w in windows)
    counts = db.execute(
        f"SELECT {fields} FROM read_parquet(?)", [str(output)]
    ).fetchall()[0]
    return dict(zip(windows, counts, strict=True))
