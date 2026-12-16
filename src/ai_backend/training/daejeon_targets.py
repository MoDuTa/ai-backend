"""대전 월별 정답 B·C. 관측된 A는 보존하고 V4로 확인한 빈 칸만 추가한다."""

from pathlib import Path

import pandas as pd

from ai_backend.features.daejeon_monthly import manifest, source_path
from ai_backend.preprocessing import daejeon_rekey as rekey
from ai_backend.preprocessing import daejeon_rental_status as status
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.preprocessing.daejeon_targets import split
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.training.daejeon_policy import HALVES, WEIGHT


def policy_inputs(root, inputs):
    """구 버전 DC 중간 산출물은 사용하지 않고 같은 판본의 10분 실적에서 V4를 만든다."""
    if "station_identity" not in inputs.files:
        raise ValueError("대전 B·C에는 내부 ID v1과 번호 변경 보정본이 필요합니다.")
    month = pd.Period(inputs.start, freq="M")
    trips = source_path(root, "rentals", str(month)).parent
    receipt = trips / "manifest.json"
    info = manifest(receipt)
    first, last = map(pd.Period, info["range"])
    if not first < month <= last or set(info["excluded_if_either_station"]) != set(
        INTERNAL
    ):
        raise ValueError("대전 10분 실적의 기간과 내부 대여소 제외 기준을 확인하세요.")
    lower = max(first, status.history_start(month).to_period("M"))
    months = list(pd.period_range(lower, month))
    # 마감 전 발생한 추정 칸 뒤에 실제 거래가 이어지는 경우만 다음 달 실적을 참조한다.
    if month < last and split(str(month)) == split(str(month + 1)):
        months.append(month + 1)
    return (receipt, *(trips / f"{m}.parquet" for m in months))


def write_augmented(db, inputs, paths, policy, output):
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
    history = [pd.Period(p.stem) for p in counts if p.stem <= str(period)]
    db.fetchall()  # validate_month의 마지막 조회를 닫은 뒤 DuckDB 관계 API를 사용한다.
    remapped = rekey.remap_history(
        db, ids, period, history, receipt.parent, output.parent / "history"
    )
    status_file = output.parent / "v4.parquet"
    status.build_month(
        db,
        remapped,
        period,
        min(ids),
        info["citywide_no_rentals_12h_kst_half_open"],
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
    if counts[-1].stem > str(period):
        following = ids[period + 1]
        same = [
            s for s, k in current.items() if following.get(s) == k and s not in blocked
        ]
        # 다음 달 V4를 가져오면 분할 경계 뒤 활동이 앞 달 판정에 섞인다.
        db.execute(
            """INSERT INTO eligible_slots
            SELECT station_no,bucket_start_kst,rental_count,return_count,false
            FROM read_parquet(?) WHERE bucket_start_kst < ?::DATE + INTERVAL '20 minutes'
            AND station_no IN (SELECT unnest(?::VARCHAR[]))""",
            [str(counts[-1]), inputs.end, same],
        )
    return merge_windows(db, original, output, inputs.start, inputs.end, policy)


def merge_windows(db, original: Path, output: Path, start, end, policy: str):
    """A의 각 반쪽을 보존한다. 거래가 드문 달에도 미확인 칸은 0으로 채우지 않는다."""
    if policy not in ("B", "C"):
        raise ValueError("V4 확장 정책은 B 또는 C를 지정하세요.")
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
    db.execute("DROP TABLE eligible_slots")
    parts = []
    for i, half in enumerate(HALVES):
        parts.append(f"""
            SELECT station_no,prediction_at_kst AS at_kst,{i} AS half,
                   target_rental_{half} AS r,target_return_{half} AS b,0 AS n
            FROM read_parquet(?) WHERE target_rental_{half} IS NOT NULL
            UNION ALL
            SELECT station_no,t - INTERVAL '{30 * i} minutes',{i},r,b,n FROM estimated_windows
        """)
    fields = []
    for i, half in enumerate(HALVES):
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
        [str(original), str(original), start, end, str(output)],
    )
    db.execute("DROP TABLE estimated_windows")
    return {
        half: db.execute(
            f"""SELECT countif(estimated_slots_{half}>0)
        FROM read_parquet(?)""",
            [str(output)],
        ).fetchall()[0][0]
        for half in HALVES
    }
