"""서울 P-F. 월 시작 전에 기록된 대여·반납만으로 평소 10분 이용량을 보완한다."""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.rental_windows import load_counts

EXACT_DAYS = 56
HISTORY_DAYS = 112
EXTRA_WEIGHT = 3


def pf_metadata(paths: tuple[Path, ...], end: date) -> dict:
    """월별 manifest에 남길 계산 규칙과 실제 확보한 이력 범위."""
    first = date.fromisoformat(f"{paths[0].stem}-01")
    return {
        "basis": "recorded_nonempty_pf_v1",
        "start": max(first, end - timedelta(days=HISTORY_DAYS)).isoformat(),
        "exact_start": max(first, end - timedelta(days=EXACT_DAYS)).isoformat(),
        "end_exclusive": end.isoformat(),
        "extra_weight_cap": EXTRA_WEIGHT,
        "day_groups": ["mon_fri", "sat_sun"],
        "slot_offsets_minutes": [-10, 0, 10],
    }


# 예를 들어 월요일 08:10에는 최근 8주 월요일 08:10을 우선 반영한다.
# 대여와 반납 중 한쪽만 0이면 반대쪽 거래로 관측된 한 칸이므로 두 평균에 모두 포함한다.
SLOTS_SQL = """
CREATE TEMP TABLE pf_slots AS
SELECT station_no, isodow(bucket_start_kst)::UTINYINT AS weekday,
       (hour(bucket_start_kst)*6 + minute(bucket_start_kst)//10)::SMALLINT AS slot,
       count(*) FILTER (WHERE recent)::INTEGER AS n8,
       sum(if(recent, rental_count, 0))::BIGINT AS r8,
       sum(if(recent, return_count, 0))::BIGINT AS b8,
       count(*)::INTEGER AS n16, sum(rental_count)::BIGINT AS r16,
       sum(return_count)::BIGINT AS b16
FROM (SELECT *, bucket_start_kst >= ?::DATE AS recent FROM source_counts)
WHERE rental_count > 0 OR return_count > 0
GROUP BY 1, 2, 3
"""

# 같은 평일/주말의 앞뒤 10분까지 합친다. 자정을 넘기지 않고, 원래 비어 있던
# 요일·시각에도 값이 생기도록 넓은 범위의 집계에서 출발한다.
PROFILE_SQL = """
CREATE TEMP TABLE pf_profile AS
WITH nearby AS (
    SELECT station_no, weekday >= 6 AS weekend, (slot + delta)::SMALLINT AS slot_10min,
           sum(n8) AS n8, sum(r8) AS r8, sum(b8) AS b8,
           sum(n16) AS n16, sum(r16) AS r16, sum(b16) AS b16
    FROM pf_slots CROSS JOIN range(-1, 2) AS offsets(delta)
    WHERE slot + delta BETWEEN 0 AND 143
    GROUP BY 1, 2, 3
), combined AS (
    SELECT p.*, d.weekday::UTINYINT AS weekday, coalesce(e.n8, 0) AS n,
           coalesce(e.r8, 0) AS rentals, coalesce(e.b8, 0) AS returns,
           ?::INTEGER AS cap
    FROM nearby p JOIN range(1, 8) AS d(weekday) ON p.weekend = (d.weekday >= 6)
    LEFT JOIN pf_slots e ON e.station_no = p.station_no
        AND e.weekday = d.weekday AND e.slot = p.slot_10min
), extra AS (
    -- 최근 8주의 동일 요일·시각 표본을 빼야 이중 반영되지 않는다.
    -- 추가 표본이 부족하면 16주 범위에서 같은 표본을 다시 제외한다.
    SELECT *, if(n8 - n < cap, n16, n8) - n AS m,
           if(n8 - n < cap, r16, r8) - rentals AS extra_rentals,
           if(n8 - n < cap, b16, b8) - returns AS extra_returns
    FROM combined
), weighted AS (
    SELECT *, least(m, cap) AS k FROM extra
)
SELECT station_no, weekday, slot_10min,
       ((rentals + k * extra_rentals / greatest(m, 1)) / (n + k))::FLOAT AS pf_avg_rental_10min,
       ((returns + k * extra_returns / greatest(m, 1)) / (n + k))::FLOAT AS pf_avg_return_10min
FROM weighted WHERE n + k > 0
"""


def stage_pf(db: duckdb.DuckDBPyConnection, paths: tuple[Path, ...], end: date) -> None:
    """현재 월은 읽지 않는다. 이력이 없는 키는 월별 LEFT JOIN에서 NULL로 남긴다."""
    load_counts(
        db,
        list(paths),
        datetime.combine(end - timedelta(days=HISTORY_DAYS), time.min),
        datetime.combine(end, time.min),
    )
    db.execute(SLOTS_SQL, [end - timedelta(days=EXACT_DAYS)])
    # 이후 T4와 정답 생성도 공통 로더를 사용하므로 임시 테이블을 즉시 반환한다.
    db.execute("DROP TABLE source_counts")
    db.execute("DROP TABLE source_months")
    db.execute(PROFILE_SQL, [EXTRA_WEIGHT])
    db.execute("DROP TABLE pf_slots")
