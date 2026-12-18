"""서울 T4 피처. 거래가 기록된 칸의 합계와 구간 수를 월별 학습셋에 붙인다."""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from ai_backend.features.rental_windows import load_counts


def stage_t4(db: duckdb.DuckDBPyConnection, files: tuple[Path, ...], start: date, end: date) -> None:
    """전월 마지막 1시간부터 당월까지 읽고 10분 키와 건수를 공통 규칙으로 검사한다."""
    first = datetime.combine(start, time.min) - timedelta(hours=1)
    # 월말 마지막 예측은 23:50이다. 23:50에 시작하는 거래는 다음 달부터 쓴다.
    stop = datetime.combine(end, time.min) - timedelta(minutes=10)
    load_counts(db, list(files), first, stop)
    # 다음 단계의 정답 생성은 별도 범위와 근거로 같은 로더를 다시 호출한다.
    db.execute("ALTER TABLE source_counts RENAME TO t4_counts")
    db.execute("DROP TABLE source_months")


# 07:00~07:10의 거래는 07:10부터 08:00까지 여섯 예측 시각에 기여한다.
# 시간 차로 창을 제한하므로 중간에 빈 칸이 있어도 더 옛날 거래를 끌어오지 않는다.
# 대여·반납 중 한쪽만 있어도 한 칸이다. 0/0 행과 사후 추정값은 세지 않는다.
T4_SQL = """
    SELECT station_no, bucket_start_kst + step * INTERVAL '10 minutes' AS prediction_at_kst,
           sum(rental_count) FILTER (WHERE step = 1)::BIGINT AS recorded_rental_last_10m,
           sum(return_count) FILTER (WHERE step = 1)::BIGINT AS recorded_return_last_10m,
           count(*) FILTER (WHERE step = 1)::UTINYINT AS recorded_slots_10m,
           sum(rental_count) FILTER (WHERE step <= 3)::BIGINT AS recorded_rental_last_30m,
           sum(return_count) FILTER (WHERE step <= 3)::BIGINT AS recorded_return_last_30m,
           count(*) FILTER (WHERE step <= 3)::UTINYINT AS recorded_slots_30m,
           sum(rental_count)::BIGINT AS recorded_rental_last_60m,
           sum(return_count)::BIGINT AS recorded_return_last_60m,
           count(*)::UTINYINT AS recorded_slots_60m
    FROM t4_counts CROSS JOIN range(1, 7) AS steps(step)
    WHERE station_no BETWEEN ? AND ? AND (rental_count > 0 OR return_count > 0)
    GROUP BY station_no, prediction_at_kst
"""
T4_JOIN = f"""
LEFT JOIN ({T4_SQL}) AS t4
  ON t4.station_no=s.station_no AND t4.prediction_at_kst=t.prediction_at_kst
"""


def t4_column(name: str) -> str:
    # 한 시간 내내 거래가 없으면 LEFT JOIN 결과 자체가 비므로 칸 수만 0으로 채운다.
    if name.startswith("recorded_slots_"):
        return f"coalesce(t4.{name}, 0::UTINYINT) AS {name}"
    return f"t4.{name}"
