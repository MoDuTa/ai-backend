"""과거 10분 평균의 표본 수로 요일별 결측을 보완한다."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..contracts import Demand
from ..predictors import NEXT_DAY_SLOTS, SLOTS_PER_DAY


def _weekly_profiles(
    path: Path, station_key: Callable[[str], str], *, v4=False
) -> dict[str, np.ndarray]:
    # 각 칸은 표본 수, 평균 대여, 평균 반납 순서다. 표본 수로 미관측과 실제 0건을 구분한다.
    profiles = defaultdict(lambda: np.zeros((7, SLOTS_PER_DAY, 3), dtype=np.float64))
    columns = [
        "station_no",
        "weekday",
        "slot_10min",
        "sample_count",
        "avg_rental_10min",
        "avg_return_10min",
    ]
    if v4:
        columns.append("estimated_zero_ratio_10min")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32_768, columns=columns):
        values = (column.to_pylist() for column in batch.columns)
        for number, weekday, slot, samples, rentals, returns, *ratio in zip(
            *values, strict=True
        ):
            if v4:
                # 원본의 한 요일은 최대 8일이다. 유효 표본이 없는 긴 구간 전용 행은 건너뛴다.
                if type(samples) is not int or not 0 <= samples <= 8:
                    raise ValueError("B v2 10분 표본 수 오류")
                if samples:
                    fraction = ratio[0]
                    if (
                        fraction is None
                        or not 0 <= fraction <= 1
                        or abs(fraction * samples - round(fraction * samples)) > 1e-5
                        or (fraction == 1 and (rentals != 0 or returns != 0))
                    ):
                        raise ValueError("B v2 추정 0건 근거 오류")
                elif any(value is not None for value in (rentals, returns, ratio[0])):
                    raise ValueError("B v2 미확인 칸에 실적이 있습니다.")
            if samples is None or samples == 0 or rentals is None or returns is None:
                continue
            if (
                type(samples) is not int
                or samples < 0
                or type(slot) is not int
                or type(weekday) is not int
                or not 1 <= weekday <= 7
                or not 0 <= slot < SLOTS_PER_DAY
            ):
                raise ValueError(f"평소 이용량의 표본 수 또는 시간 키 오류: {number}")
            if rentals < 0 or returns < 0:
                raise ValueError(f"과거 평균 이용량이 음수입니다: {number}")
            key = station_key(number)
            cell = profiles[key][weekday - 1, slot]
            if cell[0]:
                raise ValueError(
                    f"대여소별 평균이 중복되었습니다: {key}, {weekday}, {slot}"
                )
            cell[:] = samples, rentals, returns
    return profiles


def average_rows(
    path: Path,
    day: date,
    station_key: Callable[[str], str],
    *,
    next_day_slots=NEXT_DAY_SLOTS,
    v4=False,
) -> Iterator[tuple[str, int, int, Demand]]:
    # 월말에도 다음 달 파일은 읽지 않는다. 다음 달의 집계에는 오늘의 실적이 포함될 수 있다.
    days = (
        (day.isoweekday(), SLOTS_PER_DAY),
        ((day + timedelta(days=1)).isoweekday(), next_day_slots),
    )
    for number, week in _weekly_profiles(path, station_key, v4=v4).items():
        if not np.isfinite(week).all():
            raise ValueError(f"평소 이용량은 유한한 수여야 합니다: {number}")
        # 요일별 평균을 단순 평균하면 관측 하루와 여덟 날의 영향이 같아진다.
        # 원래 표본 수로 합계를 복원하고, 보완한 값은 다른 칸의 근거로 재사용하지 않는다.
        totals = week.copy()
        totals[:, :, 1:] *= week[:, :, :1]
        all_days = totals.sum(axis=0)
        for weekday, stop in days:
            peers = totals[:5] if weekday <= 5 else totals[5:]
            same_type = peers[:, :stop].sum(axis=0)
            for slot, (count, rentals, returns) in enumerate(week[weekday - 1, :stop]):
                if not count:
                    count, rentals, returns = same_type[slot]
                    if not count:
                        count, rentals, returns = all_days[slot]
                    if not count:
                        continue
                    rentals, returns = rentals / count, returns / count
                yield number, weekday, slot, Demand(float(rentals), float(returns))
