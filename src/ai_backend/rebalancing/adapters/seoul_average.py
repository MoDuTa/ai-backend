"""서울 월별 평소 이용량을 대여소·10분 칸별로 보완해 하루 예측을 준비한다."""

from collections import defaultdict
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ai_backend.features.data_versions import file_versions
from ai_backend.features.registry import RENTAL_PROFILE
from ai_backend.preprocessing.rental_profile import profile_metadata
from ai_backend.rebalancing.contracts import Demand
from ai_backend.rebalancing.predictors import (
    NEXT_DAY_SLOTS,
    SLOTS_PER_DAY,
    HistoricalAveragePredictor,
)
from ai_backend.storage.inputs import input_path

from .seoul import _station_key

AVERAGE_VERSION = "past-avg-v2"


def _weekly_profiles(path: Path) -> dict[str, np.ndarray]:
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
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32_768, columns=columns):
        values = (column.to_pylist() for column in batch.columns)
        for number, weekday, slot, samples, rentals, returns in zip(
            *values, strict=True
        ):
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
                raise ValueError(
                    f"서울 평소 이용량의 표본 수 또는 시간 키 오류: {number}"
                )
            if rentals < 0 or returns < 0:
                raise ValueError(f"과거 평균 이용량이 음수입니다: {number}")
            key = _station_key(number)
            cell = profiles[key][weekday - 1, slot]
            if cell[0]:
                raise ValueError(
                    f"대여소별 평균이 중복되었습니다: {key}, {weekday}, {slot}"
                )
            cell[:] = samples, rentals, returns
    return profiles


def _rows(path: Path, day: date) -> Iterator[tuple[str, int, int, Demand]]:
    # 월말에도 다음 달 파일은 읽지 않는다. 다음 달의 집계에는 오늘의 실적이 포함될 수 있다.
    days = (
        (day.isoweekday(), SLOTS_PER_DAY),
        ((day + timedelta(days=1)).isoweekday(), NEXT_DAY_SLOTS),
    )
    for number, week in _weekly_profiles(path).items():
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


def load_seoul_average(drive: Path, day: date) -> HistoricalAveragePredictor:
    """월 시작 전 최대 56일을 집계한 프로필만 허용하고 한 번 읽은 값을 재사용한다."""
    path = input_path(drive, RENTAL_PROFILE.format(month=day.strftime("%Y-%m")))
    if not path.is_file():
        raise FileNotFoundError(f"서울 평소 이용량 파일이 없습니다: {path.name}")
    versions = file_versions((path,))
    if not profile_metadata(path, day.replace(day=1)):
        raise ValueError(
            f"서울 평소 이용량의 과거 집계 기간 또는 근거가 잘못되었습니다: {path.name}"
        )
    predictor = HistoricalAveragePredictor(day, _rows(path, day))
    if file_versions((path,)) != versions:
        raise ValueError(
            "읽는 동안 서울 평소 이용량 파일이 바뀌었습니다. 다시 불러오세요."
        )
    return predictor
