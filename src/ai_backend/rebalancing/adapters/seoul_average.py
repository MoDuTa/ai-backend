"""서울 월별 평소 이용량에서 당일 결정에 필요한 요일과 10분 칸만 읽는다."""

from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import pyarrow.parquet as pq

from ai_backend.features.data_versions import file_versions
from ai_backend.features.registry import RENTAL_PROFILE
from ai_backend.preprocessing.rental_profile import profile_metadata
from ai_backend.rebalancing.contracts import Demand
from ai_backend.rebalancing.predictors import NEXT_DAY_SLOTS, HistoricalAveragePredictor

from .seoul import _station_key


def _rows(path: Path, day: date) -> Iterator[tuple[str, int, int, Demand]]:
    tomorrow = day + timedelta(days=1)
    # 월말에도 다음 달 파일은 읽지 않는다. 다음 달의 집계에는 오늘의 실적이 포함될 수 있다.
    table = pq.read_table(
        path,
        columns=[
            "station_no",
            "weekday",
            "slot_10min",
            "sample_count",
            "avg_rental_10min",
            "avg_return_10min",
        ],
        filters=[
            [("weekday", "=", day.isoweekday())],
            [
                ("weekday", "=", tomorrow.isoweekday()),
                ("slot_10min", "<", NEXT_DAY_SLOTS),
            ],
        ],
    )
    for batch in table.to_batches(max_chunksize=32_768):
        # Arrow에서 변환하는 중간 Python 객체 수를 한 묶음으로 제한한다.
        columns = (column.to_pylist() for column in batch.columns)
        for number, weekday, slot, samples, rentals, returns in zip(
            *columns, strict=True
        ):
            if samples is None or samples == 0 or rentals is None or returns is None:
                continue
            if (
                type(samples) is not int
                or samples < 0
                or type(slot) is not int
                or type(weekday) is not int
            ):
                raise ValueError(
                    f"서울 평소 이용량의 표본 수 또는 시간 키 오류: {number}"
                )
            if rentals < 0 or returns < 0:
                raise ValueError(f"과거 평균 이용량이 음수입니다: {number}")
            yield _station_key(number), weekday, slot, Demand(rentals, returns)


def load_seoul_average(drive: Path, day: date) -> HistoricalAveragePredictor:
    """월 시작 전 최대 56일을 집계한 프로필만 허용하고 한 번 읽은 값을 재사용한다."""
    path = drive / RENTAL_PROFILE.format(month=day.strftime("%Y-%m"))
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
