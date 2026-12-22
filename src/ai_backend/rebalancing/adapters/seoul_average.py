"""서울 월별 평소 이용량을 대여소·10분 칸별로 보완해 하루 예측을 준비한다."""

from datetime import date
from pathlib import Path

from ai_backend.features.data_versions import file_versions
from ai_backend.features.registry import RENTAL_PROFILE
from ai_backend.preprocessing.rental_profile import profile_metadata
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor
from ai_backend.storage.inputs import input_path

from .average import average_rows
from .seoul import _station_key

AVERAGE_VERSION = "past-avg-v2"


def profile_path(drive: Path, month: str) -> Path:
    return input_path(drive, RENTAL_PROFILE.format(month=month))


def load_seoul_average(drive: Path, day: date) -> HistoricalAveragePredictor:
    """월 시작 전 최대 56일을 집계한 프로필만 허용하고 한 번 읽은 값을 재사용한다."""
    path = profile_path(drive, day.strftime("%Y-%m"))
    if not path.is_file():
        raise FileNotFoundError(f"서울 평소 이용량 파일이 없습니다: {path.name}")
    versions = file_versions((path,))
    if not profile_metadata(path, day.replace(day=1)):
        raise ValueError(
            f"서울 평소 이용량의 과거 집계 기간 또는 근거가 잘못되었습니다: {path.name}"
        )
    predictor = HistoricalAveragePredictor(day, average_rows(path, day, _station_key))
    if file_versions((path,)) != versions:
        raise ValueError(
            "읽는 동안 서울 평소 이용량 파일이 바뀌었습니다. 다시 불러오세요."
        )
    return predictor
