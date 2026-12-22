"""타슈의 적용 월 이전 최대 56일 B v2 평균을 같은 월의 정책 예측에만 사용한다."""

import re
from datetime import date
from pathlib import Path

from ai_backend.core.paths import DAEJEON, RegionPaths
from ai_backend.features.daejeon_context import profile_info
from ai_backend.features.data_versions import file_versions
from ai_backend.preprocessing.daejeon_srtm import STATION_META
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.simulation.daejeon import IDENTITY, _manifest
from ai_backend.storage.filesystem import FileStore

from ..predictors import HistoricalAveragePredictor
from .average import average_rows

AVERAGE_VERSION = "tashu-b-v2-56d-avg-v1"


def _station_key(value: str) -> str:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"ST[0-9]+", value)
        or value in INTERNAL
    ):
        raise ValueError(f"타슈 평균의 대여소 ID 오류: {value}")
    return value


def load_daejeon_average(drive: Path, day: date) -> HistoricalAveragePredictor:
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    month = day.replace(day=1)
    path = area.child(
        f"processed/bike/features/rental_profile_b_v2/{month:%Y-%m}.parquet"
    )
    receipt = area.checked(path.with_name("manifest.json"))
    identity = area.child(IDENTITY)
    basis = area.child(STATION_META)
    files = (path, receipt, identity, basis)
    versions = file_versions(files)
    stations = _manifest(basis.parent)
    profile_info((path, receipt), month, stations, (identity,))
    predictor = HistoricalAveragePredictor(day, average_rows(path, day, _station_key))
    if versions != file_versions(files):
        raise ValueError("타슈 과거 평균을 읽는 동안 입력 판본이 바뀌었습니다.")
    return predictor
