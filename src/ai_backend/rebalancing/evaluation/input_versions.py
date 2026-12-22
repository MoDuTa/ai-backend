"""서울 A~G 검증과 최종 시험의 피처·평균 이용량 판본을 월 단위로 고정한다."""

import json
from datetime import date
from pathlib import Path

from ..adapters.seoul_average import profile_path
from .supervised import digest


def freeze_inputs(drive: Path, datasets: Path, source, days) -> dict:
    # 예약 월은 파일 식별만 한다. 정답, 당일 운행·재고, 예측값은 열지 않는다.
    versions = {}
    for month in sorted({day.strftime("%Y-%m") for day in days}):
        folder = source.source / month
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if manifest["month"] != month or manifest.get("max_minutes") != 120:
            raise ValueError(f"{month}의 120분 피처 명세를 확인하세요.")
        versions[month] = {
            "features": {
                "dataset_id": manifest["dataset_id"],
                "sha256": digest(folder / "features.parquet"),
            },
            "average_sha256": digest(profile_path(drive, month)),
        }
    # 경로는 로컬 전용 일괄 실험 기록에만 보관한다.
    return {
        "drive": str(drive.resolve()),
        "datasets": str(datasets.resolve()),
        "months": versions,
    }


def checked_predictions(inputs, drive, day: date, source, versions):
    """사전 대조 이후 교체도 검사한다. 피처는 실제 예측에 사용한 사본과 비교한다."""
    month = day.strftime("%Y-%m")
    expected = versions["months"][month]
    average = inputs.load_average(drive, day)
    if digest(profile_path(drive, month)) != expected["average_sha256"]:
        raise ValueError(f"{month} 평소 이용량 판본이 변경됐습니다.")
    predictions = source(day)
    if source.months[month] != expected["features"]:
        raise ValueError(f"{month} 월별 피처 판본이 변경됐습니다.")
    return average, predictions
