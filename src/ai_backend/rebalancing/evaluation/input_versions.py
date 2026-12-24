"""서울 A~G 검증과 최종 시험의 피처·평균 이용량 판본을 월 단위로 고정한다."""

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

from ..adapters.seoul_average import profile_path
from .periods import InsufficientInput, feature_period
from .supervised import checked_feature_digest, digest


def freeze_inputs(drive: Path, datasets: Path, source, days) -> dict:
    # 시험 자료의 통계나 예측값은 열지 않는다. 승인한 명세 원문은 실제 추론까지 고정한다.
    manifests = {}
    versions = {}
    for month in sorted({day.strftime("%Y-%m") for day in days}):
        folder = source.source / month
        raw = (folder / "manifest.json").read_bytes()
        manifests[month] = raw
        manifest = json.loads(raw)
        if manifest["month"] != month or manifest.get("max_minutes") != 120:
            raise ValueError(f"{month}의 120분 피처 명세를 확인하세요.")
        versions[month] = {
            "manifest_sha256": sha256(raw).hexdigest(),
            "features": {
                "dataset_id": manifest["dataset_id"],
                "sha256": checked_feature_digest(
                    folder / "features.parquet", source.source, manifest
                ),
            },
            "average_sha256": digest(profile_path(drive, month)),
        }
    source.frozen_manifests = manifests
    # 경로는 로컬 전용 일괄 실험 기록에만 보관한다.
    return {
        "drive": str(drive.resolve()),
        "datasets": str(datasets.resolve()),
        "months": versions,
    }


def check_reserved_periods(source, days, purpose):
    """예약일 전체의 정적 근거를 확인한다. 당일 운행과 재고는 개봉 후에만 읽는다."""
    manifests = {}
    missing = []
    for day in sorted(days):
        month = day.strftime("%Y-%m")
        if month not in manifests:
            manifest = json.loads(source.frozen_manifests[month])
            source.region.check(manifest)
            manifests[month] = manifest
        period = feature_period(manifests[month], day, source.columns)
        if period["missing"]:
            missing.append(f"{day} " + " · ".join(period["missing"]))
    if missing and purpose == "main":
        raise InsufficientInput("예약일 피처 근거 부족 · " + " / ".join(missing))
    return missing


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
