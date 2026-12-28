"""서울 A~G 검증과 최종 시험의 피처·평균 이용량 판본을 월 단위로 고정한다."""

import json
from datetime import date
from pathlib import Path

from ..adapters.seoul_average import profile_path
from .feature_supply import validate_supply
from .periods import InsufficientInput, PeriodConflict, feature_period
from .supervised import (
    checked_feature_digest,
    digest,
    manifest_version,
    same_month_version,
)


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
            **manifest_version(source.source.name, manifest, raw),
            "features": {
                "dataset_id": manifest["dataset_id"],
                "sha256": checked_feature_digest(
                    folder / "features.parquet", source, manifest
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


def same_input_versions(old: dict, new: dict) -> bool:
    """검증·예약 월이 모두 같아야 하며 입력 경로 변경도 허용하지 않는다."""
    previous, current = old.copy(), new.copy()
    before, after = previous.pop("months", {}), current.pop("months")
    return (
        previous == current
        and before.keys() == after.keys()
        and all(same_month_version(before[month], after[month]) for month in before)
    )


def check_feature_periods(source, days, purpose, *, label):
    """고정한 월별 명세로 시각 근거를 확인한다. 예측값·운행·재고는 읽지 않는다."""
    frozen = source.frozen_manifests
    if frozen is None:
        frozen = {
            month: (source.source / month / "manifest.json").read_bytes()
            for month in sorted({day.strftime("%Y-%m") for day in days})
        }
    manifests = {}
    missing = {}
    for day in sorted(days):
        month = day.strftime("%Y-%m")
        if month not in manifests:
            manifest = json.loads(frozen[month])
            source.region.check(manifest)
            if manifest["month"] != month or manifest.get("max_minutes") != 120:
                raise ValueError(f"{month}의 120분 피처 명세를 확인하세요.")
            if getattr(source, "dynamic", False):
                validate_supply(manifest, source.region.id, source.columns)
            manifests[month] = manifest
        try:
            period = feature_period(
                manifests[month],
                day,
                source.columns,
                lead_minutes=getattr(source, "lead_minutes", 0),
            )
        except PeriodConflict as exc:
            raise PeriodConflict(f"{label} {day} · {exc}", days=[day]) from exc
        if period["missing"]:
            # 누락은 모아서 보고하되 뒤 날짜의 미래 정보 충돌을 먼저 차단한다.
            missing[day] = f"{day} " + " · ".join(period["missing"])
    if missing and purpose == "main":
        raise InsufficientInput(
            f"{label} 피처 근거 부족 · " + " / ".join(missing.values()), days=missing
        )
    source.frozen_manifests = frozen
    return list(missing.values())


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
