"""여러 달의 학습 입력을 읽기 전용으로 확인한다. 정제는 실행 시점에만 한다."""

from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import BadZipFile

from ai_backend.features.monthly_inputs import find_month_inputs
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.features.registry import (
    NEIGHBOR_GROUPS,
    RECENT_GROUPS,
    RECENT_USAGE,
    RENTAL_COUNTS,
)
from ai_backend.preprocessing.rental_10min import csv_streams, input_files
from ai_backend.preprocessing.sdot import (
    RELEASE_LAG_DAYS,
    choose_locations,
    observation_sources,
)
from ai_backend.storage.inputs import input_path
from ai_backend.training.prediction_horizons import PredictionHorizon


@dataclass(frozen=True)
class Period:
    drive: Path
    region: str
    horizon: PredictionHorizon
    training: tuple[str, ...]
    validation: tuple[str, ...]
    prepare: bool
    estimated: bool
    policy: str | None
    unified_revision: int | None = None

    @property
    def months(self):
        return self.training + self.validation


@dataclass(frozen=True)
class MonthOptions:
    available: frozenset[str]
    automatic: frozenset[str]
    identity: bool


def _has_raw_month(root: Path, month: str) -> bool:
    folder = input_path(root, "raw/bike/seoul/rental_history") / month[:4]
    if not folder.is_dir():
        return False
    try:
        with closing(csv_streams(input_files([folder]), months={month})) as streams:
            return next(streams, None) is not None
    except (ValueError, BadZipFile):
        return False


def _has_sdot_sources(root: Path, first: date) -> bool:
    try:
        _, stamp = choose_locations(root, first, None, None)
        _, paths = observation_sources(root, first, stamp, RELEASE_LAG_DAYS)
        return len(paths) > 1  # 기준판 외에 공개된 주간 관측이 필요하다.
    except (ValueError, FileNotFoundError):
        return False


def inspect_month(period: Period, month: str) -> MonthOptions:
    inputs = find_month_inputs(
        period.drive,
        month,
        region=period.region,
        horizon=period.horizon,
        check_status=period.estimated or period.unified_revision is not None,
        strict=period.unified_revision is not None,
    )
    available = set(inputs.feature_labels).intersection(inputs.files)
    automatic = set()
    missing = set(inputs.missing_required)
    root = period.drive
    if period.region == SEOUL and period.prepare:
        # 실제 정제 결과를 덮어쓰거나 조회 도중 대용량 집계를 시작하지 않는다.
        if (
            "rentals" in missing
            and not input_path(root, RENTAL_COUNTS)
            .joinpath(f"{month}.parquet")
            .exists()
            and _has_raw_month(root, month)
        ):
            missing.remove("rentals")
            automatic.update(("rentals", "recent_t4"))
        if (
            not missing
            and not input_path(root, RECENT_USAGE.format(month=month)).exists()
        ):
            automatic.update(RECENT_GROUPS)
            automatic.update(key for key in NEIGHBOR_GROUPS if f"nd_{key}" in available)
        if "population_sdot" not in available and _has_sdot_sources(root, inputs.start):
            automatic.add("population_sdot")
    if missing:
        inputs.select_features(())  # 월별 생성과 같은 필수 입력 오류를 표시한다.
    if period.estimated and "rental_status" not in inputs.files:
        raise ValueError(
            inputs.custom_errors.get("rental_status", "서울 0건 판정표가 없습니다.")
        )
    identity = "station_identity" in inputs.files
    if (
        period.region == DAEJEON
        and period.policy in ("B", "C")
        and (not identity or not inputs.can_estimate_targets)
    ):
        raise ValueError(
            inputs.custom_errors.get(
                "daejeon_estimates", "대전 B·C에는 내부 ID v1과 10분 실적이 필요합니다."
            )
        )
    return MonthOptions(
        frozenset(available | automatic), frozenset(automatic), identity
    )
