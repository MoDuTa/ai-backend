"""D~G에서 같은 모델 C를 사용한다. 사전 계산은 고정 피처 대조용이다."""

import json
from datetime import date, timedelta
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfile

import duckdb

from ai_backend.features import target_bundle, unified
from ai_backend.training.evaluate_model_c import (
    restore_catboost,
    restore_lightgbm,
    restore_random_forest,
    restore_xgboost,
    snapshot_model,
)
from ai_backend.training.model_c_data import feature_columns, install_encoding
from ai_backend.training.model_c_metrics import nonnegative_estimates
from ai_backend.training.model_catalog import read_model_run

from ..contracts import Demand, StationForecast
from ..regions import DAEJEON, SEOUL, get_region
from .dynamic import DynamicForecast
from .dynamic_features import dynamic_columns
from .periods import InsufficientInput, PeriodConflict, feature_period

# 실제 당일 이용량 등 정책에 따라 달라질 수 있는 입력은 고정 재생하지 않는다.
FIXED = frozenset(
    [
        "station_no",
        "nx",
        "ny",
        "weekday",
        "slot_10min",
        "month_of_year",
        "season",
        "is_weekend",
        "rack_count",
        "srtm_elevation_m",
        "commute_net_inflow",
        "pf_avg_rental_10min",
        "pf_avg_return_10min",
        "is_holiday",
        "holiday_name",
        "is_substitute_holiday",
        "sea_level_pressure_hpa",
        "temperature_c",
        "precipitation_1h_mm",
        "relative_humidity_pct",
        "wind_speed_ms",
        "precipitation_type",
    ]
)


def fixed_columns(region):
    if region == DAEJEON:
        from ai_backend.features.registry import DAEJEON_PROFILE, GROUP_OUTPUT_COLUMNS

        return (
            FIXED
            | {"model_station_id"}
            | {
                name
                for group in DAEJEON_PROFILE
                for name in GROUP_OUTPUT_COLUMNS[group]
            }
        )
    return FIXED


def supported_columns(region):
    return fixed_columns(region) | dynamic_columns(region)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def monthly_identity(manifest, features):
    # 월별 파일이 같아도 이웃 매핑 판본이나 시점 근거가 바뀌면 재사용할 수 없다.
    return {
        "dataset_id": manifest["dataset_id"],
        "sha256": digest(features),
        "manifest_sha256": sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
    }


class DailyForecast:
    def __init__(self, day, slots, metadata):
        self.day = day
        self.slots = slots
        self.metadata = metadata
        # 자정 예측 외에 나머지 143개 구간과 원본 판본도 재개 시 대조한다.
        signature = sha256(json.dumps(metadata, sort_keys=True).encode())
        for slot in slots:
            signature.update(repr(sorted(slot.items())).encode())
        self.profiles_sha256 = signature.hexdigest()

    def predict(self, snapshot, *, full_plan):
        at = snapshot.at
        if snapshot.lead_minutes > self.metadata.get("feature_period", {}).get(
            "lead_minutes", 0
        ):
            raise PeriodConflict("저장 예측의 피처 확인 시각이 관측 마감보다 늦습니다.")
        if at.date() != self.day:
            raise ValueError("저장 예측과 실행 날짜가 다릅니다.")
        return self.slots[at.hour * 6 + at.minute // 10]


def fixed_forecasts(
    db, features, day, scorer, targets, *, allow_recovery=False, region=SEOUL
):
    """정답을 읽지 않는다. 누락된 대여소에는 다른 예측기나 0을 넣지 않는다."""
    if region == DAEJEON:
        from ..adapters.daejeon_average import _station_key
    else:
        from ..adapters.seoul import _station_key
    slots = [{} for _ in range(144)]
    rows = db.sql(
        f"""
        SELECT {scorer.fields}, x.station_no::VARCHAR, x.prediction_at_kst
        FROM read_parquet(?) x {scorer.joins}
        WHERE x.prediction_at_kst >= ? AND x.prediction_at_kst < ?
    """,
        params=[str(features), day, day + timedelta(days=1)],
    )
    for batch in rows.to_arrow_reader(32768):
        estimates = nonnegative_estimates(scorer, batch)
        numbers = batch.column(scorer.count).to_pylist()
        times = batch.column(scorer.count + 1).to_pylist()
        for i, (key, at) in enumerate(zip(numbers, times, strict=True)):
            if not key or at.minute % 10 or at.second or at.microsecond:
                raise ValueError("예측 대여소 번호 또는 시각 오류")
            number = _station_key(key)
            slot = slots[at.hour * 6 + at.minute // 10]
            if number in slot:
                raise ValueError("대여소·시각별 예측 입력이 중복되었습니다.")
            values = [float(estimates[t][i]) for t in targets]
            slot[number] = StationForecast(
                Demand(*values[:2]),
                Demand(*values[2:4]),
                # 복구용 FULL_PLAN은 정규 경계 밖에서도 60~120분 구간이 필요하다.
                Demand(*values[4:])
                if allow_recovery or (at.hour % 2 == 0 and at.minute == 0)
                else None,
            )
    if not any(slots):
        raise InsufficientInput(f"{day} 모델 C 입력이 없습니다.")
    return slots


class ModelCSource:
    """모델, 인코딩과 월별 피처 사본을 실행별 로컬 임시 폴더에 고정한다."""

    def __init__(
        self,
        folder: Path,
        datasets: Path,
        scratch: Path,
        days: tuple[date, ...],
        *,
        region: str = SEOUL,
        lead_minutes: int = 0,
        dynamic: bool = False,
        drive: Path | None = None,
    ):
        self.dynamic = dynamic
        self.drive = drive
        self.scorer = None
        self.lead_minutes = lead_minutes
        self.region = get_region(region)
        selected = read_model_run(folder, "local")
        self.region.check(selected.manifest)
        allowed = supported_columns(region) if dynamic else fixed_columns(region)
        unsupported = set(selected.columns) - allowed
        if selected.horizon.max_minutes != 120 or unsupported:
            raise ValueError(
                f"지원 피처로 학습한 120분 모델 C가 필요합니다. 미지원 열 {sorted(unsupported)}"
            )
        if not selected.training_months:
            raise InsufficientInput("모델 C 학습 월 기록이 없습니다.")
        if min(days).strftime("%Y-%m") <= max(selected.training_months):
            raise PeriodConflict("지도학습에 사용한 월 이후의 검증일을 지정하세요.")
        profile = selected.profile
        if Path(profile).name != profile or not profile.startswith("features-"):
            raise ValueError("모델의 피처 조합 경로를 확인하세요.")
        self.model = snapshot_model(selected, scratch / "model")
        self.columns = selected.columns
        self.source = selected.horizon.dataset_root(datasets) / selected.profile
        self.month = None
        self.features = scratch / "features.parquet"
        self.metadata = {
            "region": self.region.id,
            "model": self.model.identity,
            "profile": selected.profile,
            "algorithm": selected.algorithm,
            "training_months": selected.training_months,
            "validation_months": selected.validation_months,
            "tuning_months": selected.tuning_validation_months,
            **{
                k: selected.manifest[k]
                for k in ("refit_months", "feature_selection_months", "period_evidence")
                if k in selected.manifest
            },
        }
        self.months = {}

    def __call__(self, day, *, allow_recovery=False):
        month = day.strftime("%Y-%m")
        if month != self.month:
            source = self.source / month
            metadata = source / "manifest.json"
            manifest = json.loads(metadata.read_bytes())
            self.region.check(manifest)
            if manifest["month"] != month or manifest.get("max_minutes") != 120:
                raise ValueError("120분 피처의 기준월 또는 예측 구간이 다릅니다.")
            # 교체 중 검사가 실패하면 이전 월도 다음 호출에서 다시 복사한다.
            self.month = None
            copyfile(source / "features.parquet", self.features)
            if manifest != json.loads(metadata.read_bytes()):
                raise ValueError("복사 중 월별 피처의 명세가 변경되었습니다.")
            identity = monthly_identity(manifest, self.features)
            if self.source.name.startswith(target_bundle.PREFIX):
                # 추론에는 정답이 필요 없다. 공통 피처 사본과 모델이 선택한 열만 대조한다.
                if manifest.get("feature_id") != identity["sha256"]:
                    raise ValueError(f"{month} 공통 피처 체크섬이 다릅니다.")
                self.model.check_features(
                    feature_columns([self.features]), month, manifest
                )
                unified.validate_fields(self.features, manifest["unified_schema"])
            if self.months.setdefault(month, identity) != identity:
                raise ValueError("실험 중 피처 판본이 교체됐습니다.")
            self.manifest = manifest
            self.month = month
        period = feature_period(
            self.manifest, day, self.columns, lead_minutes=self.lead_minutes
        )
        model = self.model
        with duckdb.connect(config={"threads": 2}) as db:
            if self.scorer is not None:
                scorer = self.scorer
                if model.algorithm in {"lightgbm", "random_forest"}:
                    install_encoding(db, model.manifest["category_values"])
            elif model.algorithm == "lightgbm":
                scorer = restore_lightgbm(db, model, 2)
            elif model.algorithm == "random_forest":
                scorer = restore_random_forest(db, model, 2)
            elif model.algorithm == "catboost":
                scorer = restore_catboost(model, 2)
            else:
                scorer = restore_xgboost(model, 2)
            if self.dynamic:
                self.scorer = scorer
                return DynamicForecast(
                    db,
                    self.features,
                    day,
                    scorer,
                    model.horizon.targets,
                    self.columns,
                    {**self.metadata, **self.months[month], "feature_period": period},
                    self.drive,
                    self.manifest,
                )
            slots = fixed_forecasts(
                db,
                self.features,
                day,
                scorer,
                model.horizon.targets,
                allow_recovery=allow_recovery or self.lead_minutes == 2,
                region=self.region.id,
            )
        return DailyForecast(
            day,
            slots,
            {**self.metadata, **self.months[month], "feature_period": period},
        )
