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
from .feature_supply import unsupported_columns, validate_supply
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


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def manifest_version(profile: str, manifest: dict, raw: bytes) -> dict:
    """원문 해시와 함께 공통 v2의 추정 정답 추가 전후에만 비교할 근거를 남긴다."""
    version = {"manifest_sha256": sha256(raw).hexdigest()}
    if not (
        profile.startswith(target_bundle.PREFIX)
        and target_bundle.is_bundle(manifest)
        and "target_files" in manifest
    ):
        return version
    ready = target_bundle.ESTIMATED in target_bundle.names(manifest)
    policies = target_bundle.policies(manifest["region"])
    if manifest.get("available_policies") != list(policies if ready else policies[:1]):
        return version
    # 게시자가 함께 갱신하는 세 항목만 제외한다. 시각 근거·기록 정답·공유 제한은 유지한다.
    base = manifest.copy()
    base.pop("quality_sha256", None)
    base.pop("available_policies")
    base["target_files"] = manifest["target_files"].copy()
    del base["target_files"][target_bundle.ESTIMATED]
    return {
        **version,
        "estimate_ready": ready,
        "recorded_manifest_sha256": unified.digest(base),
    }


def same_month_version(old: dict, new: dict) -> bool:
    """미생성 → 생성만 허용하며 피처·평균 등 함께 고정한 나머지 정보도 비교한다."""
    if "estimate_ready" not in old:
        # 구판에는 원문 해시만 있다. 추가 비교 근거 없이 달라진 명세를 허용하지 않는다.
        current = new.copy()
        current.pop("estimate_ready", None)
        current.pop("recorded_manifest_sha256", None)
        return old == current
    return old == new or (
        old["estimate_ready"] is False
        and new.get("estimate_ready") is True
        and bool(old.get("recorded_manifest_sha256"))
        and {**old, "estimate_ready": True, "manifest_sha256": new["manifest_sha256"]}
        == new
    )


def checked_feature_digest(path: Path, source: "ModelCSource", manifest: dict) -> str:
    """시험일 개봉 전과 실제 추론 사본에서 같은 체크섬·스키마 검사를 수행한다."""
    checksum = digest(path)
    month = manifest["month"]
    bundle = source.source.name.startswith(target_bundle.PREFIX)
    if bundle and manifest.get("feature_id") != checksum:
        raise ValueError(f"{month} 공통 피처 체크섬이 다릅니다.")
    # 모든 프로필에서 정답·피처 행을 조회하지 않고 키와 모델 선택 열을 확인한다.
    source.model.check_features(feature_columns([path]), month, manifest)
    if bundle:
        unified.validate_fields(path, manifest["unified_schema"])
    return checksum


class DailyForecast:
    inference_mode = "fixed-v1"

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
        # 운영 API·고정 재생의 입력 계약은 별도다. 정책 실험만 등록된 공급원을 쓴다.
        unsupported = (
            unsupported_columns(region, selected.columns)
            if dynamic
            else set(selected.columns) - fixed_columns(region)
        )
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
        self.model = selected = snapshot_model(selected, scratch / "model")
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
                for k in (
                    "refit_months",
                    "feature_selection_months",
                    "period_evidence",
                    "copied_validation_months",
                )
                if k in selected.manifest
            },
        }
        self.months = {}
        self.frozen_manifests: dict[str, bytes] | None = None

    def __call__(self, day, *, allow_recovery=False, usage=None):
        month = day.strftime("%Y-%m")
        if month != self.month:
            source = self.source / month
            metadata = source / "manifest.json"
            # 사전 검사에서 고정한 명세를 실제 추론에도 사용한다.
            frozen = self.frozen_manifests
            raw = frozen[month] if frozen is not None else metadata.read_bytes()
            manifest = json.loads(raw)
            self.region.check(manifest)
            if manifest["month"] != month or manifest.get("max_minutes") != 120:
                raise ValueError("120분 피처의 기준월 또는 예측 구간이 다릅니다.")
            # 교체 중 검사가 실패하면 이전 월도 다음 호출에서 다시 복사한다.
            self.month = None
            copyfile(source / "features.parquet", self.features)
            # 일괄 검증은 피처 파일 해시를 대조한다. 하루 검증과 학습은
            # 고정한 명세와 복사한 피처의 판본이 어긋나지 않도록 재확인한다.
            if frozen is None or usage is not None:
                current = metadata.read_bytes()
                if raw != current and not same_month_version(
                    manifest_version(self.source.name, manifest, raw),
                    manifest_version(self.source.name, json.loads(current), current),
                ):
                    raise ValueError("복사 중 월별 피처의 명세가 변경되었습니다.")
            feature_hash = checked_feature_digest(self.features, self, manifest)
            identity = {"dataset_id": manifest["dataset_id"], "sha256": feature_hash}
            if self.months.setdefault(month, identity) != identity:
                raise ValueError("실험 중 피처 판본이 교체됐습니다.")
            version = manifest_version(self.source.name, manifest, raw)
            # 추정 정답 최초 게시를 제외한 명세 변경은 동적 예측의 재개에도 반영한다.
            self.manifest_id = version.get(
                "recorded_manifest_sha256", version["manifest_sha256"]
            )
            self.manifest = manifest
            self.month = month
        if self.dynamic:
            validate_supply(self.manifest, self.region.id, self.columns)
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
            if usage is not None:
                # 사본 검사가 끝난 뒤 첫 행을 읽기 직전에 시험일 잠금을 다시 확인한다.
                from .holdout import record_usage

                record_usage([day], usage, self.region.id)
            if self.dynamic:
                self.scorer = scorer
                return DynamicForecast(
                    db,
                    self.features,
                    day,
                    scorer,
                    model.horizon.targets,
                    self.columns,
                    {
                        **self.metadata,
                        **self.months[month],
                        "manifest_sha256": self.manifest_id,
                        "feature_period": period,
                    },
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


def truck_model_period_sha256(metadata: dict) -> str:
    """회고 실험에 적용된 월, 정답 근거와 명시적인 사용 가능 시각을 고정한다."""
    months = {
        key: sorted(set(metadata.get(key) or ()))
        for key in (
            "training_months",
            "validation_months",
            "tuning_months",
            "copied_validation_months",
            "refit_months",
            "feature_selection_months",
        )
    }
    evidence = dict(metadata.get("period_evidence") or {})
    if evidence.get("schema_version") == 1:
        # v1 회고 검사는 게시일을 사용하지 않는다. 사본의 발행일은 달라질 수 있다.
        evidence.pop("artifact_available_at", None)
        evidence["optuna_training_months"] = sorted(
            set(evidence.get("optuna_training_months") or ())
        )
        evidence["targets"] = sorted(
            evidence.get("targets", ()), key=lambda row: json.dumps(row, sort_keys=True)
        )
    payload = json.dumps(
        {**months, "period_evidence": evidence}, sort_keys=True, separators=(",", ":")
    )
    return sha256(payload.encode()).hexdigest()


def truck_model_source(
    folder,
    model_id,
    drive,
    region,
    days,
    purpose,
    audit,
    scratch,
    *,
    label,
    expected_period_sha256=None,
):
    """회고 T 학습과 검증 모두 동일한 동적 입력과 마감을 사용한다."""
    from .input_versions import check_feature_periods

    source = ModelCSource(
        folder,
        region.inputs().datasets(drive),
        scratch,
        days,
        region=region.id,
        lead_minutes=audit.lead_minutes,
        dynamic=True,
        drive=drive,
    )
    if source.metadata["model"] != model_id:
        raise ValueError("선택 후 모델 C 판본이 변경되었습니다.")
    period_sha256 = truck_model_period_sha256(source.metadata)
    if expected_period_sha256 is not None and period_sha256 != expected_period_sha256:
        raise ValueError("T 학습 당시의 모델 C 기간 근거와 현재 사본이 다릅니다.")
    source.metadata["model_period_sha256"] = period_sha256
    audit.model(source.metadata, min(days), label, retrospective=True)
    check_feature_periods(source, days, purpose, label=label)
    return source


def truck_forecast(
    source, inputs, drive, region, day, usage, *, split=None, history=False
):
    """모델 C에서 누락된 입력을 과거 평균으로 대체하지 않는다."""
    if split is not None and split.calendar:
        from ..regions import average_for_split
        from .holdout import record_usage

        if source is not None:
            raise ValueError("대전 01시 운영일은 과거 평균 B v2를 사용하세요.")
        record_usage(split.usage_days(day), usage, region)
        return average_for_split(inputs, split, drive, day)
    if source is None:
        from .holdout import record_usage

        record_usage([day], usage, region)
        return inputs.load_average(drive, day)
    forecast = source(day, usage=usage)
    if history:
        # E0-A 28열은 배차 예측기와 별도로 실제 과거 평균 4열만 받는다.
        forecast.mileage_average = inputs.load_average(drive, day)
    return forecast
