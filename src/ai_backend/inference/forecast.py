"""운영 모델 C의 세 구간 수요를 Prediction v1의 누적 수요와 재고 전망에 연결한다."""

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ai_backend.api.full_plan import RoundPolicy, TenantModels, full_plan, truck_targets
from ai_backend.api.main import ServiceUnavailable
from ai_backend.api.prediction_input import FullRequest, PredictRequest
from ai_backend.rebalancing.contracts import (
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
)

from .artifacts import HORIZON, Component
from .features import FeatureInputs, ForecastBatch, build_features
from .mileage import MileageResult
from .releases import Bundle
from .telemetry import record
from .truck import TruckResult

LOG = logging.getLogger(__name__)


def predict_intervals(
    component: Component, batch: ForecastBatch
) -> dict[str, StationForecast]:
    """배치 전체를 타깃별 한 번씩 계산한다. 파일이나 사전 순서에 의존하지 않는다."""
    keys = batch.station_numbers
    features = batch.features
    scorer = component.scorer
    if (
        scorer is None
        or features.schema.names != component.manifest["feature_columns"]
        or features.num_rows != len(keys)
        or len(set(keys)) != len(keys)
    ):
        raise ServiceUnavailable
    if not keys:
        return {}

    try:
        with component.predict_lock:
            outputs = scorer.predict(features)
        if outputs.keys() != set(HORIZON.targets):
            raise ValueError("모델 C의 대여·반납 6개 출력이 필요합니다.")
        columns = []
        valid = np.ones(len(keys), dtype=bool)
        for target in HORIZON.targets:
            values = np.asarray(outputs[target], dtype=np.float64)
            if values.shape != (len(keys),):
                raise ValueError(f"모델 C 출력의 크기 오류 · {target}")
            valid &= np.isfinite(values)
            columns.append(values.tolist())
        record(nonFiniteCount=int((~valid).sum()))
        if not valid.any():
            raise ValueError("정상적인 대여·반납 예측을 제공할 지점이 없습니다.")
        if not valid.all():
            LOG.warning(
                "수요 예측 보류 version=%s stations=%d",
                component.ref.version,
                (~valid).sum(),
            )
        # Demand는 음수 건수만 0으로 제한한다. 재고 부족 규모와 소수점은 유지한다.
        return {
            key: StationForecast(Demand(a, b), Demand(c, d), Demand(e, f))
            for key, ok, a, b, c, d, e, f in zip(keys, valid, *columns, strict=True)
            if ok
        }
    except Exception as exc:
        LOG.warning(
            "수요 예측 실패 version=%s error=%s",
            component.ref.version,
            type(exc).__name__,
        )
        raise ServiceUnavailable from exc


@dataclass(frozen=True)
class RoundPredictor:
    """한 요청의 변환이 끝난 피처에만 연결하는 수요 예측기."""

    component: Component
    batch: ForecastBatch
    internal_120m = True

    def predict(
        self, snapshot: NetworkSnapshot, *, full_plan: bool
    ) -> dict[str, StationForecast]:
        return predict_intervals(self.component, self.batch)


def combine_policy(
    request: PredictRequest, bundle: Bundle, mileage: MileageResult, truck: TruckResult
) -> RoundPolicy | None:
    """v1은 두 정책이 모두 준비된 지점만 지원한다. 0P와 NONE은 유효하다."""
    if (
        mileage.status not in {"available", "exhausted"}
        or mileage.version != bundle.mileage.ref.version
        or truck.status != "available"
    ):
        return None
    proposals = {}
    for station in request.stations:
        key = station.station_id
        offer = mileage.offers.get(key)
        target = truck.by_center.get(station.center_id, {}).get(key)
        if offer is not None and target is not None and key in truck.ranges:
            proposals[key] = (offer.display, target.goal)
    return RoundPolicy(bundle.release.version, proposals) if proposals else None


def forecast_response(
    request: PredictRequest,
    bundle: Bundle,
    sources: FeatureInputs | None = None,
    *,
    rule_ranges: Mapping[str, InventoryRange] | None = None,
    policy: RoundPolicy | None = None,
) -> dict:
    """번호 변환 후 수요 예측이 가능한 지점에만 이번 회차 정책을 결합한다."""
    record(stage="features")
    batch = build_features(request, bundle, sources)
    # 열 이름이나 공급자가 보낸 문자열은 기록하지 않고 제외 유형만 집계한다.
    record(
        stage="forecast",
        featureExcluded=Counter(
            reason.partition(":")[0] for reason in batch.excluded.values()
        ),
    )
    models = TenantModels(
        region=bundle.region,
        predictor=RoundPredictor(bundle.forecast, batch),
        forecast_version=bundle.forecast.ref.version,
    )
    # 지정일 검증과 같은 누적 수요·재고·응답 규칙을 쓴다. 정책 F는 등록하지 않는다.
    if isinstance(request, FullRequest):
        return full_plan(request, models, rule_ranges=rule_ranges, policy=policy)
    return truck_targets(request, models, policy=policy)
