"""운영 모델 C의 세 구간 수요를 Prediction v1의 누적 수요와 재고 전망에 연결한다."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ai_backend.api.full_plan import TenantModels, full_plan, truck_targets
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
from .releases import Bundle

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
        for target in HORIZON.targets:
            values = np.asarray(outputs[target], dtype=np.float64)
            if values.shape != (len(keys),) or not np.isfinite(values).all():
                raise ValueError(f"모델 C 출력의 크기 또는 값 오류 · {target}")
            columns.append(values.tolist())
        # Demand는 음수 건수만 0으로 제한한다. 재고 부족 규모와 소수점은 유지한다.
        return {
            key: StationForecast(Demand(a, b), Demand(c, d), Demand(e, f))
            for key, a, b, c, d, e, f in zip(keys, *columns, strict=True)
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


def forecast_response(
    request: PredictRequest,
    bundle: Bundle,
    sources: FeatureInputs | None = None,
    *,
    rule_ranges: Mapping[str, InventoryRange] | None = None,
) -> dict:
    """번호 변환 이후 호출한다. 정책이 연결되기 전에는 예측과 유효한 재고 기준만 제공한다."""
    batch = build_features(request, bundle, sources)
    models = TenantModels(
        region=bundle.region,
        predictor=RoundPredictor(bundle.forecast, batch),
        forecast_version=bundle.forecast.ref.version,
    )
    # 지정일 검증과 같은 누적 수요·재고·응답 규칙을 쓴다. 정책 F는 등록하지 않는다.
    if isinstance(request, FullRequest):
        return full_plan(request, models, rule_ranges=rule_ranges)
    return truck_targets(request, models)
