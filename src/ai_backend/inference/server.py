"""서울·대전 운영 추론 서버. 학습 플랫폼과 지정일 검증 CLI에서 독립적으로 실행한다."""

import argparse
import logging
import os
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

from fastapi import FastAPI

from ai_backend.api.main import ServiceUnavailable, create_app
from ai_backend.api.prediction_input import PredictRequest

from .auth import TENANT_REGIONS, prediction_router

if TYPE_CHECKING:
    from .features import FeatureInputs
    from .mileage import MileageProvider
    from .releases import Bundle

type Predictor = Callable[[PredictRequest], dict]
type OpenPredictors = Callable[[], AbstractAsyncContextManager[Mapping[str, Predictor]]]


def create_server(
    *,
    open_predictors: OpenPredictors | None = None,
    infer: Callable[[PredictRequest, "Bundle"], dict] | None = None,
    feature_provider: Callable[[PredictRequest, "Bundle"], "FeatureInputs"]
    | None = None,
    mileage_provider: "MileageProvider | None" = None,
) -> FastAPI:
    """프로세스 기동 시 지역별 추론기를 열고 종료할 때 자원을 반납한다.

    공급자는 지역명으로 추론기를 제공한다. 모델이 없는 지역은 비워 둔다.
    앱을 만들 때 두 지역의 인증 설정을 검사한다. 모델이 없는 지역은 인증 후 503이다.
    """
    if (feature_provider is not None or mileage_provider is not None) and (
        open_predictors is not None or infer is not None
    ):
        raise ValueError(
            "실시간 입력 공급자는 기본 운영 추론기에만 연결할 수 있습니다."
        )
    predictors: dict[str, Predictor] = {}
    bucket = os.environ.get("MODUTA_MODEL_BUCKET", "").strip()

    @asynccontextmanager
    async def regional_predictors(app: FastAPI):
        from .forecast import forecast_response
        from .mileage import predict_mileage
        from .releases import open_models
        from .station_mapping import infer_mapped

        def forecast(request, bundle):
            sources = (
                feature_provider(request, bundle)
                if feature_provider is not None
                else None
            )
            response = forecast_response(request, bundle, sources)
            mileage = predict_mileage(request, bundle, mileage_provider)
            # v1은 트럭 목표와 함께만 게시한다. 목표 연결 전에는 내부 제안만 검증한다.
            logging.getLogger(__name__).info(
                "E0-A region=%s version=%s status=%s stations=%d",
                bundle.region,
                mileage.version,
                mileage.status,
                len(mileage.offers),
            )
            return response

        async with open_models(bucket) as models:
            app.state.models = models

            def predict_with_models(request: PredictRequest):
                store = models[TENANT_REGIONS[request.tenant_id]]
                table = store.stations.select(request.base_time)
                return infer_mapped(
                    request,
                    store.select(request.base_time),
                    table,
                    infer if infer is not None else forecast,
                )

            try:
                yield dict.fromkeys(models, predict_with_models)
            finally:
                del app.state.models

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if open_predictors is not None:
            source = open_predictors()
        else:
            source = regional_predictors(app) if bucket else nullcontext({})
        async with source as loaded:
            if set(loaded).difference(TENANT_REGIONS.values()):
                raise ValueError("등록되지 않은 추론 지역입니다.")
            if not all(callable(predict) for predict in loaded.values()):
                raise ValueError("지역별 추론기를 확인하세요.")
            # 요청마다 모델을 다시 열지 않는다. 다른 앱의 공급자와도 공유하지 않는다.
            predictors.update(loaded)
            try:
                yield
            finally:
                predictors.clear()

    def predict(request: PredictRequest) -> dict:
        region = TENANT_REGIONS.get(request.tenant_id)
        if region is None or region not in predictors:
            raise ServiceUnavailable
        return predictors[region](request)

    return create_app(predict, lifespan=lifespan, prediction_router=prediction_router())


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1~65535 사이여야 합니다.")
    uvicorn.run(create_server(), host=args.host, port=args.port, lifespan="on")


if __name__ == "__main__":
    main()
