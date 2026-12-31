"""서울·대전 운영 추론 서버. 학습 플랫폼과 지정일 검증 CLI에서 독립적으로 실행한다."""

import argparse
import logging
import os
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

from fastapi import FastAPI
from pydantic import TypeAdapter

from ai_backend.api.main import ServiceUnavailable, create_app
from ai_backend.api.prediction_input import PredictRequest, StoredId

from .auth import TENANT_REGIONS, prediction_router
from .health import register_checks
from .telemetry import record, record_response

if TYPE_CHECKING:
    from .features import FeatureInputs
    from .mileage import MileageProvider
    from .releases import Bundle
    from .truck import TruckProvider

type Predictor = Callable[[PredictRequest], dict]
type OpenPredictors = Callable[[], AbstractAsyncContextManager[Mapping[str, Predictor]]]


def create_server(
    *,
    open_predictors: OpenPredictors | None = None,
    infer: Callable[[PredictRequest, "Bundle"], dict] | None = None,
    feature_provider: Callable[[PredictRequest, "Bundle"], "FeatureInputs"]
    | None = None,
    mileage_provider: "MileageProvider | None" = None,
    truck_provider: "TruckProvider | None" = None,
) -> FastAPI:
    """프로세스 기동 시 지역별 추론기를 열고 종료할 때 자원을 반납한다.

    공급자는 지역명으로 추론기를 제공한다. 모델이 없는 지역은 비워 둔다.
    앱을 만들 때 두 지역의 인증 설정을 검사한다. 모델이 없는 지역은 인증 후 503이다.
    """
    if any(
        p is not None for p in (feature_provider, mileage_provider, truck_provider)
    ) and (open_predictors is not None or infer is not None):
        raise ValueError(
            "실시간 입력 공급자는 기본 운영 추론기에만 연결할 수 있습니다."
        )
    predictors: dict[str, Predictor] = {}
    bucket = os.environ.get("MODUTA_MODEL_BUCKET", "").strip()

    @asynccontextmanager
    async def regional_predictors(app: FastAPI):
        from .forecast import combine_policy, forecast_response
        from .mileage import predict_mileage
        from .releases import open_models
        from .station_mapping import infer_mapped
        from .truck import predict_truck_targets

        def forecast(request, bundle):
            record(stage="feature_provider")
            try:
                sources = (
                    feature_provider(request, bundle)
                    if feature_provider is not None
                    else None
                )
            except OSError as exc:
                # 직접 재시도하지 않는다. Prediction이 동일한 회차를 한 번 다시 보낸다.
                raise ServiceUnavailable from exc
            truck = predict_truck_targets(request, bundle, truck_provider)
            mileage = predict_mileage(
                request, bundle, mileage_provider, sources=sources
            )
            record(
                truckStatus=truck.status,
                truckCenterCount=len(truck.by_center),
                truckCount=sum(len(rows) for rows in truck.by_center.values()),
                averageVersion=truck.average_version[:128]
                if truck.average_version
                else None,
                truckExcluded=Counter(truck.excluded.values()),
                mileageStatus=mileage.status,
                mileageCount=len(mileage.offers),
                mileageVersion=mileage.version,
            )
            return forecast_response(
                request,
                bundle,
                sources,
                rule_ranges=truck.ranges if truck_provider is not None else None,
                policy=combine_policy(request, bundle, mileage, truck),
            )

        async with open_models(bucket) as models:
            app.state.models = models

            def predict_with_models(request: PredictRequest):
                store = models[TENANT_REGIONS[request.tenant_id]]
                record(stage="stations")
                table = store.stations.select(request.base_time)
                record(stage="model")
                bundle = store.select(request.base_time)
                record(stage="mapping", releaseVersion=bundle.release.version)
                return infer_mapped(
                    request,
                    bundle,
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
        record(
            requestId=request.request_id[:128],
            baseTime=request.base_time.isoformat(),
            planType=request.plan_type,
            policySeq=request.policy_seq,
            stationCount=len(request.stations),
            stage="predictor",
        )
        region = TENANT_REGIONS.get(request.tenant_id)
        if region is None or region not in predictors:
            raise ServiceUnavailable
        result = predictors[region](request)
        record(stage="response")
        # 지정일 검증 CLI의 긴 실험 판본은 유지하고 운영 응답에만 저장 한도를 적용한다.
        for name in ("forecastVersion", "policyVersion"):
            if result[name] is not None and len(result[name]) > 40:
                raise ValueError("운영 모델 판본은 40자 이하여야 합니다.")
        return result

    app = create_app(
        predict,
        lifespan=lifespan,
        prediction_router=prediction_router(),
        on_validated=record_response,
    )
    register_checks(app, predictors)
    # 지정일 CLI와 응답 모델을 공유하므로 이 운영 앱의 OpenAPI에만 저장 제한을 적용한다.
    schemas = app.openapi()["components"]["schemas"]
    for model in ("FullResponse", "TargetsResponse"):
        for field in ("forecastVersion", "policyVersion"):
            schemas[model]["properties"][field].update(
                TypeAdapter(StoredId | None).json_schema()
            )
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", choices=("v1", "v2", "split"), default="v1")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1~65535 사이여야 합니다.")
    # 기본 root 레벨을 바꾸면 SDK나 외부 라이브러리의 로그까지 활성화된다.
    logger = logging.getLogger("ai_backend.inference")
    logger.setLevel(logging.INFO)
    if not logger.hasHandlers():
        logger.addHandler(logging.StreamHandler())
    if args.mode == "split":
        from ai_backend.inference.split import create_app as factory
    elif args.mode == "v2":
        from ai_backend.api.independent_bundle import create_app as factory
    else:
        factory = create_server
    uvicorn.run(
        factory(), host=args.host, port=args.port, lifespan="on", access_log=False
    )


if __name__ == "__main__":
    main()
