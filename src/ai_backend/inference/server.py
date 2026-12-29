"""서울·대전 운영 추론 서버. 학습 플랫폼과 지정일 검증 CLI에서 독립적으로 실행한다."""

import argparse
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext

from fastapi import FastAPI

from ai_backend.api.main import ServiceUnavailable, create_app
from ai_backend.api.prediction_input import PredictRequest

from .auth import TENANT_REGIONS, prediction_router

type Predictor = Callable[[PredictRequest], dict]
type OpenPredictors = Callable[[], AbstractAsyncContextManager[Mapping[str, Predictor]]]


def create_server(*, open_predictors: OpenPredictors | None = None) -> FastAPI:
    """프로세스 기동 시 지역별 추론기를 열고 종료할 때 자원을 반납한다.

    공급자는 지역명으로 추론기를 제공한다. 모델이 없는 지역은 비워 둔다.
    앱을 만들 때 두 지역의 인증 설정을 검사한다. 모델이 없는 지역은 인증 후 503이다.
    """
    predictors: dict[str, Predictor] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        source = open_predictors() if open_predictors is not None else nullcontext({})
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
