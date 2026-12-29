"""지자체 단위 Prediction HTTP 경계. 학습 런타임과 대시보드 없이 실행한다."""

import logging
from collections.abc import Callable
from datetime import timedelta
from hashlib import sha256
from typing import Literal

from fastapi import APIRouter, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import Lifespan

from .prediction_input import PredictRequest, StationInput, WireModel
from .prediction_output import PredictResponse, checked_response

logger = logging.getLogger(__name__)


class ServiceUnavailable(Exception):
    """모델 미지원과 구분되는 일시적 추론 장애."""


class Error(WireModel):
    request_id: str | None
    code: Literal[
        "INVALID_JSON", "INVALID_REQUEST", "INFERENCE_ERROR", "SERVICE_UNAVAILABLE"
    ]
    message: str
    field: str | None
    retryable: bool


def _error(status, request_id, message, field=None):
    code = {
        400: "INVALID_JSON",
        422: "INVALID_REQUEST",
        500: "INFERENCE_ERROR",
        503: "SERVICE_UNAVAILABLE",
    }[status]
    error = Error(
        requestId=request_id,
        code=code,
        message=message,
        field=field,
        retryable=status >= 500,
    )
    return JSONResponse(error.model_dump(by_alias=True), status_code=status)


def _field(location):
    path = ""
    for key in location:
        if key in (
            "body",
            "FULL_PLAN",
            "TRUCK_TARGETS",
            "FullAvailable",
            "FullMissing",
            "TargetsAvailable",
            "TargetsMissing",
        ):
            continue
        path += f"[{key}]" if isinstance(key, int) else ("." if path else "") + key
    return path or None


def unsupported_station(station: StationInput) -> dict:
    return {
        "stationId": station.station_id,
        "centerId": station.center_id,
        "predictionAvailable": False,
        "rlAvailable": False,
        "predictions": None,
        "mileage": None,
    }


def unsupported(request: PredictRequest) -> dict:
    """모델 미등록 상태에서도 수신한 모든 지점에 지원 불가를 명시한다."""
    identity = sha256(request.model_dump_json(by_alias=True).encode()).hexdigest()
    return {
        **request.model_dump(
            by_alias=True, mode="json", exclude={"stations", "centers"}
        ),
        "policyId": f"na-{identity[:32]}",
        "policyVersion": None,
        "forecastVersion": None,
        "policyUntil": (request.base_time + timedelta(minutes=10)).isoformat(),
        "stations": [unsupported_station(s) for s in request.stations],
        "centers": [],
    }


def create_app(
    predict: Callable[[PredictRequest], dict] = unsupported,
    *,
    lifespan: Lifespan[FastAPI] | None = None,
    prediction_router: APIRouter | None = None,
    on_validated: Callable[[PredictResponse], None] | None = None,
) -> FastAPI:
    """계약 검증과 운영 서버가 같은 요청·응답 검사를 사용한다."""
    app = FastAPI(title="모두타 AI 추론 API", version="1.0", lifespan=lifespan)

    @app.exception_handler(400)
    async def unreadable_body(_, exc):
        # 잘못된 UTF-8은 요청 스키마 검사 이전에 FastAPI가 거부한다.
        return _error(400, None, "JSON 본문을 읽을 수 없습니다.")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc: RequestValidationError):
        error = exc.errors()[0]
        if error["type"] == "json_invalid" or (
            exc.body is None and not await request.body()
        ):
            return _error(400, None, "JSON 본문을 읽을 수 없습니다.")
        key = exc.body.get("requestId") if isinstance(exc.body, dict) else None
        field = _field(error["loc"])
        message = "요청 형식 또는 필드 간 조건을 확인하세요."
        if error["type"] == "value_error":
            message = error["msg"].removeprefix("Value error, ")
        return _error(422, key if isinstance(key, str) else None, message, field)

    router = prediction_router if prediction_router is not None else app.router

    @router.post(
        "/api/v1/tenants/{tenantId}/predict",
        operation_id="predictTenant",
        response_model=PredictResponse,
        responses={status: {"model": Error} for status in (400, 422, 500, 503)},
    )
    def predict_tenant(tenantId: str, request: PredictRequest):
        if tenantId != request.tenant_id:
            return _error(
                422,
                request.request_id,
                "경로와 본문의 지자체 ID가 다릅니다.",
                "tenantId",
            )
        try:
            payload = predict(request.model_copy(deep=True))
            response = checked_response(request, payload)
            if on_validated is not None:
                on_validated(response)
            return response
        except ServiceUnavailable:
            return _error(
                503, request.request_id, "추론 서비스를 일시적으로 사용할 수 없습니다."
            )
        except Exception as exc:  # noqa: BLE001 - HTTP 경계에서 내부 오류를 500으로 변환
            # 검증 예외에는 요청 내용이나 내부 모델 출력이 포함될 수 있다.
            logger.error("지자체 추론 또는 응답 검증 실패 error=%s", type(exc).__name__)
            return _error(500, request.request_id, "추론 결과를 제공할 수 없습니다.")

    if prediction_router is not None:
        app.include_router(prediction_router)
    return app


app = create_app()
