"""HTTP 요청별로 운영 지표만 모은다. 본문·자격 증명·예외 메시지는 저장하지 않는다."""

import json
import logging
from contextvars import ContextVar
from time import perf_counter

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ai_backend.api.prediction_output import PredictResponse

LOG = logging.getLogger(__name__)
# FastAPI의 동기 추론 워커에도 같은 요청의 집계 객체가 전달된다.
_current: ContextVar[dict | None] = ContextVar("prediction_metrics", default=None)
_ERRORS = {
    400: "INVALID_JSON",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    422: "INVALID_REQUEST",
    500: "INFERENCE_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


def record(**metrics) -> None:
    if (summary := _current.get()) is not None:
        summary.update(metrics)


def record_response(response: PredictResponse) -> None:
    """원 요청의 모든 지점을 복원하고 응답 검사를 통과한 뒤에만 제공률을 계산한다."""
    total = len(response.stations)
    forecasts = sum(row.prediction_available for row in response.stations)
    policies = sum(row.rl_available for row in response.stations)
    record(
        forecastVersion=response.forecast_version,
        policyVersion=response.policy_version,
        predictionCount=forecasts,
        policyCount=policies,
        predictionRate=forecasts / total if total else None,
        policyRate=policies / total if total else None,
    )


async def monitor(
    handler: ASGIApp, scope: Scope, receive: Receive, send: Send, region: str | None
) -> None:
    """인증 전부터 응답 전송까지 한 번의 HTTP 시도를 기록한다."""
    start = perf_counter()
    summary = {"event": "prediction", "region": region, "stage": "request"}
    token = _current.set(summary)
    status = 500

    async def capture(message: Message) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        await send(message)

    try:
        await handler(scope, receive, capture)
    finally:
        _current.reset(token)
        summary.update(
            httpStatus=status, durationMs=round((perf_counter() - start) * 1000, 3)
        )
        if status == 200:
            summary.pop("stage")
        else:
            summary["errorCode"] = _ERRORS.get(status, "HTTP_ERROR")
        LOG.log(
            logging.INFO if status == 200 else logging.WARNING,
            json.dumps(summary, separators=(",", ":")),
        )
