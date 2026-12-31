"""운영 Prediction 전용 인증. 서버에는 지자체별 AI 토큰의 해시만 주입한다."""

import os
import re
from hashlib import sha256
from hmac import compare_digest
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from ai_backend.api.main import Error
from ai_backend.api.prediction_input import WireModel

from .telemetry import monitor, record

TENANT_REGIONS = {"001": "seoul", "002": "daejeon"}
SERVICE = "X-Internal-Service"
TOKEN = "X-Internal-Token"
TENANT = "X-Tenant-ID"
TRACE = "X-Request-ID"


def _load_hashes() -> dict[str, bytes]:
    hashes = {}
    for tenant in TENANT_REGIONS:
        name = f"MODUTA_AI_TOKEN_SHA256_{tenant}"
        value = os.environ.get(name, "")
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{name}에 소문자 SHA-256 해시를 설정하세요.")
        digest = bytes.fromhex(value)
        if digest in hashes.values():
            raise ValueError("지자체별 AI 전용 토큰은 서로 달라야 합니다.")
        hashes[tenant] = digest
    return hashes


class AccessError(WireModel):
    request_id: None = None
    code: Literal["UNAUTHORIZED", "FORBIDDEN"]
    message: str
    field: None = None
    retryable: Literal[False] = False


def _denied(status: Literal[401, 403]) -> JSONResponse:
    # 인증 전에는 요청 본문을 읽지 않고 헤더 값도 응답으로 돌려주지 않는다.
    if status == 401:
        error = AccessError(code="UNAUTHORIZED", message="호출자 인증에 실패했습니다.")
    else:
        error = AccessError(
            code="FORBIDDEN", message="요청한 지자체의 권한이 없습니다."
        )
    return JSONResponse(error.model_dump(by_alias=True), status_code=status)


def _single(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) != 1:
        return None
    value = values[0]
    if not value or value.strip() != value or "," in value:
        return None
    return value


def prediction_router(*, split: bool = False) -> APIRouter:
    """모델을 열기 전에 자격 설정을 검사하고, JSON 파싱 전에 호출자를 확인한다."""
    hashes = _load_hashes()

    class PredictionRoute(APIRoute):
        async def handle(self, scope, receive, send):
            if scope["method"] != "POST":
                return await super().handle(scope, receive, send)
            region = TENANT_REGIONS.get(scope["path_params"]["tenantId"])
            await monitor(super().handle, scope, receive, send, region)

        def __init__(self, *args, **kwargs):
            kwargs["openapi_extra"] = {
                "parameters": [
                    {"in": "header", "name": name, "required": True, "schema": schema}
                    for name, schema in (
                        (SERVICE, {"type": "string", "enum": ["prediction"]}),
                        (TOKEN, {"type": "string", "format": "password"}),
                        (TENANT, {"type": "string", "enum": list(TENANT_REGIONS)}),
                        (TRACE, {"type": "string", "minLength": 1}),
                    )
                ]
            }
            super().__init__(*args, **kwargs)

        def get_route_handler(self):
            handle = super().get_route_handler()

            async def authenticated(request: Request):
                tenant = _single(request, TENANT)
                token = _single(request, TOKEN)
                if (
                    _single(request, SERVICE) != "prediction"
                    or tenant not in hashes
                    or not token
                    or not compare_digest(
                        # Starlette가 latin-1로 읽은 헤더의 원래 바이트를 비교한다.
                        sha256(token.encode("latin-1")).digest(),
                        hashes[tenant],
                    )
                ):
                    return (
                        JSONResponse({"detail": "UNAUTHORIZED"}, 401)
                        if split
                        else _denied(401)
                    )
                if split and request.path_params["tenantId"] not in hashes:
                    return JSONResponse({"detail": "UNKNOWN_TENANT"}, 404)
                if tenant != request.path_params["tenantId"]:
                    return (
                        JSONResponse({"detail": "FORBIDDEN"}, 403)
                        if split
                        else _denied(403)
                    )
                trace = _single(request, TRACE)
                if not trace:
                    if split:
                        return JSONResponse({"detail": "INVALID_REQUEST"}, 422)
                    error = Error(
                        requestId=None,
                        code="INVALID_REQUEST",
                        field=TRACE,
                        message="요청 추적 번호를 하나만 보내세요.",
                        retryable=False,
                    )
                    return JSONResponse(
                        error.model_dump(by_alias=True), status_code=422
                    )
                record(traceId=trace[:128])
                return await handle(request)

            return authenticated

    return APIRouter(
        route_class=PredictionRoute,
        responses={}
        if split
        else {status: {"model": AccessError} for status in (401, 403)},
    )
