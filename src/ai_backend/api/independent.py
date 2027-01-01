"""Prediction v2 HTTP 경계. 한 프로세스에서 지자체별 최신 응답을 재사용한다.

배포 재시작이나 다중 복제본 사이의 저장·발행 순번 검사는 Prediction에서도
수행해야 한다. 이 서버는 운영 DB나 마일리지 원장을 변경하지 않는다.
"""

import logging
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .independent_input import LEAD, REGIONS, SLOT, IndependentRequest, StationRef
from .independent_runtime import IndependentResponse, IndependentRuntime, infer

__all__ = ["IndependentRuntime", "StationRef", "create_independent_app"]

KST = timezone(timedelta(hours=9))
TIMEOUT_SECONDS = 30
logger = logging.getLogger(__name__)
type Resolver = Callable[[str], IndependentRuntime | None]


@dataclass
class _Sequence:
    # 요청 처리 중 버전 전환이나 재시도가 일어나도 이 지자체에서 한 번씩만 실행한다.
    lock: Lock = field(default_factory=Lock)
    seq: int = -1
    last_time: datetime | None = None
    digest: bytes | None = None
    response: IndependentResponse | None = None
    recent_ids: dict[str, bytes] = field(default_factory=dict)

    def reserve(self, request: IndependentRequest):
        body = request.model_dump_json(by_alias=True, exclude_unset=True)
        digest = sha256(body.encode()).digest()
        if request.policy_seq < self.seq or (
            self.last_time is not None and request.base_time < self.last_time
        ):
            raise HTTPException(409, "OUT_OF_ORDER")
        if request.policy_seq == self.seq:
            if digest != self.digest:
                raise HTTPException(409, "REQUEST_CONFLICT")
            return digest, self.response
        if self.recent_ids.get(request.request_id, digest) != digest:
            raise HTTPException(409, "REQUEST_CONFLICT")
        self.recent_ids[request.request_id] = digest
        if len(self.recent_ids) > 144:
            self.recent_ids.pop(next(iter(self.recent_ids)))
        return digest, None

    def accept(self, request: IndependentRequest, digest: bytes):
        # 잘못된 기준판·소속으로 요청한 큰 순번이 정상 요청을 가로막지 않게 한다.
        self.seq, self.last_time = request.policy_seq, request.base_time
        self.digest, self.response = digest, None


def _load(resolve: Resolver, tenant: str):
    if tenant not in REGIONS:
        raise HTTPException(404, "UNKNOWN_TENANT")
    try:
        runtime = resolve(tenant)
    except Exception as exc:  # noqa: BLE001 - 외부 저장소 오류를 정제하는 HTTP 경계
        logger.warning("추론 판본 조회 실패 (%s)", type(exc).__name__)
        raise HTTPException(503, "BUNDLE_UNAVAILABLE") from None
    if not isinstance(runtime, IndependentRuntime) or runtime.region != REGIONS[tenant]:
        raise HTTPException(503, "BUNDLE_UNAVAILABLE")
    return runtime


def active_slot(now: datetime) -> datetime:
    """모델 선택과 준비 상태 검사는 모두 적용 2분 전부터 다음 회차를 사용한다."""
    at = now.astimezone(KST) + LEAD
    return at.replace(minute=at.minute // 10 * 10, second=0, microsecond=0)


def _status(resolve: Resolver, tenant: str, slot: datetime):
    try:
        runtime = _load(resolve, tenant)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        return {"ready": False, "reason": "BUNDLE_UNAVAILABLE"}
    missing = runtime.missing_at(slot)
    return {
        "ready": not missing,
        "missing": missing,
        "bundleVersion": runtime.version,
        "truckPolicy": "T" if runtime.truck is not None else "RULE",
    }


def readiness(resolve, clock, tenants: tuple[str, ...]):
    # 잠금 대기나 S3 조회 중 경계를 넘으면 먼저 조회한 지역까지 함께 다시 검사한다.
    for _ in range(2):
        slot = active_slot(clock())
        rows = {tenant: _status(resolve, tenant, slot) for tenant in tenants}
        if active_slot(clock()) == slot:
            return rows
    # 재검사 중에도 회차가 바뀌면 서로 다른 시점의 판본을 준비 완료로 노출하지 않는다.
    return {tenant: {"ready": False, "reason": "TIMEOUT"} for tenant in tenants}


def execute(request, slot, clock, resolve, invoke):
    tenantId = request.tenant_id
    start = monotonic()

    def check_time():
        if not request.cutoff <= clock() < request.base_time + SLOT:
            raise HTTPException(409, "INVALID_SLOT")
        if monotonic() - start >= TIMEOUT_SECONDS:
            raise HTTPException(503, "TIMEOUT")

    if not slot.lock.acquire(timeout=TIMEOUT_SECONDS):
        raise HTTPException(503, "TIMEOUT")
    try:
        check_time()
        digest, cached = slot.reserve(request)
        # 분리 계약의 캐시도 철회·유예 만료 뒤에는 제공하지 않는다.
        select = (
            getattr(type(resolve), "select", None)
            if hasattr(request, "bind_runtime")
            else None
        )
        if cached is not None and not select:
            check_time()
            return cached
        runtime = _load(
            (
                lambda key: select(
                    resolve, key, request.bundle_version, base_time=request.base_time
                )
            )
            if select
            else resolve,
            tenantId,
        )
        if runtime.version != request.bundle_version or not runtime.supports_cutoff(
            request.cutoff
        ):
            raise HTTPException(409, "BUNDLE_MISMATCH")
        if cached is not None:
            check_time()
            return cached
        try:
            inputs = (
                request.bind_runtime(runtime)
                if hasattr(request, "bind_runtime")
                else request.bind(runtime.stations)
            )
        except (ValueError, OverflowError):
            raise HTTPException(422, "INVALID_STATION_OR_PLAN") from None
        check_time()
        slot.accept(request, digest)
        try:
            response = invoke(request, runtime, inputs)
        except Exception as exc:  # noqa: BLE001 - 외부 모델 예외 본문은 비공개
            logger.warning("독립 추론 응답 생성 실패 (%s)", type(exc).__name__)
            raise HTTPException(500, "INFERENCE_ERROR") from None
        check_time()
        slot.response = response
        return response
    finally:
        slot.lock.release()


def create_independent_app(
    resolve: Resolver,
    *,
    token: str,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """인증된 v2 앱을 생성한다. 모델 공급자와 시계는 연동 시험에서 교체할 수 있다."""
    if (
        not isinstance(token, str)
        or not token
        or not token.isascii()
        or any(c.isspace() for c in token)
    ):
        raise ValueError("공백 없는 내부 호출 토큰을 설정하세요.")
    clock = clock or (lambda: datetime.now(KST))
    slots = {key: _Sequence() for key in REGIONS}
    app = FastAPI(
        title="모두타 독립 정책 추론", version="2.1", docs_url=None, redoc_url=None
    )

    def authenticate(
        auth: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ):
        if auth is None or not secrets.compare_digest(
            auth.credentials.encode(), token.encode()
        ):
            raise HTTPException(
                401, "UNAUTHORIZED", headers={"WWW-Authenticate": "Bearer"}
            )

    private = [Depends(authenticate)]

    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        code = 400 if any(e["type"] == "json_invalid" for e in exc.errors()) else 422
        return JSONResponse({"detail": "INVALID_REQUEST"}, status_code=code)

    @app.get("/healthz")
    def live():
        return {"status": "ok"}

    @app.get("/readyz", dependencies=private)
    def ready():
        tenants = readiness(resolve, clock, tuple(REGIONS))
        ok = all(row["ready"] for row in tenants.values())
        return JSONResponse(
            {"ready": ok, "tenants": tenants}, status_code=200 if ok else 503
        )

    @app.get("/readyz/{tenantId}", dependencies=private)
    def ready_tenant(tenantId: str):
        status = readiness(resolve, clock, (tenantId,))[tenantId]
        return JSONResponse(status, status_code=200 if status["ready"] else 503)

    @app.post(
        "/api/v2/tenants/{tenantId}/predict",
        dependencies=private,
        response_model=IndependentResponse,
        responses={
            code: {"description": detail}
            for code, detail in (
                (400, "잘못된 JSON"),
                (401, "인증 실패"),
                (409, "순번·시각·판본 충돌"),
                (422, "잘못된 입력"),
                (500, "추론 오류"),
                (503, "미준비 또는 시간 초과"),
            )
        },
    )
    def predict(tenantId: str, request: IndependentRequest):
        if tenantId != request.tenant_id:
            raise HTTPException(422, "WRONG_TENANT")
        return execute(request, slots[tenantId], clock, resolve, infer)

    return app
