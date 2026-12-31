"""로컬 연동 검증용 Prediction 대역. 외부 DB나 메시지 브로커에 쓰지 않는다."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from time import perf_counter
from urllib.parse import quote
from uuid import uuid4

import httpx

from ai_backend.rebalancing.contracts import InventoryRange, PolicyDecision, PolicyInput
from ai_backend.rebalancing.engine.core import planning_period
from ai_backend.rebalancing.fieldops import Direction, TruckGoal

from .prediction_input import Band, CurrentPlan, PredictRequest, TargetsRequest
from .prediction_output import (
    FullResponse,
    PredictResponse,
    TargetsTask,
    checked_response,
)

TIMEOUT_SECONDS = 30
PERIOD = timedelta(minutes=10)
LEAD = timedelta(minutes=2)


@dataclass(frozen=True)
class Attempt:
    status: str
    seconds: float
    response_bytes: int


@dataclass(frozen=True)
class Event:
    response: PredictResponse
    applied_at: datetime


@dataclass
class PredictionProbe:
    """단일 지자체·단일 이벤트 루프에서만 사용한다. 발행 기록은 프로세스 종료 시 사라진다."""

    tenant: str
    plans: dict[str, CurrentPlan] = field(default_factory=dict, init=False)
    latest: Event | None = field(default=None, init=False)
    published: set[str] = field(default_factory=set, init=False)
    _seq: int = field(default=-1, init=False)
    _at: datetime | None = field(default=None, init=False)
    _sent: set[str] = field(default_factory=set, init=False)
    _pending: tuple[PredictRequest, Event] | None = field(
        default=None, init=False, repr=False
    )

    def current(self, center, at):
        plan = self.plans.get(center)
        return plan if plan and plan.valid_from <= at < plan.valid_until else None

    def _matches(self, request):
        if not isinstance(request, TargetsRequest):
            return True
        for center in request.centers:
            current = self.current(center.center_id, request.base_time)
            sent = center.current_plan
            if not current or (
                current.plan_id != sent.plan_id
                or current.valid_from != sent.valid_from
                or current.valid_until != sent.valid_until
                or {b.station_id: b for b in current.stations}
                != {b.station_id: b for b in sent.stations}
            ):
                return False
        return True

    def publish_due(self, now: datetime) -> bool:
        """먼저 도착한 결과는 적용 경계에 한 번만 발행하고 만료·계획 교체 시 버린다."""
        if self._pending is None:
            return False
        request, event = self._pending
        if now < event.applied_at:
            return False
        self._pending = None
        response = event.response
        if (
            self._seq != request.policy_seq
            or now >= response.policy_until
            or not self._matches(request)
        ):
            return False
        if isinstance(response, FullResponse):
            self.plans = {
                c.center_id: CurrentPlan(
                    planId=c.plan_id,
                    validFrom=c.valid_from.isoformat(),
                    validUntil=c.valid_until.isoformat(),
                    stations=[
                        Band(
                            stationId=b.station_id,
                            minInventory=b.min_inventory,
                            targetInventory=b.target_inventory,
                            maxInventory=b.max_inventory,
                        )
                        for b in c.stations
                    ],
                )
                for c in response.centers
            }
        self.latest = event
        self.published.add(request.request_id)
        return True

    async def submit(
        self, client: httpx.AsyncClient, request: PredictRequest, now
    ) -> list[Attempt]:
        """동일 바이트로 최대 두 번 전송한다. 성공 확정 전에는 현행 기준을 바꾸지 않는다."""
        at = request.base_time
        started = now()
        self.publish_due(started)
        if (
            request.tenant_id != self.tenant
            or request.request_id in self._sent
            or request.policy_seq <= self._seq
            or (self._at is not None and at <= self._at)
            or not self._matches(request)
            or not at - LEAD <= started < at + PERIOD
        ):
            return []
        # 대기 중 호출자가 요청을 바꿔도 응답 검증은 최초 전송한 기준으로 한다.
        request = request.model_copy(deep=True)
        self._sent.add(request.request_id)
        self._seq, self._at = request.policy_seq, at
        body = request.model_dump_json(by_alias=True).encode()
        path = f"/api/v1/tenants/{quote(self.tenant, safe='')}/predict"
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": client.headers.get("X-Request-ID") or uuid4().hex,
        }
        attempts = []
        for _ in range(2):
            if (
                self._seq != request.policy_seq
                or now() >= at + PERIOD
                or not self._matches(request)
            ):
                break
            start = perf_counter()
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    result = await client.post(
                        path,
                        content=body,
                        headers=headers,
                        timeout=TIMEOUT_SECONDS,
                        follow_redirects=False,
                    )
            except (
                TimeoutError,
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.ProxyError,
            ) as exc:
                attempts.append(Attempt(type(exc).__name__, perf_counter() - start, 0))
                continue
            except httpx.RequestError as exc:
                attempts.append(Attempt(type(exc).__name__, perf_counter() - start, 0))
                break
            elapsed = perf_counter() - start
            status = (
                "timeout" if elapsed >= TIMEOUT_SECONDS else str(result.status_code)
            )
            attempts.append(Attempt(status, elapsed, len(result.content)))
            if status in {"500", "503", "timeout"}:
                continue
            if status != "200":
                break
            try:
                response = checked_response(request, result.json())
            except (ValueError, OverflowError, RecursionError):
                attempts[-1] = Attempt("invalid_response", elapsed, len(result.content))
                break
            # 늦은 응답은 뒤 회차가 실패했어도 되살리지 않는다.
            received = now()
            if self._seq == request.policy_seq and received < response.policy_until:
                self._pending = request, Event(response, max(at, received))
                self.publish_due(received)
            break
        return attempts

    def fieldops(self, snapshot, *, checked_at: datetime | None = None):
        """최신 현장 재고와 대조한다. 만료 뒤에는 유효한 기준만 남겨 기존 규칙을 사용한다."""
        at = checked_at or snapshot.at
        if not snapshot.at <= at < snapshot.at + PERIOD:
            raise ValueError("현재 회차의 재고를 다시 조회하세요.")
        self.publish_due(at)
        bands = {}
        for center in snapshot.centers:
            plan = self.current(center.center_id, at)
            if not plan:
                continue
            for b in plan.stations:
                station = snapshot.by_station.get(b.station_id)
                if (
                    station
                    and station.center_id == center.center_id
                    and b.max_inventory <= station.capacity
                ):
                    bands[b.station_id] = InventoryRange(
                        b.min_inventory, b.target_inventory, b.max_inventory
                    )
        decision = PolicyDecision(PolicyInput(snapshot, {}, bands), {})
        goals = {}
        event = self.latest
        if event and event.applied_at <= at < event.response.policy_until:
            for c in event.response.centers:
                plan = self.current(c.center_id, at)
                if not plan or plan.plan_id != c.plan_id:
                    continue
                for row in c.stations:
                    if isinstance(row, TargetsTask) and row.station_id in bands:
                        goals[row.station_id] = TruckGoal(
                            event.response.base_time,
                            planning_period(plan.valid_from),
                            Direction[row.truck_action],
                            row.truck_target_inventory,
                        )
        return decision, goals
