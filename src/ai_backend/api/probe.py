"""로컬 연동 검증용 Prediction 대역. 외부 DB나 메시지 브로커에 쓰지 않는다."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from time import perf_counter
from urllib.parse import quote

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

    async def submit(
        self, client: httpx.AsyncClient, request: PredictRequest, now
    ) -> list[Attempt]:
        """동일 바이트로 최대 두 번 전송한다. 성공 확정 전에는 현행 기준을 바꾸지 않는다."""
        at = request.base_time
        if (
            request.tenant_id != self.tenant
            or request.request_id in self._sent
            or request.policy_seq <= self._seq
            or (self._at is not None and at <= self._at)
            or not self._matches(request)
            or not at <= now() < at + PERIOD
        ):
            return []
        self._sent.add(request.request_id)
        self._seq, self._at = request.policy_seq, at
        body = request.model_dump_json(by_alias=True).encode()
        path = f"/api/v1/tenants/{quote(self.tenant, safe='')}/predict"
        attempts = []
        for _ in range(2):
            if self._seq != request.policy_seq or now() >= at + PERIOD:
                break
            start = perf_counter()
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    result = await client.post(
                        path,
                        content=body,
                        headers={"Content-Type": "application/json"},
                        timeout=TIMEOUT_SECONDS,
                    )
            except (TimeoutError, httpx.TransportError) as exc:
                attempts.append(Attempt(type(exc).__name__, perf_counter() - start, 0))
                continue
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
            except ValueError:
                attempts[-1] = Attempt("invalid_response", elapsed, len(result.content))
                break
            # 늦은 응답은 뒤 회차가 실패했어도 되살리지 않는다.
            applied = now()
            if (
                self._seq == request.policy_seq
                and at <= applied < response.policy_until
            ):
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
                self.latest = Event(response, applied)
                self.published.add(request.request_id)
            break
        return attempts

    def fieldops(self, snapshot, *, checked_at: datetime | None = None):
        """최신 현장 재고와 대조한다. 만료 뒤에는 유효한 기준만 남겨 기존 규칙을 사용한다."""
        at = checked_at or snapshot.at
        if not snapshot.at <= at < snapshot.at + PERIOD:
            raise ValueError("현재 회차의 재고를 다시 조회하세요.")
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
