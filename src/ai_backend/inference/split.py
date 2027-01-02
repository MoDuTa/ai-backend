"""Prediction의 독립 호출 계약. 외부 입력은 요청한 기능에 필요한 필드로 제한한다."""

import logging
from datetime import datetime
from functools import cached_property
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, model_validator

from ai_backend.api.full_plan import _predictions
from ai_backend.api.independent import KST, _Sequence, execute, readiness
from ai_backend.api.independent_input import (
    LEAD,
    REGIONS,
    SLOT,
    IndependentRequest,
    NoOperations,
    Operations,
    StationRecord,
)
from ai_backend.api.independent_runtime import Work, _forecast
from ai_backend.api.prediction_input import (
    Count,
    Identifier,
    Round,
    StoredId,
    WireModel,
)
from ai_backend.api.prediction_output import FullHorizons
from ai_backend.rebalancing.contracts import Mileage, PolicyInput
from ai_backend.rebalancing.contracts.independent import (
    HistoricalMileageView,
    MileageView,
)
from ai_backend.rebalancing.observations import E0A_WIDTH, HISTORY_WIDTH
from ai_backend.rebalancing.policies import ForecastMileage

from .auth import prediction_router
from .split_truck import truck_results


class Failure(WireModel):
    detail: str


class Ready(WireModel):
    ready: bool
    missing: list[str]
    bundle_version: StoredId
    truck_policy: Literal["T", "RULE"]


class NotReady(WireModel):
    ready: Literal[False]
    reason: Literal["BUNDLE_UNAVAILABLE", "TIMEOUT"]


class Stations(Round):
    bundle_version: StoredId
    stations: list[StationRecord] = Field(min_length=1)

    @property
    def cutoff(self):
        return self.base_time - LEAD

    @model_validator(mode="after")
    def validate_request(self):
        _ = self.internal
        return self

    @cached_property
    def internal(self):
        return IndependentRequest.model_validate(
            {"planType": "FULL_PLAN", **self.model_dump(mode="json", by_alias=True)}
        )

    def bind_runtime(self, runtime):
        return self.internal.bind(
            runtime.stations, split=True, center_map=runtime.center_map
        )

    def bind(self, refs):
        return self.internal.bind(refs, split=True)


class TruckRequest(Stations):
    plan_type: Literal["FULL_PLAN", "TRUCK_TARGETS"]
    centers: list[Operations | NoOperations]


class Result[T](WireModel):
    available: bool
    reason: str | None
    policy: str | None
    version: StoredId | None
    valid_from: datetime
    valid_until: datetime
    value: T | None


class Proposal(WireModel):
    rental_mileage: Literal[0, 100, 200]
    return_mileage: Literal[0, 100, 200]


class Plan(WireModel):
    plan_id: StoredId
    plan_from: datetime
    plan_until: datetime
    min_inventory: Count
    target_inventory: Count
    max_inventory: Count


class Row(WireModel):
    station_id: Identifier
    center_id: Identifier


class ForecastRow(Row):
    forecast: Result[FullHorizons]


class MileageRow(Row):
    mileage: Result[Proposal]


class TruckRow(Row):
    truck: Result[Work]
    truck_plan: Plan | None = None


class Reply[T](WireModel):
    tenant_id: Identifier
    request_id: Identifier
    policy_seq: Count
    base_time: datetime
    cutoff: datetime
    bundle_version: StoredId
    stations: list[T]


class TruckReply(Reply[TruckRow]):
    plan_type: Literal["FULL_PLAN", "TRUCK_TARGETS"]


RESPONSES = {
    "forecast": Reply[ForecastRow],
    "mileage": Reply[MileageRow],
    "truck": TruckReply,
}


def forecast_results(runtime, inputs):
    # 트럭 회차와 관계없이 세 전망을 항상 같은 기준시각으로 산출한다.
    state, error = _forecast(inputs, runtime.forecast, True, runtime)
    results = {}
    for key, service in inputs.service_ids.items():
        if key not in state.projections:
            results[service] = (None, error or "FORECAST_UNAVAILABLE", None, None)
            continue
        try:
            value = FullHorizons.model_validate(_predictions(state, key, full=True))
            results[service] = ("MODEL_C", None, value, None)
        except (ArithmeticError, ValueError):
            results[service] = (None, "INVALID_FORECAST", None, None)
    return results


def mileage_results(runtime, inputs, *, operating=None):
    if operating:
        operating.check(runtime, inputs)
    offers = {}
    state = PolicyInput(
        inputs.snapshot,
        {},
        region=runtime.region,
        offer_network=runtime.offer_network,
        tashu_operating=operating is not None,
    )
    if runtime.mileage is not None and state.snapshot.at.year in runtime.calendar_years:
        try:
            width = getattr(runtime.mileage, "width", E0A_WIDTH)
            if width == HISTORY_WIDTH and runtime.region == "seoul":
                # 120분 계획 완성 여부와 무관하게 이전 월까지의 60분 평균만 요청한다.
                forecasts = runtime.average.predict(inputs.snapshot, full_plan=False)
                historical_state = PolicyInput(
                    inputs.snapshot,
                    forecasts,
                    region=runtime.region,
                    offer_network=runtime.offer_network,
                )
                offers = dict(
                    runtime.mileage.offers(
                        HistoricalMileageView.from_input(historical_state)
                    )
                )
            elif width == E0A_WIDTH:
                offers = dict(runtime.mileage.offers(MileageView.from_input(state)))
                if operating:
                    from ai_backend.rebalancing.engine.operating import rental_allowed

                    if not rental_allowed(state.snapshot.at):
                        offers = {
                            k: v
                            for k, v in offers.items()
                            if isinstance(v, Mileage) and not v.rental_points
                        }
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "마일리지 정책 실패 (%s)", type(exc).__name__
            )
    fallback = {}
    if any(not isinstance(offers.get(key), Mileage) for key in inputs.service_ids):
        historical, error = _forecast(
            inputs, runtime.average, True, runtime, historical=True, operating=operating
        )
        if not error:
            fallback = ForecastMileage().decide(
                operating.bind(historical) if operating else historical
            )
    results = {}
    for key, service in inputs.service_ids.items():
        offer = offers.get(key)
        policy, reason = "E0-A", None
        if not isinstance(offer, Mileage):
            if key not in fallback:
                continue
            offer = fallback[key].mileage
            policy, reason = "C", "MILEAGE_FALLBACK"
        results[service] = (
            policy,
            reason,
            Proposal(
                rentalMileage=offer.rental_points, returnMileage=offer.return_points
            ),
            None,
        )
    return results


def respond(kind, request, runtime, inputs, results):
    rows = []
    for row in request.stations:
        policy, reason, value, plan = results.get(
            row.station_id,
            (
                None,
                {
                    "forecast": "MODEL_UNAVAILABLE",
                    "mileage": "NO_MILEAGE_POLICY",
                    "truck": "RANGE_UNAVAILABLE",
                }[kind],
                None,
                None,
            ),
        )
        if row.station_id in inputs.held:
            policy, reason, value, plan = None, inputs.held[row.station_id], None, None
        elif (
            not row.operating
            or row.normal_inventory is None
            or not request.cutoff - SLOT < row.snapshot_at <= request.cutoff
        ):
            policy, reason, value, plan = (
                None,
                "CLOSED" if not row.operating else "INVENTORY_UNAVAILABLE",
                None,
                None,
            )
        result = {
            "available": value is not None,
            "reason": reason,
            "policy": policy,
            "version": (runtime.versions or {}).get(policy, runtime.version)
            if policy
            else None,
            "validFrom": request.base_time,
            "validUntil": request.base_time + SLOT,
            "value": value,
        }
        item = {"stationId": row.station_id, "centerId": row.center_id, kind: result}
        if kind == "truck" and request.plan_type == "FULL_PLAN":
            item["truckPlan"] = plan
        rows.append(item)
    extra = {"planType": request.plan_type} if kind == "truck" else {}
    return RESPONSES[kind](
        tenantId=request.tenant_id,
        requestId=request.request_id,
        policySeq=request.policy_seq,
        baseTime=request.base_time,
        cutoff=request.cutoff,
        bundleVersion=runtime.version,
        stations=rows,
        **extra,
    )


def create_split_app(resolve, *, clock=None):
    clock = clock or (lambda: datetime.now(KST))
    app = FastAPI(
        title="모두타 분리 추론", version="2.1", docs_url=None, redoc_url=None
    )
    router = prediction_router(split=True)

    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        code = 400 if any(e["type"] == "json_invalid" for e in exc.errors()) else 422
        return JSONResponse({"detail": "INVALID_REQUEST"}, code)

    errors = {
        code: {"model": Failure} for code in (400, 401, 403, 404, 409, 422, 500, 503)
    }

    @router.get(
        "/readyz/{tenantId}",
        response_model=Ready,
        responses={
            **{status: errors[status] for status in (401, 403, 404, 422)},
            503: {"model": Ready | NotReady},
        },
    )
    def ready(tenantId: str):
        result = readiness(resolve, clock, (tenantId,))[tenantId]
        return JSONResponse(result, 200 if result["ready"] else 503)

    slots = {(tenant, kind): _Sequence() for tenant in REGIONS for kind in RESPONSES}

    @app.get("/healthz")
    def live():
        return {"status": "ok"}

    def run(kind, tenant, req):
        if tenant != req.tenant_id:
            raise HTTPException(422, "WRONG_TENANT")

        def invoke(request, runtime, inputs):
            if kind == "forecast":
                results = forecast_results(runtime, inputs)
            elif kind == "mileage":
                results = mileage_results(runtime, inputs)
            else:
                results = truck_results(request, runtime, inputs)
            return respond(kind, request, runtime, inputs, results)

        return execute(req, slots[tenant, kind], clock, resolve, invoke)

    root = "/api/v2/tenants/{tenantId}"

    @router.post(
        root + "/forecast", response_model=Reply[ForecastRow], responses=errors
    )
    def forecast(tenantId: str, request: Stations):
        return run("forecast", tenantId, request)

    @router.post(root + "/mileage", response_model=Reply[MileageRow], responses=errors)
    def mileage(tenantId: str, request: Stations):
        return run("mileage", tenantId, request)

    @router.post(
        root + "/truck",
        response_model=TruckReply,
        responses=errors,
        response_model_exclude_unset=True,
    )
    def truck(tenantId: str, request: TruckRequest):
        return run("truck", tenantId, request)

    app.include_router(router)
    return app


def create_app():
    from ai_backend.api.independent_bundle import create_resolver

    return create_split_app(create_resolver(split=True))
