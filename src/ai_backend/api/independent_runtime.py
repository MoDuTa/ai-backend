"""독립 정책의 도시별 실행 묶음과 응답. 배차와 적립 원장을 변경하지 않는다."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Literal, Protocol

from ai_backend.rebalancing.contracts import (
    DemandPredictor,
    Mileage,
    PolicyDecision,
    PolicyInput,
    StationAction,
    StationForecast,
    TruckIntervention,
)
from ai_backend.rebalancing.contracts.independent import MileageView
from ai_backend.rebalancing.engine.citizens import OfferNetwork
from ai_backend.rebalancing.engine.inventory import (
    InventoryPlanner,
    independent_inventory,
)
from ai_backend.rebalancing.fieldops.goals import normal_need, policy_goals
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS
from ai_backend.rebalancing.fieldops.supply import seoul_roster
from ai_backend.rebalancing.joint_policy import IndependentPolicy
from ai_backend.rebalancing.policies import ForecastMileage

from .full_plan import _identifier, _predictions
from .independent_input import REGIONS, SLOT, IndependentRequest, Inputs, StationRef
from .prediction_input import Count, Identifier, WireModel, next_boundary
from .prediction_output import FullHorizons, TargetsHorizons

logger = logging.getLogger(__name__)


class MileageModel(Protocol):
    def offers(self, view: MileageView) -> Mapping[str, Mileage]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class IndependentRuntime:
    """한 번의 요청에서 고정하는 지역 모델·기준판·규칙 판본."""

    region: str
    version: str
    stations: Mapping[str, StationRef]
    forecast: DemandPredictor | None
    average: DemandPredictor | None
    mileage: MileageModel | None
    offer_network: OfferNetwork | None
    truck: Callable[[PolicyInput], Mapping[str, TruckIntervention]] | None = None
    versions: Mapping[str, str] | None = None
    center_map: Mapping[str, str] | None = None
    # 기준판은 유효하지만 이 모델의 학습 범위에 없는 서비스 대여소 ID.
    unsupported_station_ids: frozenset[str] = frozenset()
    station_day: date | None = None
    stations_changed_at: datetime | None = None
    calendar_years: frozenset[int] = frozenset()

    def missing_at(self, slot: datetime) -> list[str]:
        """배포 전환과 준비 상태 조회는 같은 회차·같은 항목으로 판단한다."""
        required = ("forecast", "average", "mileage", "offer_network")
        missing = [name for name in required if getattr(self, name) is None]
        if slot.year not in self.calendar_years:
            missing.append("calendar")
        mapped = {s.source_id for s in self.stations.values()}
        for name in ("forecast", "average"):
            model = getattr(self, name)
            # 보류된 지점의 표본만 남아 있으면 해당 API를 준비 완료로 알리지 않는다.
            if callable(getattr(type(model), "coverage_at", None)):
                options = (
                    {"full_plan": slot.hour % 2 == 0 and slot.minute == 0}
                    if name == "average"
                    else {}
                )
                if mapped.isdisjoint(model.coverage_at(slot, **options)):
                    missing.append(name)
                continue
            ready = getattr(model, "ready_at", None)
            if ready is not None and not ready(slot):
                missing.append(name)
        return missing

    def supports_cutoff(self, cutoff: datetime) -> bool:
        """활성 묶음이 다음 회차로 넘어가도 이전 요청의 마감 시각을 지킨다."""
        return (self.station_day is None or self.station_day <= cutoff.date()) and (
            self.stations_changed_at is None or self.stations_changed_at < cutoff
        )

    def __post_init__(self):
        if (
            self.region not in REGIONS.values()
            or not self.version
            or self.version.strip() != self.version
        ):
            raise ValueError("지원 지역과 묶음 판본을 확인하세요.")
        refs = dict(self.stations)
        if not refs or any(not key or key.strip() != key for key in refs):
            raise ValueError("대여소 기준판이 비어 있거나 식별자가 올바르지 않습니다.")
        if len({s.source_id for s in refs.values()}) != len(refs):
            raise ValueError("원본 대여소 번호가 중복되었습니다.")
        object.__setattr__(self, "stations", MappingProxyType(refs))


class Component[T](WireModel):
    available: bool
    reason: str | None
    policy: str | None
    version: Identifier
    valid_from: datetime
    valid_until: datetime
    value: T | None


class Offer(WireModel):
    """방향별 제안 포인트. 표시와 적립은 Mileage에서 별도로 심사한다."""

    rental_mileage: Count
    return_mileage: Count


class Work(WireModel):
    plan_id: Identifier
    plan_from: datetime
    plan_until: datetime
    min_inventory: Count
    target_inventory: Count
    max_inventory: Count
    intervention_percent: Literal[0, 50, 100] | None
    truck_action: Literal["DELIVERY", "PICKUP", "NONE"]
    truck_target_inventory: Count | None


class StationResult(WireModel):
    station_id: Identifier
    center_id: Identifier
    forecast: Component[FullHorizons | TargetsHorizons]
    mileage: Component[Offer]
    truck: Component[Work]


class IndependentResponse(WireModel):
    tenant_id: Identifier
    request_id: Identifier
    policy_seq: Count
    plan_type: Literal["FULL_PLAN", "TRUCK_TARGETS"]
    base_time: datetime
    cutoff: datetime
    bundle_version: Identifier
    stations: list[StationResult]


def _forecast(inputs, model, full, runtime, *, historical=False, operating=None):
    """서비스용 모델과 규칙용 과거 평균의 장애가 서로 전파되지 않게 한다."""
    snapshot = inputs.snapshot
    provider = (lambda _: inputs.bands) if historical and not full else None
    if model is not None:
        try:
            raw = model.predict(
                snapshot, full_plan=full or getattr(model, "internal_120m", False)
            )
            if not set(raw) <= snapshot.by_station.keys():
                raise ValueError("미등록 원본 번호입니다.")
            ready = {
                key: value
                for key, value in raw.items()
                if isinstance(value, StationForecast)
                and (not full or value.last_60m is not None)
            }
            # 과거 평균으로 만드는 트럭 계획만 대상이다. 중간 회차는 전달된 계획을 우선한다.
            settings = independent_inventory(runtime.region) if historical else {}
            if operating and historical:
                settings["tashu_conflict"] = operating.conflict
            counts = None
            if historical and runtime.region == "seoul":
                keys = {c.center_id for c in snapshot.centers}
                roster = seoul_roster(snapshot.at, keys)
                counts = {k: roster.get(k, 0) for k in keys}
            state = InventoryPlanner(2, 2, provider, **settings).observe(
                snapshot,
                ready,
                full_plan=full,
                rostered_trucks=counts,
                internal_120m=bool(
                    operating and getattr(model, "internal_120m", False)
                ),
                region=runtime.region,
                offer_network=runtime.offer_network,
            )
            return state, None
        except Exception as exc:  # noqa: BLE001 - 외부 모델별 장애를 격리한다.
            # 호출자에게 경로·토큰·예외 본문을 노출하지 않는다.
            logger.warning("지역별 수요 계산 실패 (%s)", type(exc).__name__)
    return PolicyInput(
        snapshot, {}, region=runtime.region, offer_network=runtime.offer_network
    ), ("MODEL_UNAVAILABLE" if model is None else "MODEL_ERROR")


def _mileage(key, decisions, fallback):
    # 지급 조건, 시민 표시액과 최종 승인은 Mileage의 책임이다.
    offer = decisions.offers.get(key)
    policy = "E0-A"
    reason = None
    if offer is None:
        if key not in fallback:
            return None, "NO_MILEAGE_POLICY", None
        offer = fallback[key].mileage
        policy, reason = "C", "MILEAGE_FALLBACK"

    return (
        policy,
        reason,
        Offer(
            rentalMileage=offer.rental_points,
            returnMileage=offer.return_points,
        ),
    )


def _truck(request, inputs, state, station, intervention, goal, use_truck):
    key = station.station_no
    bounds = state.ranges.get(key)
    if station.pending_delivery is None or station.pending_pickup is None:
        return None, "OPERATIONS_UNAVAILABLE", None
    plan = inputs.plans.get(station.center_id)
    if request.plan_type == "TRUCK_TARGETS" and (not plan or key not in inputs.bands):
        return None, "PLAN_UNAVAILABLE", None
    if bounds is None or key not in state.projections:
        return None, "RANGE_UNAVAILABLE", None

    # 목표는 기존 배정분 차감 전의 총목표다. 신규 수량 계산과 QR 처리는 FieldOps 소유다.
    need = normal_need(
        station,
        bounds,
        goal,
        request.base_time,
        pending_delivery=station.pending_delivery,
        pending_pickup=station.pending_pickup,
    )
    direction, target = "NONE", None
    schedule = REGIONAL_SHIFTS[state.region]
    on_shift = (
        state.dispatch_open
        if state.tashu_operating
        else schedule is None or schedule.operating(request.base_time)
    )
    if on_shift and need.delivery:
        direction, target = "DELIVERY", station.inventory + need.delivery
    elif on_shift and need.pickup:
        direction, target = "PICKUP", station.inventory - need.pickup
    policy = "T" if intervention is not None else "RULE"
    reason = "TRUCK_FALLBACK" if use_truck and intervention is None else None
    if not on_shift:
        # 06시 전체 계획은 07시 근무 개시 이후에도 필요하다. 배차만 억제한다.
        reason = "OFF_SHIFT"
    return (
        policy,
        reason,
        Work(
            planId=plan.plan_id
            if plan
            else _identifier(
                "plan",
                request.tenant_id,
                request.bundle_version,
                request.request_id,
                request.policy_seq,
                request.base_time.isoformat(),
                station.center_id,
            ),
            planFrom=plan.valid_from if plan else request.base_time,
            planUntil=plan.valid_until if plan else next_boundary(request.base_time),
            minInventory=bounds.minimum,
            targetInventory=bounds.target,
            maxInventory=bounds.maximum,
            interventionPercent=intervention.value
            if intervention is not None
            else None,
            truckAction=direction,
            truckTargetInventory=target,
        ),
    )


def infer(
    request: IndependentRequest, runtime: IndependentRuntime, inputs: Inputs
) -> IndependentResponse:
    """고정된 스냅샷에서 모델 C, 규칙용 과거 평균, 독립형 두 정책을 각각 한 번 계산한다."""
    full = request.plan_type == "FULL_PLAN"
    predictions, forecast_error = _forecast(inputs, runtime.forecast, full, runtime)
    state, _ = _forecast(inputs, runtime.average, full, runtime, historical=True)
    schedule = REGIONAL_SHIFTS[runtime.region]
    open_now = schedule is None or schedule.operating(request.base_time)
    use_truck = runtime.truck is not None and open_now
    policy = IndependentPolicy(
        mileage=runtime.mileage.offers
        if runtime.mileage is not None
        and runtime.offer_network is not None
        and request.base_time.year in runtime.calendar_years
        else lambda _: {},
        truck=runtime.truck if use_truck else None,
        allow_partial=True,
    )
    decisions = policy.evaluate(state)
    fallback = ForecastMileage().decide(state)
    goals = policy_goals(
        PolicyDecision(
            state,
            {
                key: StationAction(Mileage.NONE, action)
                for key, action in decisions.interventions.items()
            },
        )
    )

    def component(policy, reason, value):
        return {
            "available": value is not None,
            "reason": reason,
            "policy": policy,
            "version": runtime.version,
            "validFrom": request.base_time,
            "validUntil": request.base_time + SLOT,
            "value": value,
        }

    rows = []
    for station in inputs.snapshot.stations:
        key = station.station_no
        if not station.operating or station.inventory is None:
            reason = "CLOSED" if not station.operating else "INVENTORY_UNAVAILABLE"
            forecast = mileage = truck = component(None, reason, None)
        else:
            forecast = component(None, forecast_error or "FORECAST_UNAVAILABLE", None)
            if key in predictions.projections:
                try:
                    values = _predictions(predictions, key, full=full)
                    horizons = FullHorizons if full else TargetsHorizons
                    forecast = component(
                        "MODEL_C", None, horizons.model_validate(values)
                    )
                except (ArithmeticError, ValueError):
                    forecast = component(None, "INVALID_FORECAST", None)
            mileage = component(*_mileage(key, decisions, fallback))
            truck = component(
                *_truck(
                    request,
                    inputs,
                    state,
                    station,
                    decisions.interventions.get(key),
                    goals.get(key),
                    use_truck,
                )
            )
        rows.append(
            StationResult(
                stationId=inputs.service_ids[key],
                centerId=station.center_id,
                forecast=forecast,
                mileage=mileage,
                truck=truck,
            )
        )
    return IndependentResponse(
        tenantId=request.tenant_id,
        requestId=request.request_id,
        policySeq=request.policy_seq,
        planType=request.plan_type,
        baseTime=request.base_time,
        cutoff=request.cutoff,
        bundleVersion=runtime.version,
        stations=rows,
    )
