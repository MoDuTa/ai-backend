"""Prediction v1의 규칙 배차 목표. 실제 방문·수량 확정과 취소는 FieldOps가 맡는다."""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

from ai_backend.api.full_plan import RULE_PLAN_PREFIX
from ai_backend.api.prediction_input import FullRequest, PredictRequest, TargetsRequest
from ai_backend.rebalancing.contracts import InventoryRange, StationState
from ai_backend.rebalancing.engine.inventory import InventoryPlanner, planning_period
from ai_backend.rebalancing.fieldops.goals import Direction, TruckGoal, normal_need
from ai_backend.rebalancing.fieldops.shifts import EMERGENCY_PERCENT
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

from .auth import TENANT_REGIONS
from .releases import Bundle

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TruckInputs:
    """전체 계획용 과거 평균. 적용 월 이전의 공개 번호별 10분 평균을 미리 적재한다."""

    tenant_id: str
    base_time: datetime
    station_sha256: str
    version: str
    history_through: date
    available_at: datetime
    average: HistoricalAveragePredictor


type TruckProvider = Callable[[FullRequest, Bundle], TruckInputs | None]


@dataclass(frozen=True)
class TruckTarget:
    goal: TruckGoal
    reason: str
    recommended_qty: int
    # 내부 대조용. FieldOps에는 기배정량을 빼기 전의 목표와 최초 권장량만 보낸다.
    additional_qty: int


@dataclass(frozen=True)
class TruckResult:
    status: str
    average_version: str | None = None
    ranges: Mapping[str, InventoryRange] = field(default_factory=dict)
    by_center: dict[str, dict[str, TruckTarget]] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)


def _target(
    station: StationState, bounds: InventoryRange, at: datetime, region: str
) -> TruckTarget | None:
    stock = station.inventory
    delivery, pickup = station.pending_delivery, station.pending_pickup
    assert stock is not None and delivery is not None and pickup is not None
    need = normal_need(
        station,
        bounds,
        None,
        at,
        pending_delivery=delivery,
        pending_pickup=pickup,
        emergency_percent=EMERGENCY_PERCENT[region],
    )
    direction, target = Direction.NONE, None
    quantity = need.delivery + need.pickup
    pending = opposite = 0
    if need.delivery:
        direction, target = Direction.DELIVERY, stock + need.delivery
        pending, opposite = delivery, pickup
    elif need.pickup:
        direction, target = Direction.PICKUP, stock - need.pickup
        pending, opposite = pickup, delivery

    # 1~2대 이탈에서 기존 작업만 유지하면 허용 범위에 못 미칠 수 있다.
    # 목표를 경계까지 올려 신규 작업을 만들거나 NONE으로 기존 작업을 해제하지 않는다.
    if target is not None and not bounds.minimum <= target <= bounds.maximum:
        return None
    additional = max(0, quantity - pending)
    reason = need.source
    if opposite and (station.in_progress or station.arrival_protected):
        # 진행 중인 반대 방향 작업을 임의로 취소하거나 두 방향을 동시에 배정하지 않는다.
        additional = 0
        reason = "protected_opposite"
    return TruckTarget(
        TruckGoal(at, planning_period(at), direction, target),
        reason,
        quantity,
        additional,
    )


def _calculate(
    request: PredictRequest, bundle: Bundle, provider: TruckProvider | None
) -> TruckResult:
    at = request.base_time
    cutoff = at - timedelta(minutes=2)
    table = bundle.stations
    if (
        table is None
        or table.tenant != request.tenant_id
        or TENANT_REGIONS.get(request.tenant_id) != bundle.region
    ):
        return TruckResult("input_mismatch")

    snapshot = replace(request.snapshot(), lead_minutes=2)
    version = None
    unverified_centers = set()
    if isinstance(request, TargetsRequest):
        # 회차가 바뀌어도 기존 센터 계획의 기준을 새로 계산하거나 연장하지 않는다.
        # 예측 전용과 구판은 모두 plan- ID를 쓰므로 규칙 기준으로 발급한 계획만 허용한다.
        unverified_centers = {
            c.center_id
            for c in request.centers
            if not re.fullmatch(
                rf"{RULE_PLAN_PREFIX}-[0-9a-f]{{32}}", c.current_plan.plan_id
            )
        }
        ranges = request.current_ranges(snapshot)
    else:
        inputs = provider(request, bundle) if provider is not None else None
        if inputs is None:
            return TruckResult("missing_average")
        if (
            inputs.tenant_id != request.tenant_id
            or inputs.base_time != at
            or inputs.station_sha256 != table.digest
            or not inputs.version.strip()
            or inputs.average.day != at.date()
            or inputs.history_through >= at.date().replace(day=1)
            or inputs.available_at.utcoffset() is None
            or inputs.available_at > cutoff
        ):
            return TruckResult("input_mismatch")
        version = inputs.version
        forecasts = inputs.average.predict(snapshot, full_plan=True)
        ranges = (
            InventoryPlanner(2, 2, None)
            .observe(snapshot, forecasts, full_plan=True, region=bundle.region)
            .ranges
        )

    centers = {c.center_id: c for c in request.centers}
    by_center = {}
    eligible_ranges = {}
    excluded = {}
    for row in request.stations:
        key = row.station_id
        station = snapshot.by_station[key]
        center = centers[row.center_id]
        if row.center_id in unverified_centers:
            excluded[key] = "unverified_plan"
            continue
        if (
            not row.operating
            or not cutoff - timedelta(minutes=10) < row.snapshot_at <= cutoff
        ):
            excluded[key] = "inventory_unavailable"
            continue
        bounds = ranges.get(key)
        if bounds is None:
            excluded[key] = "missing_range"
            continue
        eligible_ranges[key] = bounds
        if not center.current_at(at) or center.snapshot_at > cutoff:
            excluded[key] = "operations_unavailable"
            continue
        if station.pending_delivery is None or station.pending_pickup is None:
            excluded[key] = "missing_work"
            continue
        if center.active_truck_count == 0:
            # 정상 현황의 차량 0대는 미수신과 구분한다. 재고 기준은 유지한다.
            target = TruckTarget(
                TruckGoal(at, planning_period(at), Direction.NONE, None),
                "no_active_trucks",
                0,
                0,
            )
        else:
            target = _target(station, bounds, at, bundle.region)
            if target is None:
                excluded[key] = "pending_outside_range"
                continue
        by_center.setdefault(row.center_id, {})[key] = target
    status = "available" if by_center else "no_targets"
    return TruckResult(status, version, eligible_ranges, by_center, excluded)


def predict_truck_targets(
    request: PredictRequest, bundle: Bundle, provider: TruckProvider | None = None
) -> TruckResult:
    """센터·지점 번호 변환 후 실행한다. 규칙 입력 장애 시 모델 C로 대체하지 않는다."""
    try:
        return _calculate(request, bundle, provider)
    except Exception as exc:  # noqa: BLE001 - 수요 예측과 배차 자료의 장애를 격리한다
        LOG.warning(
            "트럭 목표 계산 보류 region=%s error=%s", bundle.region, type(exc).__name__
        )
        return TruckResult("error")
