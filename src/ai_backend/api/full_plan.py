"""지자체 전역에서 수요와 행동을 한 번씩 계산한 뒤 담당 센터별로 나눈다."""

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from hashlib import sha256
from math import fsum

from ai_backend.rebalancing.contracts import (
    DemandPredictor,
    InventoryRange,
    MileagePolicy,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
)
from ai_backend.rebalancing.engine import EventKind
from ai_backend.rebalancing.engine.citizens import OfferNetwork
from ai_backend.rebalancing.engine.inventory import InventoryPlanner
from ai_backend.rebalancing.engine.mileage import policy_points
from ai_backend.rebalancing.fieldops.goals import TruckGoal, policy_goals
from ai_backend.rebalancing.observations import inactive_reason

from .main import unsupported
from .prediction_input import FullRequest, PredictRequest, TargetsRequest, next_boundary
from .prediction_output import Mileage

# Prediction은 이 ID를 다음 회차에 원문 그대로 돌려준다.
RULE_PLAN_PREFIX = "rule"


@dataclass(frozen=True)
class RoundPolicy:
    """이번 회차에만 사용하는 지점별 마일리지와 규칙 배차 목표."""

    version: str
    proposals: Mapping[str, tuple[Mileage, TruckGoal]]


@dataclass(frozen=True)
class JointPolicy:
    model: MileagePolicy
    version: str
    # 검증된 대여소와 담당 센터의 쌍. 학습 슬롯만으로 운영 적용을 허용하지 않는다.
    validated_centers: Mapping[str, str]
    neighbors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    offer_network: OfferNetwork | None = None


@dataclass(frozen=True)
class TenantModels:
    region: str
    predictor: DemandPredictor
    forecast_version: str
    joint: JointPolicy | None = None
    day: date | None = None

    def __post_init__(self):
        if self.joint is not None and self.region != "seoul":
            raise ValueError("공동 정책은 서울 검증 지점에서만 사용할 수 있습니다.")


def _policy_view(obs: PolicyInput, policy: JointPolicy) -> PolicyInput:
    """학습 슬롯 밖의 지점도 예측 결과에는 남기고, 정책 관측에만 포함하지 않는다."""
    snapshot = obs.snapshot
    keys = {
        s.station_no
        for s in snapshot.stations
        if s.center_id is not None
        and policy.validated_centers.get(s.station_no) == s.center_id
    }
    stations = tuple(
        replace(
            s,
            neighbor_ids=tuple(
                k for k in policy.neighbors.get(s.station_no, ()) if k in keys
            ),
        )
        for s in snapshot.stations
        if s.station_no in keys
    )
    centers = {s.center_id for s in stations}
    subset = NetworkSnapshot(
        snapshot.at,
        stations,
        tuple(c for c in snapshot.centers if c.center_id in centers),
        lead_minutes=snapshot.lead_minutes,
    )

    def select(values):
        return {k: v for k, v in values.items() if k in keys}

    # 제외된 지점의 전망은 이웃 관측에 남기되 행동을 결정할 기준은 열지 않는다.
    ready = {c.center_id for c in subset.centers if c.active_trucks is not None}
    eligible = {
        s.station_no: obs.ranges[s.station_no]
        for s in stations
        if inactive_reason(s, obs, ready) is None
    }
    return replace(
        obs,
        snapshot=subset,
        offer_network=policy.offer_network,
        range_plans=select(obs.range_plans),
        forecasts=select(obs.forecasts),
        ranges=eligible,
        projections=select(obs.projections),
        range_status=select(obs.range_status),
    )


def _joint_decision(obs, policy):
    if policy is None:
        return PolicyDecision(obs, {})
    view = _policy_view(obs, policy)
    if not view.ranges:
        return PolicyDecision(view, {})
    # 마일리지와 목표를 함께 제공한다. 현황이 미수신된 센터에는 NONE도 만들지 않는다.
    # 본 학습 관측에는 배차 정보 누락으로 행동을 보류한 지점의 유효 재고 범위도 포함한다.
    inputs = view
    if getattr(policy.model, "width", None) == 77:
        inputs = replace(
            view,
            ranges={
                k: v for k, v in obs.ranges.items() if k in view.snapshot.by_station
            },
        )
    actions = policy.model.decide(inputs)
    decision = PolicyDecision(view, actions)
    for key, action in decision.actions.items():
        if key not in view.ranges or action.intervention is None:
            raise ValueError("공동 정책이 지원 범위 밖의 행동을 반환했습니다.")
    return decision


def _predictions(obs, key, *, full):
    forecast = obs.forecasts[key]
    projection = obs.projections[key]
    rentals, returns = [], []
    result = {}
    for minutes, demand, stock in (
        ("30", forecast.first_30m, projection.after_30m),
        ("60", forecast.next_30m, projection.after_60m),
        ("120", forecast.last_60m, projection.after_120m),
    ):
        if demand is None or (
            minutes == "120" and not full
        ):  # 갱신 회차에는 60~120분 구간을 노출하지 않는다.
            break
        rentals.append(demand.rentals)
        returns.append(demand.returns)
        result[minutes] = {
            "rental": fsum(rentals),
            "return": fsum(returns),
            "inventory": stock,
        }
    return result


def _mileage(action):
    rental = policy_points(action, EventKind.RENTAL)
    returned = policy_points(action, EventKind.RETURN)
    return {
        "rentalMileageEnabled": rental > 0,
        "rentalMileage": rental,
        "returnMileageEnabled": returned > 0,
        "returnMileage": returned,
    }


def _identifier(prefix, *values):
    data = json.dumps(
        values,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    # Prediction 저장 한도 40자. 입력 및 모델 파일의 원래 체크섬은 그대로 둔다.
    return prefix + "-" + sha256(data.encode()).hexdigest()[:32]


def _infer(
    request: PredictRequest,
    models: TenantModels,
    policy: RoundPolicy | None,
    *,
    rule_ranges: Mapping[str, InventoryRange] | None = None,
):
    if policy is not None and models.joint is not None:
        raise ValueError("한 회차에 공동 정책과 독립 정책을 함께 적용할 수 없습니다.")
    snapshot = request.snapshot()
    full = isinstance(request, FullRequest)
    internal_120m = getattr(models.predictor, "internal_120m", False)
    raw = models.predictor.predict(snapshot, full_plan=full or internal_120m)
    forecasts = {
        s.station_no: raw[s.station_no]
        for s in snapshot.stations
        if s.operating
        and s.station_no in raw
        and (not full or raw[s.station_no].last_60m is not None)
    }

    # 전체 계획과 복구는 새 기준을 만들고 갱신은 요청의 기준만 사용한다.
    provider = request.current_ranges if isinstance(request, TargetsRequest) else None
    planner = InventoryPlanner(2, 2, provider)
    obs = planner.observe(
        snapshot,
        forecasts,
        full_plan=full,
        region=models.region,
        internal_120m=internal_120m,
    )
    decision = _joint_decision(obs, models.joint)
    goals = policy_goals(decision)
    ranges = obs.ranges if rule_ranges is None else rule_ranges
    version = models.joint.version if decision.actions else None
    stations = []
    for s in snapshot.stations:
        key = s.station_no
        action = decision.actions.get(key)
        available = key in obs.projections
        mileage = _mileage(action) if action else None
        if policy is not None and available and key in policy.proposals:
            offer, goal = policy.proposals[key]
            bounds = ranges.get(key)
            if (
                bounds
                and goal.at == snapshot.at
                and goal.valid_for(snapshot.at, bounds)
            ):
                mileage = offer.model_dump(by_alias=True)
                goals[key] = goal
                version = policy.version
        stations.append(
            {
                "stationId": key,
                "centerId": s.center_id,
                "predictionAvailable": available,
                "rlAvailable": mileage is not None,
                "predictions": _predictions(obs, key, full=full) if available else None,
                "mileage": mileage,
            }
        )
    header = request.model_dump(
        mode="json", by_alias=True, exclude={"stations", "centers"}
    )
    header.update(
        policyUntil=(snapshot.at + timedelta(minutes=10)).isoformat(),
        forecastVersion=models.forecast_version if forecasts else None,
        policyVersion=version,
    )
    return header, stations, obs, goals


def full_plan(
    request: FullRequest,
    models: TenantModels,
    *,
    rule_ranges: Mapping[str, InventoryRange] | None = None,
    policy: RoundPolicy | None = None,
) -> dict:
    if rule_ranges is not None and models.joint is not None:
        raise ValueError(
            "공동 정책의 재고 기준을 규칙 배차 기준으로 교체할 수 없습니다."
        )
    header, stations, obs, goals = _infer(
        request, models, policy, rule_ranges=rule_ranges
    )
    # 운영 규칙의 기준을 지정한 경우, 빈 결과도 유지해 모델 C 기준과 섞지 않는다.
    ranges = obs.ranges if rule_ranges is None else rule_ranges
    groups = defaultdict(list)
    for s in obs.snapshot.stations:
        key = s.station_no
        if key not in ranges or key not in obs.projections:
            continue
        band = ranges[key]
        row = {
            "stationId": key,
            "minInventory": band.minimum,
            "targetInventory": band.target,
            "maxInventory": band.maximum,
        }
        if key in goals:
            goal = goals[key]
            row.update(
                truckAction=goal.direction.name,
                truckTargetInventory=goal.target,
                recommendedQty=abs(goal.target - s.inventory)
                if goal.target is not None
                else 0,
            )
        groups[s.center_id].append(row)

    at = request.base_time
    # 같은 회차와 판본, 같은 결과에는 배열 순서와 관계없이 같은 ID를 준다.
    policy_id = _identifier("policy", header, stations, groups)
    return {
        **header,
        "policyId": policy_id,
        "stations": stations,
        "centers": [
            {
                "centerId": key,
                "planId": _identifier(
                    RULE_PLAN_PREFIX if rule_ranges is not None else "plan",
                    policy_id,
                    key,
                ),
                "validFrom": at.isoformat(),
                "validUntil": next_boundary(at).isoformat(),
                "stations": rows,
            }
            for key, rows in sorted(groups.items())
        ],
    }


def truck_targets(
    request: TargetsRequest, models: TenantModels, *, policy: RoundPolicy | None = None
) -> dict:
    """기준은 연장하지 않고 정책 지원 지점 전체의 최신 목표를 반환한다."""
    header, stations, obs, goals = _infer(request, models, policy)
    plans = {c.center_id: c.current_plan for c in request.centers}
    groups = defaultdict(list)
    for s in obs.snapshot.stations:
        goal = goals.get(s.station_no)
        if goal is not None:  # 명시적인 NONE도 유효한 목표다.
            groups[s.center_id].append(
                {
                    "stationId": s.station_no,
                    "truckAction": goal.direction.name,
                    "truckTargetInventory": goal.target,
                }
            )
    centers = [
        {"centerId": key, "planId": plans[key].plan_id, "stations": rows}
        for key, rows in sorted(groups.items())
    ]
    return {
        **header,
        "policyId": _identifier("policy", header, stations, centers),
        "stations": stations,
        "centers": centers,
    }


class PredictionService:
    def __init__(self, tenants: Mapping[str, TenantModels]):
        self.tenants = dict(tenants)

    def __call__(self, request: PredictRequest) -> dict:
        models = self.tenants.get(request.tenant_id)
        if models is None or (models.day and models.day != request.base_time.date()):
            return unsupported(request)
        if isinstance(request, TargetsRequest):
            return truck_targets(request, models)
        return full_plan(request, models)
