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
    MileagePolicy,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
)
from ai_backend.rebalancing.engine import EventKind
from ai_backend.rebalancing.engine.inventory import InventoryPlanner
from ai_backend.rebalancing.engine.mileage import policy_points
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.observations import inactive_reason

from .main import unsupported
from .prediction_input import FullRequest, PredictRequest, next_boundary


@dataclass(frozen=True)
class JointPolicy:
    model: MileagePolicy
    version: str
    # 검증된 대여소와 담당 센터의 쌍. 학습 슬롯만으로 운영 적용을 허용하지 않는다.
    validated_centers: Mapping[str, str]
    neighbors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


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
    return PolicyInput(
        subset,
        select(obs.forecasts),
        eligible,
        select(obs.projections),
        select(obs.range_status),
    )


def _joint_decision(obs, policy):
    if policy is None:
        return PolicyDecision(obs, {})
    view = _policy_view(obs, policy)
    if not view.ranges:
        return PolicyDecision(view, {})
    # 마일리지와 목표를 함께 제공한다. 현황이 미수신된 센터에는 NONE도 만들지 않는다.
    actions = policy.model.decide(view)
    decision = PolicyDecision(view, actions)
    for key, action in decision.actions.items():
        if key not in view.ranges or action.intervention is None:
            raise ValueError("공동 정책이 지원 범위 밖의 행동을 반환했습니다.")
    return decision


def _predictions(obs, key):
    forecast = obs.forecasts[key]
    projection = obs.projections[key]
    rentals, returns = [], []
    result = {}
    for minutes, demand, stock in (
        ("30", forecast.first_30m, projection.after_30m),
        ("60", forecast.next_30m, projection.after_60m),
        ("120", forecast.last_60m, projection.after_120m),
    ):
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
    return prefix + "-" + sha256(data.encode()).hexdigest()


def full_plan(request: FullRequest, models: TenantModels) -> dict:
    snapshot = request.snapshot()
    raw = models.predictor.predict(snapshot, full_plan=True)
    # 날짜 전체용 예측기가 반환한 미관측 지점과 60분 전용 예측은 제외한다.
    forecasts = {
        s.station_no: raw[s.station_no]
        for s in snapshot.stations
        if s.operating
        and s.station_no in raw
        and raw[s.station_no].last_60m is not None
    }
    # 08:10 복구도 새 전체 계획이다. 이전 회차의 기준이나 잔량을 서버에 저장하지 않는다.
    obs = InventoryPlanner(2, 2, None).observe(snapshot, forecasts, full_plan=True)
    decision = _joint_decision(obs, models.joint)
    goals = policy_goals(decision)
    groups = defaultdict(list)
    stations = []
    for s in snapshot.stations:
        key = s.station_no
        action = decision.actions.get(key)
        available = key in obs.projections
        stations.append(
            {
                "stationId": key,
                "centerId": s.center_id,
                "predictionAvailable": available,
                "rlAvailable": action is not None,
                "predictions": _predictions(obs, key) if available else None,
                "mileage": _mileage(action) if action else None,
            }
        )
        if key not in obs.ranges:
            continue
        band = obs.ranges[key]
        row = {
            "stationId": key,
            "minInventory": band.minimum,
            "targetInventory": band.target,
            "maxInventory": band.maximum,
        }
        if action:
            goal = goals[key]
            row.update(
                truckAction=goal.direction.name,
                truckTargetInventory=goal.target,
                recommendedQty=abs(goal.target - s.inventory)
                if goal.target is not None
                else 0,
            )
        groups[s.center_id].append(row)

    at = snapshot.at
    header = request.model_dump(
        mode="json", by_alias=True, exclude={"stations", "centers"}
    )
    header.update(
        policyUntil=(at + timedelta(minutes=10)).isoformat(),
        forecastVersion=models.forecast_version if forecasts else None,
        policyVersion=models.joint.version if decision.actions else None,
    )
    # 같은 회차와 판본, 같은 결과에는 배열 순서와 관계없이 같은 ID를 준다.
    policy_id = _identifier("policy", header, stations, groups)
    return {
        **header,
        "policyId": policy_id,
        "stations": stations,
        "centers": [
            {
                "centerId": key,
                "planId": _identifier("plan", policy_id, key),
                "validFrom": at.isoformat(),
                "validUntil": next_boundary(at).isoformat(),
                "stations": rows,
            }
            for key, rows in sorted(groups.items())
        ],
    }


class PredictionService:
    def __init__(self, tenants: Mapping[str, TenantModels]):
        self.tenants = dict(tenants)

    def __call__(self, request: PredictRequest) -> dict:
        models = self.tenants.get(request.tenant_id)
        if (
            not isinstance(request, FullRequest)
            or models is None
            or (models.day and models.day != request.base_time.date())
        ):
            return unsupported(request)
        return full_plan(request, models)
