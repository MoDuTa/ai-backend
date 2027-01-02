"""독립 T의 근무표와 규칙 위임. 배차는 FieldOps에서 수행한다."""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date

from ai_backend.api.full_plan import _identifier
from ai_backend.api.independent_runtime import _forecast, _truck
from ai_backend.api.prediction_input import next_boundary
from ai_backend.rebalancing.contracts import (
    Mileage,
    PolicyDecision,
    PolicyInput,
    StationAction,
    TruckIntervention,
)
from ai_backend.rebalancing.engine.seoul_campaign import campaign_period
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS
from ai_backend.rebalancing.fieldops.supply import seoul_roster
from ai_backend.rebalancing.observations import TRUCK_WIDTH, SlotLayout


@dataclass(frozen=True, slots=True)
class LoadedTruckPolicy:
    layout: SlotLayout
    interventions: Callable[[PolicyInput], Mapping[str, TruckIntervention]]

    def __call__(self, state: PolicyInput) -> Mapping[str, TruckIntervention]:
        return self.interventions(state)


def check_deployment_campaign(spec: dict) -> None:
    """공통 체크포인트 검사 후, 배포에 남길 서울 C0 근거의 내용도 확인한다."""
    if spec["mileage_partner"]["policy"] != "C0":
        return
    for day, inputs in spec["inputs"]["days"].items():
        signature = inputs["seoul_campaign"]
        if (
            not isinstance(signature, dict)
            or signature.get("policy") != "C0-seoul-v1"
            or signature.get("day") != day
            or not isinstance(signature.get("source"), str)
            or not signature["source"].strip()
            or any(
                type(signature.get(key)) is not int or signature[key] < 0
                for key in ("excess", "shortage")
            )
            or not isinstance(signature.get("targets_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", signature["targets_sha256"])
        ):
            raise ValueError(f"T의 C0 캠페인 근거가 올바르지 않습니다. 학습일 {day}")
        try:
            recorded_day = date.fromisoformat(day)
            if recorded_day.isoformat() != day:
                raise ValueError("ISO 날짜가 필요합니다.")
            campaign_period(recorded_day)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"T의 C0 캠페인 학습일이 올바르지 않습니다. {day}"
            ) from exc


def roster(region, at, centers):
    """학습기의 공급표를 적용 시각에 조회한다. 관측 차량 수로 편성을 추정하지 않는다."""
    if region == "seoul":
        return seoul_roster(at, centers)
    # 대전 학습의 단일 모의 센터는 별도의 교대 제한이 없다.
    return {"mock-1": 1} if "mock-1" in centers else {}


def truck_spec(layout):
    from ai_backend.rebalancing.gym_env import policy_spec
    from ai_backend.rebalancing.joint_policy import ActionSpace

    return policy_spec(layout, ActionSpace.TRUCK, TRUCK_WIDTH)


def truck_model(layout, holidays):
    from ai_backend.rebalancing.mileage_model import TruckModel

    return TruckModel(layout, holidays, state_width=TRUCK_WIDTH)


def truck_results(request, runtime, inputs):
    full = request.plan_type == "FULL_PLAN"
    state, _ = _forecast(inputs, runtime.average, full, runtime, historical=True)
    at = request.base_time
    keys = {c.center_id for c in state.snapshot.centers}
    counts = state.rostered_trucks
    if counts is None:
        counts = roster(runtime.region, at, keys)
        state = replace(state, rostered_trucks={k: counts.get(k, 0) for k in keys})
    schedule = REGIONAL_SHIFTS[runtime.region]
    use = runtime.truck is not None and (not schedule or schedule.operating(at))
    actions = {}
    if use and at.year in runtime.calendar_years:
        try:
            for key, action in runtime.truck(state).items():
                station = state.snapshot.by_station.get(key)
                if (
                    station
                    and station.operating
                    and station.inventory is not None
                    and counts.get(station.center_id)
                    and isinstance(action, TruckIntervention)
                ):
                    actions[key] = StationAction(Mileage.NONE, action)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("T 추론 실패 (%s)", type(exc).__name__)
            actions = {}
    goals = policy_goals(PolicyDecision(state, actions))
    results = {}
    for station in state.snapshot.stations:
        key = station.station_no
        if not station.operating or station.inventory is None:
            continue
        intervention = actions[key].intervention if key in actions else None
        policy, reason, work = _truck(
            request, inputs, state, station, intervention, goals.get(key), use
        )
        bounds = state.ranges.get(key)
        plan = None
        if full and bounds and key in state.projections:
            plan = {
                "planId": _identifier(
                    "plan",
                    request.tenant_id,
                    request.bundle_version,
                    request.request_id,
                    request.policy_seq,
                    at.isoformat(),
                    station.center_id,
                ),
                "planFrom": at,
                "planUntil": next_boundary(at),
                "minInventory": bounds.minimum,
                "targetInventory": bounds.target,
                "maxInventory": bounds.maximum,
            }
        results[inputs.service_ids[key]] = (policy, reason, work, plan)
    return results


def scheduled_truck(interventions, spec):
    """서울 학습 때와 같은 배차 마스크를 사용한다. 중간 회차의 긴급 작업은 규칙에 위임한다."""
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import saved_dispatch

    settings = saved_dispatch(spec)
    if settings is None:
        raise ValueError("서울 T의 학습 배차 조건이 없습니다.")
    schedule = REGIONAL_SHIFTS["seoul"]

    def predict(state):
        at = state.snapshot.at
        due = settings.cadence.due(at, schedule.opens(at))
        return interventions(replace(state, dispatch_due=due))

    return predict
