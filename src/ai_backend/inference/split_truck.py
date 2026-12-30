"""독립 T의 근무표와 규칙 위임. 배차는 FieldOps에서 수행한다."""

import logging
from dataclasses import replace

import numpy as np

from ai_backend.api.full_plan import _identifier
from ai_backend.api.independent_runtime import _forecast, _truck
from ai_backend.api.prediction_input import next_boundary
from ai_backend.rebalancing.contracts import (
    Mileage,
    PolicyDecision,
    StationAction,
    TruckIntervention,
)
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS
from ai_backend.rebalancing.fieldops.supply import seoul_supply
from ai_backend.rebalancing.joint_policy import INTERVENTIONS
from ai_backend.rebalancing.observations import (
    TRUCK_COLUMNS,
    TRUCK_WIDTH,
    encode_observation,
    state_schema,
)


def roster(region, at, centers):
    """학습기의 공급표를 적용 시각에 조회한다. 관측 차량 수로 편성을 추정하지 않는다."""
    if region == "seoul":
        supply = seoul_supply(at.date())
        return {
            key: len(row.schedule().roster(at, [str(i) for i in range(row.owned)]))
            for key, row in supply.items()
            if key in centers
        }
    # 대전 학습의 단일 모의 센터는 별도의 교대 제한이 없다.
    return {"mock-1": 1} if "mock-1" in centers else {}


class TruckActions:
    width = len(INTERVENTIONS)

    @staticmethod
    def masks(city):
        mask = np.repeat(city.active[:, None], len(INTERVENTIONS), axis=1)
        mask[city.truck_delegate | city.at_target] = False
        gap = (
            city.stations[:, TRUCK_COLUMNS.index("inventory")]
            - city.stations[:, TRUCK_COLUMNS.index("target_inventory")]
        )
        mask[np.abs(gap) == 1, 1] = False
        mask[:, 0] = True
        return mask.ravel()


def truck_spec(layout):
    columns, transforms, validity = state_schema(TRUCK_WIDTH)
    return {
        "version": 6,
        "policy": "T",
        "actions_per_station": 3,
        "columns": list(columns),
        "transforms": list(transforms),
        "valid_if": list(validity),
        "station_ids": list(layout.station_ids),
        "center_ids": list(layout.center_ids),
        "critic": {"pool": "active_station_mean", "masks": ["any_active"]},
    }


def truck_model(layout, holidays):
    from ai_backend.rebalancing.mileage_model import StationPolicy

    class TruckModel(StationPolicy):
        space = TruckActions

        def interventions(self, state):
            city = encode_observation(
                state,
                layout=self.layout,
                holidays=self.holidays,
                inference=True,
                state_width=TRUCK_WIDTH,
            )
            choices = self.predict(city)
            return {
                city.layout.station_ids[i]: INTERVENTIONS[int(choices[i])]
                for i in np.flatnonzero(city.active & ~city.truck_delegate)
            }

    return TruckModel(layout, holidays, state_width=TRUCK_WIDTH)


def truck_results(request, runtime, inputs):
    full = request.plan_type == "FULL_PLAN"
    state, _ = _forecast(inputs, runtime.average, full, runtime, historical=True)
    at = request.base_time
    keys = {c.center_id for c in state.snapshot.centers}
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
