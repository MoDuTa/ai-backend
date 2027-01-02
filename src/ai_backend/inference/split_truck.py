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
from ai_backend.rebalancing.engine.operating import operating_basis
from ai_backend.rebalancing.fieldops.goals import policy_goals
from ai_backend.rebalancing.fieldops.routing_settings import DispatchCadence
from ai_backend.rebalancing.fieldops.shifts import REGIONAL_SHIFTS, TashuSchedule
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


@dataclass(frozen=True)
class TashuComparison:
    """검증된 로컬 체크포인트와 대전 요청을 대조한다. 운영 묶음에서 자동 선택하지 않는다."""

    schedule: TashuSchedule
    cadence: DispatchCadence
    conflict: str
    basis: str | dict[str, str]

    @classmethod
    def from_spec(cls, spec):
        from ai_backend.rebalancing.date_split import check_calendar_inputs
        from ai_backend.rebalancing.fieldops.dispatch_checkpoint import saved_dispatch
        from ai_backend.rebalancing.fieldops.supply import verify_tashu_routes

        check_calendar_inputs(spec)
        if (
            spec.get("region") != "daejeon"
            or not spec.get("execution", {}).get("calendar")
            or not spec.get("dispatch")
        ):
            raise ValueError("대전 운영일의 저장된 배차 조건이 필요합니다.")
        settings = saved_dispatch(spec)
        if (
            not settings
            or settings.routing_preset != "T08"
            or settings.routing.split_mode != "fixed"
        ):
            raise ValueError("대전 운영일의 T08 고정 분할을 확인하세요.")
        from ai_backend.rebalancing.engine.operating import (
            capacity_months,
            training_basis,
        )

        days = spec["inputs"]["days"]
        _, conflict, basis = training_basis(days)
        months = capacity_months(days)
        if months:
            basis = {m: item["stations"] for m, item in months.items()}
        values = {verify_tashu_routes(row["routes"], day) for day, row in days.items()}
        if len(values) != 1:
            raise ValueError("대전 학습일의 편성·충돌·지점별 K가 다릅니다.")
        schedule = values.pop()
        if schedule.name == "TRK-03" or conflict not in ("I00", "I02"):
            raise ValueError("대전 선정 편성·충돌 조건을 확인하세요.")
        return cls(schedule, settings.cadence, conflict, basis)

    def check(self, runtime, inputs):
        from ai_backend.rebalancing.engine.network import ReturnLimit
        from ai_backend.rebalancing.regions import TASHU_DEPOT

        if (
            runtime.region != "daejeon"
            or runtime.offer_network is None
            or runtime.offer_network.limit != ReturnLimit.UNLIMITED
        ):
            raise ValueError("대전 운영일 지역·반납 후보망이 다릅니다.")
        if inputs.held or any(
            s.center_id != TASHU_DEPOT for s in inputs.snapshot.stations
        ):
            raise ValueError("대전 기준판 매핑·센터·K를 확인하세요.")
        expected = self.basis
        if isinstance(expected, dict):
            from datetime import timedelta

            month = (inputs.snapshot.at - timedelta(hours=1)).strftime("%Y-%m")
            expected = expected.get(month)
        if operating_basis(inputs.snapshot.stations) != expected:
            raise ValueError("학습 지점·센터·K와 적용 기준판이 다릅니다.")

    def bind(self, state):
        from ai_backend.rebalancing.regions import TASHU_DEPOT

        at = state.snapshot.at
        size = len(self.schedule.roster(at, [str(i) for i in range(11)]))
        return replace(
            state,
            tashu_operating=True,
            dispatch_open=self.schedule.operating(at),
            dispatch_due=self.cadence.due(at, self.schedule.opens(at)),
            rostered_trucks={
                c.center_id: size if c.center_id == TASHU_DEPOT else 0
                for c in state.snapshot.centers
            },
        )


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


def truck_results(request, runtime, inputs, *, operating=None):
    if operating:
        operating.check(runtime, inputs)
    full = request.plan_type == "FULL_PLAN"
    state, _ = _forecast(
        inputs, runtime.average, full, runtime, historical=True, operating=operating
    )
    if operating:
        state = operating.bind(state)
    at = request.base_time
    keys = {c.center_id for c in state.snapshot.centers}
    counts = state.rostered_trucks
    if counts is None:
        counts = roster(runtime.region, at, keys)
        state = replace(state, rostered_trucks={k: counts.get(k, 0) for k in keys})
    schedule = operating.schedule if operating else REGIONAL_SHIFTS[runtime.region]
    use = runtime.truck is not None and (not schedule or schedule.operating(at))
    actions = {}
    if operating and not state.allow_truck_call:
        use = False
    if use and at.year in runtime.calendar_years:
        try:
            for key, action in runtime.truck(state.truck_input()).items():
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
