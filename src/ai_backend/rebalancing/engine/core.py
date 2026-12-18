"""10분 단위 서울 전역 정책 결정과 사건 실행. 외부 서비스나 파일 경로를 참조하지 않는다."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Protocol

from ..contracts import (
    DemandPredictor,
    DispatchPolicy,
    MileagePolicy,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
    StationAction,
    TruckTask,
)
from .balance import BikeBalance, ConservationError, Fleet
from .citizens import CitizenChoice, CitizenResponse, ReturnOption
from .events import EventQueue, EventResult, Trip, TruckCompletion
from .inventory import InventoryPlanner, RangeProvider
from .network import Interval

STEP = timedelta(minutes=10)


class VehicleOperations(Protocol):
    """차량 상태와 경로 탐색은 엔진 밖에 두고 확정 사건만 시각순으로 처리한다."""

    def dispatch(
        self, decision: PolicyDecision
    ) -> Mapping[str, tuple[TruckTask, ...]]: ...
    def start(self, queue: EventQueue, at: datetime, stop: datetime) -> None: ...
    def complete(self, event: TruckCompletion, result: EventResult) -> None: ...
    def finish(self, interval: Interval) -> None: ...


def planning_period(at: datetime) -> datetime:
    """서울 재고 기준을 새로 산출하는 2시간 구간의 시작."""
    return at.replace(hour=at.hour // 2 * 2, minute=0, second=0, microsecond=0)


@dataclass(frozen=True, slots=True)
class StepPlan:
    decision: PolicyDecision
    by_center: Mapping[str, tuple[TruckTask, ...]]


@dataclass(frozen=True, slots=True)
class StepResult:
    plan: StepPlan
    events: tuple[EventResult, ...]
    snapshot: NetworkSnapshot
    balance: BikeBalance
    choices: tuple[CitizenChoice, ...] = ()


class SimulationEngine:
    """한 인스턴스는 한 시나리오만 실행한다. 입력 스냅샷과 운행은 재사용할 수 있다."""

    def __init__(
        self,
        initial: NetworkSnapshot,
        trips: Iterable[Trip],
        *,
        predictor: DemandPredictor | None = None,
        safety_stock: int = 2,
        spare_capacity: int = 2,
        operating_ranges: RangeProvider | None = None,
        policy: MileagePolicy | None = None,
        dispatcher: DispatchPolicy | None = None,
        vehicles: VehicleOperations | None = None,
        carry_in: Iterable[Trip] = (),
        external_stations: Iterable[str] = (),
        return_options: Mapping[str, Iterable[ReturnOption]] | None = None,
        offer_options: Mapping[str, Iterable[ReturnOption]] | None = None,
        response: CitizenResponse | None = None,
    ) -> None:
        self._queue = EventQueue(trips)
        self._fleet = Fleet(
            initial,
            self._queue,
            carry_in,
            external_stations,
            return_options or {},
            response or CitizenResponse(),
            offer_options,
        )
        self._balance = self._fleet.measure(initial)
        self._snapshot = initial
        self._predictor = predictor
        self._planner = InventoryPlanner(safety_stock, spare_capacity, operating_ranges)
        self._policy = policy
        if dispatcher is not None and vehicles is not None:
            raise ValueError("모의 배차와 차량 배차는 동시에 사용할 수 없습니다.")
        self._dispatcher = dispatcher
        self._vehicles = vehicles
        self._observation: PolicyInput | None = None
        self._plan: StepPlan | None = None

    @property
    def snapshot(self) -> NetworkSnapshot:
        return self._snapshot

    @property
    def balance(self) -> BikeBalance:
        return self._balance

    @property
    def in_transit(self) -> Mapping[str, Trip]:
        return MappingProxyType(self._fleet.riding)

    @property
    def held(self) -> Mapping[str, Trip]:
        return MappingProxyType(self._fleet.held)

    @property
    def pending_choices(self) -> Mapping[str, CitizenChoice]:
        """아직 대안 지점에 도착하지 않은 이동. 정책 관측과 분리한다."""
        return MappingProxyType(self._fleet.pending)

    def observe(self) -> PolicyInput:
        """현재 구간의 사건을 처리하기 전에 전역 상태를 한 번만 예측한다."""
        if self._observation is None:
            at = self.snapshot.at
            full_plan = at == planning_period(at)
            forecasts = (
                self._predictor.predict(self.snapshot, full_plan=full_plan)
                if self._predictor is not None
                else {}
            )
            self._observation = self._planner.observe(
                self.snapshot, forecasts, full_plan=full_plan
            )
        return self._observation

    def plan(self, actions: Mapping[str, StationAction] | None = None) -> StepPlan:
        """직접 전달한 행동이 있으면 내장 정책 대신 사용한다. 계획만으로 재고는 바뀌지 않는다."""
        if self._plan is not None:
            if actions is not None and actions != self._plan.decision.actions:
                raise ValueError("이미 확정한 구간의 행동을 바꿀 수 없습니다.")
            return self._plan

        observation = self.observe()
        if actions is None:
            actions = (
                self._policy.decide(observation) if self._policy is not None else {}
            )
        decision = PolicyDecision(observation, actions)
        plans = {}
        if self._vehicles is not None:
            plans.update(self._vehicles.dispatch(decision))
        elif self._dispatcher is not None:
            for center_id in sorted(c.center_id for c in self.snapshot.centers):
                tasks = tuple(self._dispatcher.plan(center_id, decision))
                for task in tasks:
                    station = self.snapshot.by_station.get(task.station_no)
                    if station is None or station.center_id != center_id:
                        raise ValueError(
                            f"센터 {center_id} 관할 밖의 배차입니다: {task.station_no}"
                        )
                plans[center_id] = tasks
        self._plan = StepPlan(decision, MappingProxyType(plans))
        return self._plan

    def schedule_completion(self, event: TruckCompletion) -> None:
        """현재 또는 이후 구간의 확정 상하차를 등록한다. 동일한 재전송은 무시한다."""
        if self._vehicles is not None:
            raise ValueError("차량 배차 중에는 수동 완료 사건을 등록할 수 없습니다.")
        station = self.snapshot.by_station.get(event.task.station_no)
        if station is None or station.center_id is None:
            raise ValueError(f"담당 센터를 확인할 수 없습니다: {event.task.station_no}")
        self._queue.schedule(event, self.snapshot.at)

    def step(self, actions: Mapping[str, StationAction] | None = None) -> StepResult:
        """[현재 시각, 현재 시각 + 10분) 안의 사건만 처리해 다음 상태를 반환한다."""
        if self._fleet.failed:
            raise ConservationError("수량 불일치로 중단한 실행입니다.")
        plan = self.plan(actions)
        stop = self.snapshot.at + STEP
        interval = Interval(self.snapshot)
        results = []
        choices = []
        if self._vehicles is not None:
            self._vehicles.start(self._queue, self.snapshot.at, stop)
        for kind, event in self._queue.before(stop):
            result = self._fleet.apply(
                interval, kind, event, plan.decision.actions, choices
            )
            if result is None:
                continue
            results.append(result)
            if self._vehicles is not None and isinstance(event, TruckCompletion):
                self._vehicles.complete(event, result)

        if self._vehicles is not None:
            self._vehicles.finish(interval)
        updated = interval.finish(stop)
        self._balance = self._fleet.measure(updated)
        self._snapshot = updated
        self._observation = None
        self._plan = None
        return StepResult(
            plan, tuple(results), self.snapshot, self.balance, tuple(choices)
        )
