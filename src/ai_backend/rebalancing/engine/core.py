"""10분 단위 서울 전역 정책 결정과 사건 실행. 외부 서비스나 파일 경로를 참조하지 않는다."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType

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
from .balance import BikeBalance, ConservationError, Fleet, ReturnOption
from .events import EventQueue, EventResult, Trip, TruckCompletion
from .inventory import InventoryPlanner, RangeProvider
from .network import Interval

STEP = timedelta(minutes=10)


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
        carry_in: Iterable[Trip] = (),
        external_stations: Iterable[str] = (),
        return_options: Mapping[str, Iterable[ReturnOption]] | None = None,
    ) -> None:
        self._queue = EventQueue(trips)
        self._fleet = Fleet(
            initial, self._queue, carry_in, external_stations, return_options or {}
        )
        self._balance = self._fleet.measure(initial)
        self._snapshot = initial
        self._predictor = predictor
        self._planner = InventoryPlanner(safety_stock, spare_capacity, operating_ranges)
        self._policy = policy
        self._dispatcher = dispatcher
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
        if self._dispatcher is not None:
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
        for kind, event in self._queue.before(stop):
            results.append(self._fleet.apply(interval, kind, event))

        updated = interval.finish(stop)
        self._balance = self._fleet.measure(updated)
        self._snapshot = updated
        self._observation = None
        self._plan = None
        return StepResult(plan, tuple(results), self.snapshot, self.balance)
