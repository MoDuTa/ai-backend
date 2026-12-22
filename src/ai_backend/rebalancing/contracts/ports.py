"""구현체는 실행 시 주입한다. 각 계층은 이 모듈에서 외부 라이브러리를 읽지 않는다."""

from collections.abc import Mapping
from datetime import date
from typing import Protocol

from .decision import (
    PolicyDecision,
    PolicyInput,
    StationAction,
    StationForecast,
    TruckTask,
)
from .state import NetworkSnapshot


class DemandPredictor(Protocol):
    def predict(
        self, snapshot: NetworkSnapshot, *, full_plan: bool
    ) -> Mapping[str, StationForecast]:
        """기준 시각까지의 정보로 대여소별 구간 수요를 예측한다."""
        ...


class MileagePolicy(Protocol):
    def decide(self, observation: PolicyInput) -> Mapping[str, StationAction]:
        """모든 지점에 같은 시각의 상태를 사용한다. 공동 정책은 트럭 개입률도 정한다."""
        ...


class DispatchPolicy(Protocol):
    def plan(self, center_id: str, decision: PolicyDecision) -> tuple[TruckTask, ...]:
        """해당 센터 소속 지점에 대한 차량별 방문 작업을 순서대로 반환한다."""
        ...


class SimulationRepository(Protocol):
    def load_initial(self, day: date) -> NetworkSnapshot:
        """해당 일자 시작 시점의 전역 상태를 불러온다."""
        ...

    def save_snapshot(self, run_id: str, snapshot: NetworkSnapshot) -> None:
        """실행 ID와 결정 시각별로 재생할 상태를 저장한다."""
        ...
