"""지급 정책이 읽을 수 있는 값만 복사한다. 기존 E/F의 관측 계약은 유지한다."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Protocol

from .decision import CityBudget, Mileage, PolicyInput, StationAction, TruckIntervention
from .state import Usage


@dataclass(frozen=True, slots=True)
class MileageStation:
    station_no: str
    center_id: str | None
    operating: bool
    inventory: int | None
    capacity: int
    usage: tuple[Usage, Usage, Usage]
    # 유효한 이웃은 인코딩할 때 고른다. 미수집 좌표와 이웃 0개를 구분한다.
    distances: tuple[tuple[str, float], ...] | None


@dataclass(frozen=True, slots=True)
class MileageView:
    region: str
    at: datetime
    cutoff: datetime
    stations: tuple[MileageStation, ...]
    budget: CityBudget | None

    @classmethod
    def from_input(cls, state: PolicyInput, budget: CityBudget | None):
        network = state.offer_network
        locations = network.missing_locations if network is not None else ()
        rows = tuple(
            MileageStation(
                s.station_no,
                s.center_id,
                s.operating,
                s.inventory,
                s.capacity,
                (s.recent_10m, s.recent_30m, s.recent_60m),
                None
                if network is None or s.station_no in locations
                else tuple(
                    (o.station_no, o.meters)
                    for o in network.options.get(s.station_no, ())
                ),
            )
            for s in state.snapshot.stations
        )
        return cls(
            state.region,
            state.snapshot.at,
            state.snapshot.observation_cutoff,
            rows,
            budget,
        )


@dataclass(frozen=True, slots=True)
class SeparateDecision:
    """지급 보류는 지급 맵에서 생략한다. 명시적인 미지급·개입 0%는 보존한다."""

    offers: Mapping[str, Mileage]
    interventions: Mapping[str, TruckIntervention]
    offer_error: str | None = None
    truck_error: str | None = None

    def __post_init__(self):
        for name in ("offers", "interventions"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def actions(self) -> dict[str, StationAction]:
        # 차량만 결정한 지점에서는 시민에게 혜택을 노출하지 않는다.
        return {
            key: StationAction(
                self.offers.get(key, Mileage.NONE), self.interventions.get(key)
            )
            for key in sorted(self.offers.keys() | self.interventions.keys())
        }


class SplitPolicy(Protocol):
    def evaluate(
        self, state: PolicyInput, budget: CityBudget | None
    ) -> SeparateDecision: ...
