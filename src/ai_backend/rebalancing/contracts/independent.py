"""지급 정책이 읽을 수 있는 값만 복사한다. 기존 E/F의 관측 계약은 유지한다."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Protocol

from .decision import Mileage, PolicyInput, StationAction, TruckIntervention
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
    # 시간 제약은 정책 열에 포함하지 않고 행동 집합에만 적용한다.
    tashu_operating: bool = field(default=False, kw_only=True)

    @classmethod
    def from_input(cls, state: PolicyInput):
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
            tashu_operating=state.tashu_operating,
        )


@dataclass(frozen=True, slots=True)
class HistoricalMileageView(MileageView):
    """서울 28열 실험. 배차용 과거 평균에서 앞 두 구간의 이용량만 복사한다."""

    averages: tuple[tuple[str, tuple[float, float, float, float]], ...]

    @classmethod
    def from_input(cls, state: PolicyInput):
        if state.region != "seoul":
            raise ValueError("과거 평균 28열은 서울 전용입니다.")
        base = MileageView.from_input(state)
        rows = ()
        if base.cutoff.month == base.at.month:
            rows = tuple(
                (
                    key,
                    (
                        f.first_30m.rentals,
                        f.first_30m.returns,
                        f.next_30m.rentals,
                        f.next_30m.returns,
                    ),
                )
                for key, f in (
                    state.forecasts
                    if state.mileage_averages is None
                    else state.mileage_averages
                ).items()
            )
        return cls(base.region, base.at, base.cutoff, base.stations, rows)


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
    def evaluate(self, state: PolicyInput) -> SeparateDecision: ...
