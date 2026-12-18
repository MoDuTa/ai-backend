"""예측, 정책 결정, 센터 배차 사이에 전달하는 값."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from types import MappingProxyType

from .state import NetworkSnapshot, _count, _identifier


@dataclass(frozen=True, slots=True)
class Demand:
    """단일 구간의 예상 건수. 소수점은 누적 계산 전까지 유지한다."""

    rentals: float
    returns: float

    def __post_init__(self) -> None:
        for value in (self.rentals, self.returns):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("예상 이용량은 유한한 0 이상의 수여야 합니다.")


@dataclass(frozen=True, slots=True)
class StationForecast:
    first_30m: Demand
    next_30m: Demand
    last_60m: Demand | None = None  # 전체 계획에서만 사용하는 60~120분 구간

    def __post_init__(self) -> None:
        if not isinstance(self.first_30m, Demand) or not isinstance(
            self.next_30m, Demand
        ):
            raise TypeError("앞 두 구간은 각각 30분 수요가 필요합니다.")
        if self.last_60m is not None and not isinstance(self.last_60m, Demand):
            raise TypeError("마지막 구간에는 60분 수요를 지정하세요.")


@dataclass(frozen=True, slots=True)
class InventoryRange:
    minimum: int
    target: int
    maximum: int

    def __post_init__(self) -> None:
        for value in (self.minimum, self.target, self.maximum):
            _count(value)
        if not self.minimum <= self.target <= self.maximum:
            raise ValueError("재고 기준은 최소 ≤ 적정 ≤ 최대 순서여야 합니다.")


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """예측 또는 재고 기준이 없는 지점은 해당 매핑에서만 생략한다."""

    snapshot: NetworkSnapshot
    forecasts: Mapping[str, StationForecast]
    ranges: Mapping[str, InventoryRange] = field(default_factory=dict)

    def __post_init__(self) -> None:
        forecasts, ranges = dict(self.forecasts), dict(self.ranges)
        for values, expected in (
            (forecasts, StationForecast),
            (ranges, InventoryRange),
        ):
            for station_no, value in values.items():
                if station_no not in self.snapshot.by_station:
                    raise ValueError(
                        f"정책 입력에 미등록 대여소가 있습니다: {station_no}"
                    )
                if not isinstance(value, expected):
                    raise TypeError(
                        f"{station_no}의 {expected.__name__} 입력을 확인하세요."
                    )
        object.__setattr__(self, "forecasts", MappingProxyType(forecasts))
        object.__setattr__(self, "ranges", MappingProxyType(ranges))


class Mileage(Enum):
    NONE = "none"
    RENTAL_100 = "rental_100"
    RETURN_100 = "return_100"


class TruckIntervention(Enum):
    NONE = 0
    HALF = 50
    FULL = 100


@dataclass(frozen=True, slots=True)
class StationAction:
    mileage: Mileage
    # None은 규칙 배차에 위임한다. 명시적 0%와 구분한다.
    intervention: TruckIntervention | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mileage, Mileage):
            raise TypeError("유효한 마일리지 행동을 지정하세요.")
        if self.intervention is not None and not isinstance(
            self.intervention, TruckIntervention
        ):
            raise TypeError("트럭 개입률은 0, 50, 100% 중 하나여야 합니다.")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """전역 행동이 확정된 뒤에만 센터별 배차에 전달한다."""

    observation: PolicyInput
    actions: Mapping[str, StationAction]

    def __post_init__(self) -> None:
        actions = dict(self.actions)
        for station_no, action in actions.items():
            station = self.observation.snapshot.by_station.get(station_no)
            if station is None or not station.operating or station.inventory is None:
                raise ValueError(f"행동을 적용할 수 없는 대여소입니다: {station_no}")
            if not isinstance(action, StationAction):
                raise TypeError(f"잘못된 대여소 행동입니다: {station_no}")
        object.__setattr__(self, "actions", MappingProxyType(actions))


@dataclass(frozen=True, slots=True)
class TruckTask:
    """차량별 방문 순서에 따른 계획량. 재고에는 작업 완료 후 반영한다."""

    truck_id: str
    station_no: str
    delivery: int = 0
    pickup: int = 0

    def __post_init__(self) -> None:
        _identifier(self.truck_id)
        _identifier(self.station_no)
        _count(self.delivery)
        _count(self.pickup)
        if not (self.delivery or self.pickup):
            raise ValueError("배차 작업에는 배치 또는 수거 수량이 필요합니다.")
