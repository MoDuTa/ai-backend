"""예측, 정책 결정, 센터 배차 사이에 전달하는 값."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum, StrEnum
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..engine.citizens import OfferNetwork

from .state import NetworkSnapshot, _count, _identifier


@dataclass(frozen=True, slots=True)
class Demand:
    """단일 구간의 예상 건수. 소수점은 누적 계산 전까지 유지한다."""

    rentals: float
    returns: float

    def __post_init__(self) -> None:
        for value in (self.rentals, self.returns):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("예상 이용량은 유한한 수여야 합니다.")
        # 회귀 출력의 음수 건수만 보정한다. 예상 재고는 고갈 위험을 나타내므로 자르지 않는다.
        object.__setattr__(self, "rentals", max(0, self.rentals))
        object.__setattr__(self, "returns", max(0, self.returns))


@dataclass(frozen=True, slots=True)
class StationForecast:
    first_30m: Demand
    next_30m: Demand
    last_60m: Demand | None = (
        None  # 60~120분. 동적 추론은 매 회차, 외부 응답은 전체 계획만
    )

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
class InventoryProjection:
    """현재 재고에 시민의 누적 순유입만 반영한 예상 재고(대)."""

    after_30m: float
    after_60m: float
    after_120m: float | None = None


class RangeStatus(StrEnum):
    OPERATING = "operating"
    COMPUTED = "computed"
    COMPROMISE = "compromise"
    SHORTENED = "shortened"
    UNAVAILABLE = "unavailable"
    WAITING_FOR_PLAN = "waiting_for_plan"
    MISSING_FORECAST = "missing_forecast"
    MISSING_120M = "missing_120m"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True, slots=True)
class RangePlan:
    """모의 기준의 유효 구간과 단축 전 120분 하한·상한의 충돌 크기(대)."""

    calculated_at: datetime
    expires_at: datetime | None
    horizon_minutes: int | None
    conflict: int


@dataclass(frozen=True, slots=True)
class CityBudget:
    """지급 원장과 결과 보고에만 쓰는 지자체 월 예산(P)."""

    limit: int
    remaining: int

    def __post_init__(self):
        _count(self.limit)
        _count(self.remaining)
        if self.remaining > self.limit:
            raise ValueError("월 예산보다 잔액이 많습니다.")

    @property
    def can_offer(self) -> bool:
        return self.remaining >= 10


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """예측 또는 재고 기준이 없는 지점은 해당 매핑에서만 생략한다."""

    snapshot: NetworkSnapshot
    forecasts: Mapping[str, StationForecast]
    ranges: Mapping[str, InventoryRange] = field(default_factory=dict)
    projections: Mapping[str, InventoryProjection] = field(default_factory=dict)
    range_status: Mapping[str, RangeStatus] = field(default_factory=dict)
    # 전체 차량 경로를 확인했을 때에만 방문이 없는 지점의 미기재 잔량을 0으로 읽는다.
    complete_routes: bool = False
    range_plans: Mapping[str, RangePlan] = field(default_factory=dict)
    safety_stock: int = 2
    spare_capacity: int = 2
    region: str = "seoul"
    # 실제 모의 배차기가 있으면 해당 근무표를 우선한다. 그 외는 지역 공통표를 적용한다.
    dispatch_open: bool | None = None
    offer_network: "OfferNetwork | None" = field(default=None, repr=False)
    rostered_trucks: Mapping[str, int] | None = None
    # 근무 중이어도 정기 배차 사이에는 T가 재배치에 개입할 수 없다.
    dispatch_due: bool = True
    tashu_operating: bool = False
    mileage_averages: Mapping[str, StationForecast] | None = None

    def truck_input(self):
        """시민 제안 후보와 지급 조건을 트럭 호출에 전달하지 않는다."""
        if self.mileage_averages is not None or (
            self.tashu_operating and self.offer_network is not None
        ):
            return replace(self, offer_network=None, mileage_averages=None)
        return self

    @property
    def allow_truck_call(self):
        """대전 운영일의 정기 회차를 두 독립형 지급 조합에서 동일하게 판정한다."""
        return not self.tashu_operating or bool(
            self.dispatch_open
            and self.dispatch_due
            and any((self.rostered_trucks or {}).values())
            and any(c.active_trucks for c in self.snapshot.centers)
        )

    def __post_init__(self) -> None:
        if self.tashu_operating and self.region != "daejeon":
            raise ValueError("대전 운영일 정책의 지역을 확인하세요.")
        _count(self.safety_stock)
        if self.mileage_averages is not None:
            object.__setattr__(
                self, "mileage_averages", MappingProxyType(dict(self.mileage_averages))
            )
        if self.rostered_trucks is not None:
            counts = dict(self.rostered_trucks)
            if counts.keys() != {c.center_id for c in self.snapshot.centers}:
                raise ValueError("근무표와 센터 목록이 다릅니다.")
            for count in counts.values():
                _count(count)
            object.__setattr__(self, "rostered_trucks", MappingProxyType(counts))
        _count(self.spare_capacity)
        if type(self.complete_routes) is not bool:
            raise ValueError("차량 경로 확인 여부는 bool이어야 합니다.")
        for name, expected in (
            ("forecasts", StationForecast),
            ("ranges", InventoryRange),
            ("projections", InventoryProjection),
            ("range_status", RangeStatus),
            ("range_plans", RangePlan),
        ):
            values = dict(getattr(self, name))
            for station_no, value in values.items():
                if station_no not in self.snapshot.by_station:
                    raise ValueError(
                        f"정책 입력에 미등록 대여소가 있습니다: {station_no}"
                    )
                if not isinstance(value, expected):
                    raise TypeError(
                        f"{station_no}의 {expected.__name__} 입력을 확인하세요."
                    )
            object.__setattr__(self, name, MappingProxyType(values))


class Mileage(Enum):
    """행동표 순서대로 정의한다. 저장 문자열과 방향별 제안액을 함께 관리한다."""

    NONE = "none", 0, 0
    RENTAL_100 = "rental_100", 100, 0
    RENTAL_200 = "rental_200", 200, 0
    RETURN_100 = "return_100", 0, 100
    RETURN_200 = "return_200", 0, 200

    def __new__(cls, code: str, rental: int, returned: int):
        member = object.__new__(cls)
        member._value_ = code
        member.rental_points = rental
        member.return_points = returned
        return member

    @property
    def points(self) -> int:
        return self.rental_points + self.return_points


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
    damaged: int = 0

    def __post_init__(self) -> None:
        _identifier(self.truck_id)
        _identifier(self.station_no)
        _count(self.delivery)
        _count(self.pickup)
        _count(self.damaged)
        if not (self.delivery or self.pickup or self.damaged):
            raise ValueError("배차 작업에는 배치 또는 수거 수량이 필요합니다.")
