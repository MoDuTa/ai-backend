"""두 시간 재고 기준과 매 결정 시각의 재고 전망을 분리한다."""

from collections.abc import Callable, Mapping
from math import ceil, floor, fsum

from ..contracts import (
    CityBudget,
    InventoryProjection,
    InventoryRange,
    NetworkSnapshot,
    PolicyInput,
    RangeStatus,
    StationForecast,
)
from ..contracts.state import _count

# 제공자는 해당 시각에 실제로 유효한 운영 기준만 반환한다.
RangeProvider = Callable[[NetworkSnapshot], Mapping[str, InventoryRange]]


def cumulative_net(forecast: StationForecast) -> tuple[float, ...]:
    """각 시점까지의 반납 − 대여. 시작점 0도 최소·최대 계산에 포함한다."""
    net = [0.0]
    changes = []
    for demand in (forecast.first_30m, forecast.next_30m, forecast.last_60m):
        if demand is not None:
            changes.extend((demand.returns, -demand.rentals))
            net.append(fsum(changes))
    return tuple(net)


class InventoryPlanner:
    """엔진 한 실행의 전체 계획을 보관한다. 예측기와 달리 시나리오 간 공유하지 않는다."""

    def __init__(
        self,
        safety_stock: int,
        spare_capacity: int,
        operating_ranges: RangeProvider | None,
    ) -> None:
        _count(safety_stock)
        _count(spare_capacity)
        self.safety_stock = safety_stock
        self.spare_capacity = spare_capacity
        self.operating_ranges = operating_ranges
        self._ranges: dict[str, InventoryRange] = {}
        self._status: dict[str, RangeStatus] = {}

    def _update(self, number: str, capacity: int, net: tuple[float, ...]) -> None:
        if len(net) < 4:
            self._status[number] = (
                RangeStatus.MISSING_120M if net else RangeStatus.MISSING_FORECAST
            )
            return
        lower = ceil(self.safety_stock - min(net))
        upper = floor(capacity - self.spare_capacity - max(net))
        if lower > upper:
            self._status[number] = RangeStatus.INFEASIBLE
            return
        self._ranges[number] = InventoryRange(lower, (lower + upper) // 2, upper)
        self._status[number] = RangeStatus.COMPUTED

    def observe(
        self,
        snapshot: NetworkSnapshot,
        forecasts: Mapping[str, StationForecast],
        *,
        full_plan: bool,
        complete_routes: bool = False,
        internal_120m: bool = False,
        budget: CityBudget | None = None,
    ) -> PolicyInput:
        operating = (
            self.operating_ranges(snapshot) if self.operating_ranges is not None else {}
        )
        if any(key not in snapshot.by_station for key in operating):
            raise ValueError("운영 재고 기준에 미등록 대여소가 있습니다.")
        if any(not isinstance(value, InventoryRange) for value in operating.values()):
            raise TypeError("운영 재고 기준은 InventoryRange여야 합니다.")
        visible = {}
        for key, value in forecasts.items():
            if not isinstance(value, StationForecast):
                raise TypeError(f"{key}의 StationForecast 입력을 확인하세요.")
            if not full_plan and not internal_120m and value.last_60m is not None:
                # 외부 예측기가 항상 세 구간을 반환해도 부분 계획에는 앞 두 구간만 노출한다.
                value = StationForecast(value.first_30m, value.next_30m)
            visible[key] = value
        if full_plan:
            # 새 구간의 예측이 누락돼도 이전 계획을 연장하지 않는다.
            self._ranges.clear()
            self._status.clear()

        projections = {}
        ranges = {}
        status = {}
        for station in snapshot.stations:
            key = station.station_no
            if (
                not station.operating
                or station.inventory is None
                or station.capacity == 0
            ):
                status[key] = RangeStatus.UNAVAILABLE
                continue

            forecast = visible.get(key)
            net = cumulative_net(forecast) if forecast is not None else ()
            if net:
                stock = station.inventory
                projections[key] = InventoryProjection(
                    stock + net[1],
                    stock + net[2],
                    stock + net[3] if len(net) == 4 else None,
                )

            # 운영 기준이 도중에 만료되면 같은 계획 구간의 모의 기준으로 돌아간다.
            if full_plan:
                self._update(key, station.capacity, net)
            supplied = operating.get(key)
            if supplied is not None and supplied.maximum <= station.capacity:
                ranges[key] = supplied
                status[key] = RangeStatus.OPERATING
            else:
                if key in self._ranges:
                    ranges[key] = self._ranges[key]
                status[key] = self._status.get(key, RangeStatus.WAITING_FOR_PLAN)
        return PolicyInput(
            snapshot,
            visible,
            ranges,
            projections,
            status,
            complete_routes=complete_routes,
            budget=budget,
        )
