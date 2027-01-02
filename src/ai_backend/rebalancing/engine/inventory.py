"""두 시간 재고 기준과 매 결정 시각의 재고 전망을 분리한다."""

from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from math import ceil, floor, fsum

from ..contracts import (
    Demand,
    InventoryProjection,
    InventoryRange,
    NetworkSnapshot,
    PolicyInput,
    RangePlan,
    RangeStatus,
    StationForecast,
)
from ..contracts.state import _count
from .citizens import OfferNetwork

# 제공자는 해당 시각에 실제로 유효한 운영 기준만 반환한다.
RangeProvider = Callable[[NetworkSnapshot], Mapping[str, InventoryRange]]


def independent_inventory(region: str) -> dict[str, bool]:
    """독립 정책에만 적용한다. 다른 지역은 각각의 기존 실행 경로를 유지한다."""
    if region == "seoul":
        return {"shorten_ranges": False, "seoul_compromise": True}
    return {}


def planning_period(at: datetime) -> datetime:
    """정규 갱신은 자정부터 짝수 시각마다 진행한다."""
    return at.replace(hour=at.hour // 2 * 2, minute=0, second=0, microsecond=0)


def stock_limits(
    capacity: int, safety: int, spare: int, net: tuple[float, ...]
) -> tuple[int, int]:
    """net의 원점이 되는 시각에 필요한 재고. 역전 시에도 두 경계를 보존한다."""
    return ceil(safety - min(net)), floor(capacity - spare - max(net))


def cumulative_net(forecast: StationForecast) -> tuple[float, ...]:
    """각 시점까지의 반납 − 대여. 시작점 0도 최소·최대 계산에 포함한다."""
    return net_changes(forecast.first_30m, forecast.next_30m, forecast.last_60m)


def net_changes(*segments: Demand | None) -> tuple[float, ...]:
    net = [0.0]
    changes = []
    for demand in segments:
        if demand is not None:
            changes.extend((demand.returns, -demand.rentals))
            net.append(fsum(changes))
    return tuple(net)


def compromise_range(capacity: int, lower: int, upper: int) -> InventoryRange:
    """서울 I02. 대여 가능 1대를 남기며 최악의 위반을 최소화한다.

    정수 동률이면 작은 쪽을 택한다. 최적값보다 위반이 1대 이내로
    늘어나는 범위만 허용해 부분 개입과 전량 개입을 구분한다.
    """
    if capacity < 1 or lower <= upper:
        raise ValueError("양의 거치대 수와 역전된 재고 기준이 필요합니다.")
    target = min(capacity, max(1, (lower + upper) // 2))
    tolerance = max(lower - target, target - upper) + 1
    return InventoryRange(
        max(1, lower - tolerance), target, min(capacity, upper + tolerance)
    )


class InventoryPlanner:
    """엔진 한 실행의 전체 계획을 보관한다. 예측기와 달리 시나리오 간 공유하지 않는다."""

    def __init__(
        self,
        safety_stock: int,
        spare_capacity: int,
        operating_ranges: RangeProvider | None,
        *,
        shorten_ranges: bool = False,
        seoul_compromise: bool = False,
        tashu_conflict: str | None = None,
    ) -> None:
        _count(safety_stock)
        _count(spare_capacity)
        self.safety_stock = safety_stock
        self.spare_capacity = spare_capacity
        self.operating_ranges = operating_ranges
        # 외부 API의 2시간 기준은 그대로 두고 모의 환경에서만 단축을 허용한다.
        if shorten_ranges and seoul_compromise:
            raise ValueError("재고 단축과 서울 절충을 함께 쓸 수 없습니다.")
        if tashu_conflict is not None and (
            tashu_conflict not in ("I00", "I02") or shorten_ranges or seoul_compromise
        ):
            raise ValueError("대전 I00/I02는 재고 단축·서울 판본과 혼용할 수 없습니다.")
        self.tashu_conflict = tashu_conflict
        self.conflicts = {}
        self.seoul_compromise = seoul_compromise
        self.shorten_ranges = shorten_ranges
        self._ranges: dict[str, InventoryRange] = {}
        self._status: dict[str, RangeStatus] = {}
        self._plans: dict[str, RangePlan] = {}
        self._refresh: dict[str, datetime] = {}
        self._period_end: datetime | None = None
        self._supplied = False
        self.stats: Counter[str] = Counter()

    def restore_midnight(self, midnight, ranges):
        if not self.tashu_conflict or self._period_end is not None:
            raise ValueError("신규 대전의 첫 계획만 복원할 수 있습니다.")
        self._period_end = midnight + timedelta(hours=2)
        self._ranges = dict(ranges)
        self._plans = {k: RangePlan(midnight, self._period_end, 120, 0) for k in ranges}
        self._status = {k: RangeStatus.OPERATING for k in ranges}

    def has_plan(self, at: datetime) -> bool:
        """근무 시작 시 정규 계획 전체가 없거나 만료된 경우만 복구한다."""
        return (
            self._period_end is not None
            and at < self._period_end
            and (
                self._supplied
                or any(
                    self._refresh.get(k, self._period_end) > at for k in self._ranges
                )
            )
        )

    def needs_refresh(self, at: datetime) -> bool:
        return any(end <= at for end in self._refresh.values())

    def _update(
        self,
        number: str,
        capacity: int,
        net: tuple[float, ...],
        at: datetime,
        end: datetime,
    ) -> None:
        if len(net) < 4:
            self._status[number] = (
                RangeStatus.MISSING_120M if net else RangeStatus.MISSING_FORECAST
            )
            self.stats[self._status[number].value] += 1
            return
        conflict = 0
        horizons = ((120, 4), (60, 3), (30, 2)) if self.shorten_ranges else ((120, 4),)
        for minutes, size in horizons:
            lower, upper = stock_limits(
                capacity, self.safety_stock, self.spare_capacity, net[:size]
            )
            if lower > upper:
                if minutes == 120:
                    conflict = lower - upper
                    self.stats["inverted_120m"] += 1
                    self.stats["conflict_bikes"] += conflict
                    if self.tashu_conflict:
                        self.conflicts[number] = (lower, upper)
                    if self.seoul_compromise or self.tashu_conflict == "I02":
                        self._ranges[number] = compromise_range(capacity, lower, upper)
                        self._plans[number] = RangePlan(at, end, 120, conflict)
                        self._status[number] = RangeStatus.COMPROMISE
                        self.stats["compromise"] += 1
                        return
                continue
            expires = min(end, at + timedelta(minutes=minutes))
            if expires < end:
                self._refresh[number] = expires
            self._plans[number] = RangePlan(at, expires, minutes, conflict)
            self._ranges[number] = InventoryRange(lower, (lower + upper) // 2, upper)
            self._status[number] = (
                RangeStatus.SHORTENED if conflict else RangeStatus.COMPUTED
            )
            self.stats[f"selected_{minutes}m"] += 1
            return
        self._plans[number] = RangePlan(at, None, None, conflict)
        self._status[number] = RangeStatus.INFEASIBLE
        self.stats["infeasible"] += 1

    def observe(
        self,
        snapshot: NetworkSnapshot,
        forecasts: Mapping[str, StationForecast],
        *,
        full_plan: bool,
        complete_routes: bool = False,
        internal_120m: bool = False,
        region: str = "seoul",
        dispatch_open: bool | None = None,
        dispatch_due: bool = True,
        rostered_trucks: Mapping[str, int] | None = None,
        offer_network: OfferNetwork | None = None,
    ) -> PolicyInput:
        if self.tashu_conflict and region != "daejeon":
            raise ValueError("대전 재고 판본의 지역이 다릅니다.")
        if self.seoul_compromise and region != "seoul":
            raise ValueError("재고 절충은 서울에만 적용합니다.")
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
        at = snapshot.at
        end = planning_period(at) + timedelta(hours=2)
        due = set()
        if full_plan or self._period_end != end:
            # 새 구간의 예측이 누락돼도 이전 계획을 연장하지 않는다.
            self._period_end = end
            self.conflicts.clear()
            self._ranges.clear()
            self._status.clear()
            self._plans.clear()
            self._refresh.clear()
        else:
            # 만료된 지점은 새 전망이나 재고가 없어도 기존 기준을 먼저 폐기한다.
            due = {key for key, expiry in self._refresh.items() if expiry <= at}
            self.stats["exception_refreshes"] += len(due)
            for key in due:
                del (
                    self._ranges[key],
                    self._status[key],
                    self._plans[key],
                    self._refresh[key],
                )

        projections = {}
        ranges = {}
        status = {}
        plans = {}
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
            if full_plan or key in due:
                # 예외 회차의 세 번째 구간은 재산출에만 사용한다. 부분 응답은 그대로 둔다.
                if key in due and forecast is not None and len(net) < 4:
                    net = cumulative_net(forecasts[key])
                self._update(key, station.capacity, net, at, end)
            supplied = operating.get(key)
            if supplied is not None and supplied.maximum <= station.capacity:
                ranges[key] = supplied
                status[key] = RangeStatus.OPERATING
            else:
                if key in self._plans:
                    plans[key] = self._plans[key]
                if key in self._ranges:
                    ranges[key] = self._ranges[key]
                status[key] = self._status.get(key, RangeStatus.WAITING_FOR_PLAN)
        self._supplied = RangeStatus.OPERATING in status.values()
        return PolicyInput(
            snapshot,
            visible,
            ranges,
            projections,
            status,
            complete_routes=complete_routes,
            region=region,
            dispatch_open=dispatch_open,
            dispatch_due=dispatch_due,
            rostered_trucks=rostered_trucks,
            offer_network=offer_network,
            range_plans=plans,
            safety_stock=self.safety_stock,
            spare_capacity=self.spare_capacity,
        )
