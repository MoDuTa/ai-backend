"""지역 공통 기준 정책. 두 정책 모두 트럭 개입률은 FieldOps 규칙에 맡긴다."""

from collections import Counter
from datetime import timedelta
from enum import StrEnum

from .contracts import Mileage, PolicyInput, StationAction
from .engine.inventory import net_changes, stock_limits


class NoMileage:
    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        return {
            s.station_no: StationAction(Mileage.NONE)
            for s in observation.snapshot.stations
            if s.operating and s.inventory is not None and s.capacity > 0
        }


class RiskRule(StrEnum):
    SAFETY = "safety"
    REMAINING = "remaining"
    REMAINING_OR_SAFETY = "remaining_or_safety"


def remaining_limits(observation: PolicyInput, key: str) -> tuple[int, int] | None:
    """B안. 30분 이후부터 기존 계획 만료까지 정확히 분리되는 구간만 사용한다."""
    plan = observation.range_plans.get(key)
    forecast = observation.forecasts.get(key)
    if plan is None or plan.expires_at is None or forecast is None:
        return None
    left = plan.expires_at - observation.snapshot.at
    if left == timedelta(minutes=60):
        tail = None
    elif left == timedelta(minutes=120) and forecast.last_60m is not None:
        tail = forecast.last_60m
    else:
        # 08:10의 10:00 만료처럼 구간을 잘라야 하거나 30분 뒤 이미 만료한다.
        return None
    lower, upper = stock_limits(
        observation.snapshot.by_station[key].capacity,
        observation.safety_stock,
        observation.spare_capacity,
        net_changes(forecast.next_30m, tail),
    )
    return (lower, upper) if lower <= upper else None


def rule_offer(
    stock: float, lower: int, upper: int, capacity: int, max_offer: int
) -> Mileage:
    """P11 초기 심각도 기준. 30분 순재고 0대와 거치대 수를 양쪽 경계로 둔다."""
    if max_offer < 100:
        return Mileage.NONE
    if stock <= 0:
        return Mileage.RETURN_200 if max_offer >= 200 else Mileage.RETURN_100
    if stock >= capacity:
        return Mileage.RENTAL_200 if max_offer >= 200 else Mileage.RENTAL_100
    if stock < lower:
        return Mileage.RETURN_100
    if stock > upper:
        return Mileage.RENTAL_100
    return Mileage.NONE


class ForecastMileage:
    """현재 기준은 적용 가능 여부에만 쓰고 30분 뒤 위험을 독립적으로 판정한다."""

    def __init__(
        self, rule: RiskRule = RiskRule.SAFETY, *, audit: Counter[str] | None = None
    ):
        self.rule = RiskRule(rule)
        self.audit = audit

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        actions = {}
        max_offer = (
            observation.budget.max_offer if observation.budget is not None else 200
        )
        for station in observation.snapshot.stations:
            key = station.station_no
            projection = observation.projections.get(key)
            if (
                not station.operating
                or station.inventory is None
                or not station.capacity
            ):
                if self.audit is not None:
                    self.audit["unavailable_station"] += 1
                continue
            if key not in observation.ranges or projection is None:
                if self.audit is not None:
                    self.audit[
                        "missing_range"
                        if key not in observation.ranges
                        else "missing_projection"
                    ] += 1
                continue
            if self.audit is not None:
                self.audit["eligible"] += 1
            limits = None
            if self.rule != RiskRule.SAFETY:
                limits = remaining_limits(observation, key)
                if self.audit is not None and limits is None:
                    self.audit[
                        "deferred" if self.rule == RiskRule.REMAINING else "fallback"
                    ] += 1
                if limits is None and self.rule == RiskRule.REMAINING:
                    continue
            # A안의 경계에는 예측 수요를 다시 넣지 않는다.
            lower, upper = limits or (
                observation.safety_stock,
                station.capacity - observation.spare_capacity,
            )
            mileage = rule_offer(
                projection.after_30m, lower, upper, station.capacity, max_offer
            )
            actions[key] = StationAction(mileage)
            if self.audit is not None:
                self.audit[mileage.value] += 1
        return actions
