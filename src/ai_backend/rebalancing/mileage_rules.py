"""서울 학습일 비교 및 T 학습 상대 규칙. 기존 C와 운영 정책 등록표는 바꾸지 않는다."""

from functools import lru_cache
from math import ceil, erfc, exp, sqrt

import numpy as np

from .contracts import Demand, Mileage, PolicyInput, StationAction
from .engine.events import EventKind
from .policies import ForecastMileage
from .resource_scenario import ResourceScenario

RULES = ("C1", "C2", "C3")
VERSION = "seoul-mileage-rules-v1"
COST_PER_POINT = 0.0002
EXCESS_WEIGHT = 0.5
DETOUR_M = 100


def ratio_offer(stock: float, capacity: int) -> Mileage:
    """30분 후 순재고에 적용한다. 거치대 수가 반납 상한은 아니다."""
    if stock <= 0:
        return Mileage.RETURN_200
    if stock <= 0.3 * capacity:
        return Mileage.RETURN_100
    if stock >= 4 * capacity:
        return Mileage.RENTAL_200
    if stock >= 2 * capacity:
        return Mileage.RENTAL_100
    return Mileage.NONE


@lru_cache(maxsize=2048)
def _poisson(mean):
    # 작은 수요에서는 정규 근사가 부정확하다. 0부터 충분히 먼 꼬리까지 계산한다.
    stop = ceil(mean + 12 * sqrt(mean) + 16)
    mass = [exp(-mean)]
    for n in range(1, stop + 1):
        mass.append(mass[-1] * mean / n)
    return np.array(mass) / sum(mass)


@lru_cache(maxsize=4096)
def _net_cdf(rentals, returns):
    outgoing = _poisson(rentals)
    # 합성곱의 첫 칸은 반납 0건, 대여 최대 건수다.
    return len(outgoing) - 1, np.convolve(_poisson(returns), outgoing[::-1]).cumsum()


def marginal_gains(stock: int, capacity: int, demand: Demand) -> tuple[float, float]:
    """30분 말 부족·과잉 손실의 1대 차분. 반환 순서는 대여 유도, 반납 유도."""
    r, b = demand.rentals, demand.returns

    def cdf(x):
        if max(r, b) > 500:
            # 매우 큰 평균은 0부터의 재귀 대신 연속성 보정 정규 근사를 쓴다.
            return 0.5 * erfc((stock + b - r - x - 0.5) / sqrt(2 * (r + b)))
        offset, values = _net_cdf(r, b)
        i = x - stock + offset
        if i < 0:
            return 0.0
        return 1.0 if i >= len(values) else min(1.0, float(values[i]))

    high = 2 * capacity
    rental = EXCESS_WEIGHT * (1 - cdf(high - 1)) - cdf(0)
    returning = cdf(-1) - EXCESS_WEIGHT * (1 - cdf(high - 2))
    return rental, returning


class SeoulRule:
    """세 규칙이 같은 대여소와 입력 마감을 사용하도록 C1의 적용 검사를 공유한다."""

    def __init__(self, name: str):
        if name not in RULES:
            raise ValueError("서울 비교 규칙은 C1·C2·C3입니다.")
        self.name = name
        self.baseline = ForecastMileage()
        # 수락 확률만 조회한다. 실제 이동과 지급은 공통 시뮬레이터가 결정한다.
        response = ResourceScenario("seoul").response(42)
        self.proposals = [
            (
                action,
                direction,
                points,
                response.awareness_rate * response.probability(points, DETOUR_M, kind),
            )
            for points, rental, returning in (
                (100, Mileage.RENTAL_100, Mileage.RETURN_100),
                (200, Mileage.RENTAL_200, Mileage.RETURN_200),
            )
            for direction, kind, action in (
                (0, EventKind.RENTAL, rental),
                (1, EventKind.RETURN, returning),
            )
        ]

    def marginal_offer(self, stock, capacity, demand):
        gains = marginal_gains(stock, capacity, demand)
        best, offer = 0.0, Mileage.NONE
        for action, direction, points, probability in self.proposals:
            if direction == 0 and not stock:
                continue
            score = probability * (gains[direction] - COST_PER_POINT * points)
            if score > best:
                best, offer = score, action
        return offer

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        if observation.region != "seoul":
            raise ValueError("서울 전용 마일리지 규칙입니다.")
        eligible = self.baseline.decide(observation)
        if self.name == "C1":
            return eligible
        result = {}
        for key in eligible:
            station = observation.snapshot.by_station[key]
            if self.name == "C2":
                offer = ratio_offer(
                    observation.projections[key].after_30m, station.capacity
                )
            else:
                forecast = observation.forecasts.get(key)
                if forecast is None:
                    continue
                offer = self.marginal_offer(
                    station.inventory, station.capacity, forecast.first_30m
                )
            result[key] = StationAction(offer)
        return result
