"""지역별 학습과 비교에서 재사용하는 모의 운영 조건과 보상 가중치."""

from dataclasses import dataclass
from math import isfinite

from .contracts.state import check_lead
from .engine.rewards import REWARD_WEIGHTS


@dataclass(frozen=True)
class Experiment:
    trucks_per_center: int = 1
    speed_kmh: float = 20
    service_seconds: int = 60
    failures: float = REWARD_WEIGHTS["failures"]
    abandonments: float = REWARD_WEIGHTS["abandonments"]
    empty_minutes: float = REWARD_WEIGHTS["empty_minutes"]
    excess_minutes: float = REWARD_WEIGHTS["excess_minutes"]
    handling_minutes: float = REWARD_WEIGHTS["handling_minutes"]
    approved_points: float = REWARD_WEIGHTS["approved_points"]
    distance_km: float = REWARD_WEIGHTS["distance_km"]
    detour_minutes: float = REWARD_WEIGHTS["detour_minutes"]
    lead_minutes: int = 0

    @property
    def weights(self):
        return {key: getattr(self, key) for key in REWARD_WEIGHTS}

    def __post_init__(self):
        check_lead(self.lead_minutes)
        if (
            type(self.trucks_per_center) is not int
            or not 1 <= self.trucks_per_center <= 20
        ):
            raise ValueError("모의 센터별 트럭은 1~20대 사이의 정수로 입력하세요.")
        if type(self.service_seconds) is not int or self.service_seconds < 1:
            raise ValueError("자전거 한 대당 작업 시간은 양의 정수여야 합니다.")
        if (
            type(self.speed_kmh) not in (int, float)
            or not isfinite(self.speed_kmh)
            or self.speed_kmh <= 0
        ):
            raise ValueError("차량 속도는 양수여야 합니다.")
        weights = self.weights.values()
        if any(
            type(v) not in (int, float) or not isfinite(v) or v < 0 for v in weights
        ) or not any(weights):
            raise ValueError(
                "보상 가중치는 0 이상이고 적어도 한 항목은 양수여야 합니다."
            )


DEFAULT_EXPERIMENT = Experiment()
TRUCK_EXPERIMENT = Experiment(lead_minutes=2, approved_points=0)
