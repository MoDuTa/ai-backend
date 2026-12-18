"""모델 E. 한 시각에 모든 대여소의 지급 방향을 고르고 차량은 규칙 배차에 맡긴다."""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date

import numpy as np
import torch
from torch import Tensor, nn

from .contracts import PolicyInput, StationAction
from .joint_policy import ActionSpace
from .observations import (
    CENTER_COLUMNS,
    STATION_COLUMNS,
    CityObservation,
    SlotLayout,
    encode_observation,
)

WIDTH = len(STATION_COLUMNS) + len(CENTER_COLUMNS)
SPACE = ActionSpace.MILEAGE


@dataclass(frozen=True)
class ActiveRows:
    """한 결정 시각의 유효 행만 보관한다. 다른 시각과 센터 평균을 섞지 않는다."""

    features: Tensor
    centers: Tensor
    allowed: Tensor

    @classmethod
    def from_city(cls, city: CityObservation) -> "ActiveRows":
        active = city.active
        mask = SPACE.masks(city).reshape(-1, SPACE.width)
        return cls(
            torch.from_numpy(city.joined()[active]),
            torch.from_numpy(city.center_index[active]).long(),
            torch.from_numpy(mask[active]),
        )


class MileageModel(nn.Module):
    """지점별 공유 정책망과 서울 전체 할인 보상을 추정하는 가치망."""

    def __init__(self, layout: SlotLayout, holidays: Collection[date] = ()):
        super().__init__()
        self.layout = layout
        self.holidays = frozenset(holidays)
        # 학습일에서 얻은 통계를 추론 때도 같은 가중치와 함께 사용한다.
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.register_buffer("reward_scale", torch.ones(()))
        self.encoder = nn.Sequential(nn.Linear(WIDTH, 128), nn.Tanh())
        self.actor = nn.Sequential(
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, SPACE.width)
        )
        self.critic = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def normalize(self, features: Tensor) -> Tensor:
        return ((features - self.mean) / self.scale).clamp(-10, 10)

    def log_probs(self, rows: ActiveRows) -> Tensor:
        encoded = self.encoder(self.normalize(rows.features))
        # 지점마다 자신의 표현과 소속 센터의 활성 지점 평균을 함께 본다.
        count = len(self.layout.center_ids)
        sums = encoded.new_zeros((count, encoded.shape[1])).index_add(
            0, rows.centers, encoded
        )
        sizes = torch.bincount(rows.centers, minlength=count).clamp_min(1)
        context = (sums / sizes[:, None])[rows.centers]
        logits = self.actor(torch.cat((encoded, context), dim=1))
        return logits.masked_fill(~rows.allowed, -torch.inf).log_softmax(dim=1)

    def value(self, features: Tensor) -> Tensor:
        # 결측 행을 평균에 넣으면 같은 도시 상태도 패딩 수에 따라 값이 달라진다.
        pooled = (
            self.normalize(features).mean(0)
            if len(features)
            else self.mean.new_zeros(WIDTH)
        )
        return self.critic(pooled).squeeze(-1)

    @torch.no_grad()
    def predict(self, city: CityObservation) -> np.ndarray:
        if city.layout != self.layout:
            raise ValueError("모델 E의 대여소·센터 슬롯이 다릅니다.")
        actions = np.zeros(len(city.active), dtype=np.int64)
        if city.active.any():
            scores = self.log_probs(ActiveRows.from_city(city))
            if not torch.isfinite(scores.max(dim=1).values).all():
                raise FloatingPointError("모델 E의 행동 점수가 유한하지 않습니다.")
            actions[city.active] = scores.argmax(dim=1).numpy()
        return actions

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        """공통 엔진의 MileagePolicy 규약. intervention=None으로 규칙 배차를 유지한다."""
        city = encode_observation(
            observation, layout=self.layout, holidays=self.holidays
        )
        return SPACE.decode(city, self.predict(city))
