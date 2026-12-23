"""서울 전역의 마일리지 전용 모델 E와 마일리지·트럭 공동 모델 F."""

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
    state_schema,
)

WIDTH = len(STATION_COLUMNS) + len(CENTER_COLUMNS)


@dataclass(frozen=True)
class ActiveRows:
    """한 결정 시각의 유효 행만 보관한다. 다른 시각과 센터 평균을 섞지 않는다."""

    features: Tensor
    centers: Tensor
    allowed: Tensor

    @classmethod
    def from_city(
        cls,
        city: CityObservation,
        space: ActionSpace = ActionSpace.MILEAGE,
        *,
        device: torch.device | str = "cpu",
    ) -> "ActiveRows":
        active = city.active
        mask = space.masks(city).reshape(-1, space.width)
        return cls(
            torch.from_numpy(city.joined()[active]).to(device),
            torch.from_numpy(city.center_index[active]).to(
                device=device, dtype=torch.long
            ),
            torch.from_numpy(mask[active]).to(device),
        )


class StationPolicy(nn.Module):
    """지점별 공유 정책망과 서울 전체 할인 보상을 추정하는 가치망."""

    space: ActionSpace

    def __init__(
        self,
        layout: SlotLayout,
        holidays: Collection[date] = (),
        *,
        state_width: int = WIDTH,
    ):
        super().__init__()
        self.layout = layout
        self.width = state_width
        self.columns, self.transforms, validity = state_schema(state_width)
        self.holidays = frozenset(holidays)
        # 학습일에서 얻은 통계를 추론 때도 같은 가중치와 함께 사용한다.
        self.register_buffer("mean", torch.zeros(self.width))
        self.register_buffer("scale", torch.ones(self.width))
        self.register_buffer("reward_scale", torch.ones(()))
        self.register_buffer("valid_count", torch.zeros(self.width, dtype=torch.long))
        # 열 계약에서 다시 만드는 색인이다. 체크포인트의 가중치로 덮어쓰지 않는다.
        self.register_buffer(
            "_valid_index",
            torch.tensor([self.columns.index(c) for c in validity]),
            persistent=False,
        )
        self.register_buffer(
            "_log",
            torch.tensor([t == "log1p_z" for t in self.transforms]),
            persistent=False,
        )
        self.register_buffer(
            "_raw",
            torch.tensor([t == "raw" for t in self.transforms]),
            persistent=False,
        )
        self.encoder = nn.Sequential(nn.Linear(self.width, 128), nn.Tanh())
        self.actor = nn.Sequential(
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, self.space.width)
        )
        self.critic = nn.Sequential(
            nn.Linear(self.width, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def check_training_coverage(self) -> None:
        """학습 표본이 없는 열을 임의 통계로 본 실험에 배포하지 않는다."""
        if self.width == 77:
            missing = [
                name
                for name, count in zip(
                    self.columns, self.valid_count.tolist(), strict=True
                )
                if not count
            ]
            if missing:
                raise ValueError(
                    "77열 본 학습에서 유효 표본이 없는 열입니다. 입력 보완 또는 새 관측 판본이 필요합니다: "
                    + ", ".join(missing)
                )

    def active_rows(self, city: CityObservation) -> ActiveRows:
        if city.width != self.width:
            raise ValueError("관측 열과 정책 입력 판본이 다릅니다.")
        return ActiveRows.from_city(city, self.space, device=self.mean.device)

    def transform(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """통계 산출과 추론에서 같은 열 순서로 Q 변환 및 유효성 판정을 수행한다."""
        valid = features.index_select(-1, self._valid_index).bool()
        # 부호가 있는 순재고에는 log1p를 적용하지 않는다.
        quantities = torch.where(self._log, features, 0.0)
        return torch.where(self._log, quantities.log1p(), features), valid

    def normalize(self, features: Tensor) -> Tensor:
        values, valid = self.transform(features)
        normalized = torch.where(self._raw, values, (values - self.mean) / self.scale)
        return normalized.masked_fill(~valid, 0.0)

    def _center_means(self, encoded: Tensor, centers: Tensor) -> tuple[Tensor, Tensor]:
        count = len(self.layout.center_ids)
        sums = encoded.new_zeros((count, encoded.shape[1])).index_add(
            0, centers, encoded
        )
        sizes = torch.bincount(centers, minlength=count)
        return sums / sizes.clamp_min(1)[:, None], sizes > 0

    def log_probs(self, rows: ActiveRows) -> Tensor:
        encoded = self.encoder(self.normalize(rows.features))
        # 지점마다 자신의 표현과 소속 센터의 활성 지점 평균을 함께 본다.
        means, _ = self._center_means(encoded, rows.centers)
        context = means[rows.centers]
        logits = self.actor(torch.cat((encoded, context), dim=1))
        if logits.shape != rows.allowed.shape:
            raise ValueError("모델과 행동 마스크의 크기가 다릅니다.")
        return logits.masked_fill(~rows.allowed, -torch.inf).log_softmax(dim=1)

    def value(self, features: Tensor, centers: Tensor | None = None) -> Tensor:
        # 결측 행을 평균에 넣으면 같은 도시 상태도 패딩 수에 따라 값이 달라진다.
        pooled = (
            self.normalize(features).mean(0)
            if len(features)
            else self.mean.new_zeros(self.width)
        )
        return self.critic(pooled).squeeze(-1)

    @torch.no_grad()
    def predict(self, city: CityObservation) -> np.ndarray:
        if city.width != self.width:
            raise ValueError("관측 열과 정책 입력 판본이 다릅니다.")
        if city.layout != self.layout:
            raise ValueError("모델의 대여소·센터 슬롯이 다릅니다.")
        actions = np.zeros(len(city.active), dtype=np.int64)
        if city.active.any():
            scores = self.log_probs(self.active_rows(city))
            if not torch.isfinite(scores.max(dim=1).values).all():
                raise FloatingPointError("모델의 행동 점수가 유한하지 않습니다.")
            actions[city.active] = scores.argmax(dim=1).cpu().numpy()
        return actions

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        """표본 추출 없이 학습과 동일한 행동 제한으로 지점별 결정을 확정한다."""
        city = encode_observation(
            observation,
            layout=self.layout,
            holidays=self.holidays,
            inference=True,
            state_width=self.width,
        )
        return self.space.decode(city, self.predict(city))


class MileageModel(StationPolicy):
    """모델 E는 트럭 개입률을 지정하지 않고 규칙 배차에 위임한다."""

    space = ActionSpace.MILEAGE


class JointModel(StationPolicy):
    """모델 F는 지급 5종과 트럭 개입률 3종의 조합을 학습한다."""

    space = ActionSpace.JOINT

    def value(self, features: Tensor, centers: Tensor | None = None) -> Tensor:
        # 센터별 평균 관측에 같은 가치망을 적용한다. 활성 지점이 없는 센터는 제외한다.
        if not len(features):
            return super().value(features, centers)
        if centers is None:
            raise ValueError("모델 F는 담당 센터 인덱스가 필요합니다.")
        means, present = self._center_means(self.normalize(features), centers)
        return self.critic(means[present]).mean()
