"""서울 전역의 마일리지 전용 모델 E와 마일리지·트럭 공동 모델 F."""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date

import numpy as np
import torch
from torch import Tensor, nn

from .city_value import CITY_COLUMNS, CITY_MASKS, CITY_VALID_IF
from .contracts import Mileage, PolicyInput, StationAction
from .contracts.independent import MileageView
from .joint_policy import ActionSpace
from .observations import (
    CENTER_COLUMNS,
    MILEAGE_WIDTHS,
    STATION_COLUMNS,
    TRUCK_WIDTH,
    CityObservation,
    SlotLayout,
    encode_mileage,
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
    city_stats: Tensor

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
            torch.from_numpy(city.joined(active_only=True)).to(device),
            torch.from_numpy(city.center_index[active]).to(
                device=device, dtype=torch.long
            ),
            torch.from_numpy(mask[active]).to(device),
            torch.tensor(city.city_stats, device=device),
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
        if (self.space is ActionSpace.TRUCK) != (state_width == TRUCK_WIDTH):
            raise ValueError("모델 T는 트럭 전용 57열이 필요합니다.")
        if state_width in MILEAGE_WIDTHS and self.space is not ActionSpace.MILEAGE:
            raise ValueError("E0-A 관측은 마일리지 행동만 지원합니다.")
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
        # 도시 통계는 지점 수와 무관하게 시각당 한 번 정규화한다. Actor에는 연결하지 않는다.
        independent = self.width in (*MILEAGE_WIDTHS, TRUCK_WIDTH)
        city_columns = () if independent else CITY_COLUMNS
        city_masks = () if independent else CITY_MASKS
        size = len(city_columns)
        self.register_buffer("city_mean", torch.zeros(size))
        self.register_buffer("city_scale", torch.ones(size))
        self.register_buffer("city_count", torch.zeros(size, dtype=torch.long))
        self.register_buffer(
            "_city_valid_index",
            torch.tensor(
                [
                    CITY_COLUMNS.index(CITY_VALID_IF[name])
                    if name in CITY_VALID_IF
                    else size
                    for name in city_columns
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_city_masks",
            torch.tensor([city_columns.index(c) for c in city_masks], dtype=torch.long),
            persistent=False,
        )
        self.critic = nn.Sequential(
            nn.Linear(self.width + (1 if independent else size + len(city_masks)), 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def normalization_buffers(self) -> dict[str, Tensor]:
        """복원과 반복 측정에 똑같은 지점·도시·보상 통계를 사용한다."""
        return {
            name: getattr(self, name)
            for name in (
                "mean",
                "scale",
                "reward_scale",
                "valid_count",
                "city_mean",
                "city_scale",
                "city_count",
            )
        }

    def check_training_coverage(self, *, tashu=False, stats=None) -> None:
        """캐시 후보는 복사 전에, 저장·추론 모델은 현재 버퍼에서 표본을 검사한다."""
        if stats is None:
            stats = self.normalization_buffers()
        counts = stats["valid_count"].tolist()
        if tashu:
            if self.width not in (24, TRUCK_WIDTH):
                raise ValueError("대전 운영일 통계는 E0-A 24열 또는 T 57열입니다.")
            if (
                not all(torch.isfinite(v).all() for v in stats.values())
                or (stats["valid_count"] < 0).any()
                or (stats["scale"] <= 0).any()
                or stats["reward_scale"] < 1
                or (stats["mean"][self._raw] != 0).any()
                or (stats["scale"][self._raw] != 1).any()
            ):
                raise ValueError("대전 정규화 통계·척도·원값 전달 열을 확인하세요.")
            # 최근 실적이 없는 이웃의 -1은 원값으로 전달하되 통계 표본에서는 제외한다.
            required = 19 if self.width == 24 else self.width
            missing = [
                name
                for name, n in zip(
                    self.columns[:required], counts[:required], strict=True
                )
                if n <= 0
            ]
            if missing:
                raise ValueError(
                    "대전 학습일 필수 통계에 유효 표본이 없습니다: "
                    + ", ".join(missing)
                )
            if max(counts) > counts[0] or (
                self.width == 24
                and (
                    not counts[19] == counts[20] == counts[21]
                    or not counts[22] == counts[23] <= counts[19]
                    or any(counts[i] != counts[i + 1] for i in (4, 6, 8))
                )
            ):
                raise ValueError("대전 학습일 유효 표본 수가 일치하지 않습니다.")
        if self.width == 77:
            missing = [
                name
                for name, count in zip(self.columns, counts, strict=True)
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
        if not rows.allowed.any(dim=1).all():
            raise ValueError("활성 대여소에 허용된 행동이 없습니다.")
        encoded = self.encoder(self.normalize(rows.features))
        # 지점마다 자신의 표현과 소속 센터의 활성 지점 평균을 함께 본다.
        means, _ = self._center_means(encoded, rows.centers)
        context = means[rows.centers]
        logits = self.actor(torch.cat((encoded, context), dim=1))
        if logits.shape != rows.allowed.shape:
            raise ValueError("모델과 행동 마스크의 크기가 다릅니다.")
        return logits.masked_fill(~rows.allowed, -torch.inf).log_softmax(dim=1)

    def batch_log_probs(self, rows: list[ActiveRows]) -> Tensor:
        """같은 미니배치의 시각들을 모으되 센터 문맥은 시각마다 따로 계산한다."""
        features = torch.cat([row.features for row in rows])
        allowed = torch.cat([row.allowed for row in rows])
        n = len(self.layout.center_ids)
        centers = torch.cat([row.centers + i * n for i, row in enumerate(rows)])
        # 센터 집계는 BF16 모드에서도 관측의 FP32 정밀도로 유지한다.
        encoded = self.encoder(self.normalize(features)).to(features.dtype)
        totals = encoded.new_zeros((len(rows) * n, encoded.shape[1])).index_add(
            0, centers, encoded
        )
        counts = torch.bincount(centers, minlength=len(rows) * n)
        context = (totals / counts.clamp_min(1)[:, None])[centers]
        logits = self.actor(torch.cat((encoded, context), dim=1)).float()
        return logits.masked_fill(~allowed, -torch.inf).log_softmax(dim=1)

    def batch_values(self, rows: list[ActiveRows]) -> Tensor:
        """도시 관측을 시각별로 집계하고 가치망은 미니배치 전체에서 한 번 실행한다."""
        counts = [len(row.features) for row in rows]
        features = self.normalize(torch.cat([row.features for row in rows]))
        lengths = torch.tensor(counts, device=features.device)
        times = torch.arange(len(rows), device=features.device).repeat_interleave(
            lengths, output_size=len(features)
        )
        pooled = features.new_zeros((len(rows), self.width)).index_add(
            0, times, features
        )
        pooled = pooled / lengths.clamp_min(1)[:, None]
        if self.width in (*MILEAGE_WIDTHS, TRUCK_WIDTH):
            inputs = torch.cat((pooled, (lengths > 0).to(pooled.dtype)[:, None]), dim=1)
        else:
            inputs = torch.cat(
                (
                    pooled,
                    self._city_value_input(
                        torch.stack([row.city_stats for row in rows])
                    ),
                ),
                dim=1,
            )
        return self.critic(inputs).squeeze(-1).float()

    def city_valid(self, stats: Tensor) -> Tensor:
        # 조건 없는 열은 끝에 붙인 상수 1을 참조한다.
        return (
            torch.cat((stats, torch.ones_like(stats[..., :1])), dim=-1).index_select(
                -1, self._city_valid_index
            )
            > 0
        )

    def value_input(self, rows: ActiveRows) -> Tensor:
        """E와 F 모두 같은 도시 집계와 활성 지점 평균을 사용한다. 강제 선택 행도 포함한다."""
        pooled = (
            self.normalize(rows.features).mean(0)
            if len(rows.features)
            else self.mean.new_zeros(self.width)
        )
        if self.width in (*MILEAGE_WIDTHS, TRUCK_WIDTH):
            return torch.cat((pooled, pooled.new_tensor([bool(len(rows.features))])))
        return torch.cat((pooled, self._city_value_input(rows.city_stats)))

    def _city_value_input(self, stats: Tensor) -> Tensor:
        valid = self.city_valid(stats)
        # 보정 전 연결 시험을 제외하고 학습 때 관측하지 못한 선택 통계는 사용하지 않는다.
        valid = valid & ((self.city_count > 0) | (self.city_count[0] == 0))
        normalized = (stats - self.city_mean) / self.city_scale
        masks = (stats.index_select(-1, self._city_masks) > 0).to(stats.dtype)
        return torch.cat((normalized.masked_fill(~valid, 0.0), masks), dim=-1)

    def value(self, rows: ActiveRows) -> Tensor:
        return self.critic(self.value_input(rows)).squeeze(-1)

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

    def offers(self, view: MileageView) -> dict[str, Mileage]:
        """지급 전용 입력만 읽는다. 비활성은 미지급으로 세지 않는다."""
        if self.width not in MILEAGE_WIDTHS:
            raise ValueError("기존 E를 E0-A로 사용할 수 없습니다.")
        city = encode_mileage(view, self.layout, holidays=self.holidays, inference=True)
        decoded = self.space.decode(city, self.predict(city))
        return {key: action.mileage for key, action in decoded.items()}


class TruckModel(StationPolicy):
    """지점별 개입률만 반환한다. 위임된 지점은 키 자체를 생략한다."""

    space = ActionSpace.TRUCK

    def interventions(self, observation: PolicyInput):
        return {k: a.intervention for k, a in self.decide(observation).items()}


class JointModel(StationPolicy):
    """모델 F는 지급 5종과 트럭 개입률 3종의 조합을 학습한다."""

    space = ActionSpace.JOINT
