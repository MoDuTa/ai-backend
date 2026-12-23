"""E와 F의 공통 행동 번호, 지점별 마스크와 한 결정 시각의 일괄 추론."""

from collections.abc import Callable, Collection, Sequence
from datetime import date
from enum import StrEnum

import numpy as np

from .contracts import Mileage, PolicyInput, StationAction, TruckIntervention
from .observations import CityObservation, SlotLayout, encode_observation

MILEAGE = tuple(Mileage)
INTERVENTIONS = (TruckIntervention.NONE, TruckIntervention.HALF, TruckIntervention.FULL)


class ActionSpace(StrEnum):
    MILEAGE = "E"
    JOINT = "F"

    @property
    def table(self) -> tuple[StationAction, ...]:
        """복원 시 판본을 대조하는 번호표와 실제 행동 해독 순서를 공유한다."""
        trucks = INTERVENTIONS if self is ActionSpace.JOINT else (None,)
        return tuple(StationAction(m, t) for m in MILEAGE for t in trucks)

    @property
    def width(self) -> int:
        return len(MILEAGE) * (len(INTERVENTIONS) if self is ActionSpace.JOINT else 1)

    def masks(self, city: CityObservation) -> np.ndarray:
        """대여소 순서로 이어 붙인 5N 또는 15N개의 bool. 비활성의 0은 자리표시다."""
        mask = np.repeat(city.active[:, None], self.width, axis=1)
        if self is ActionSpace.JOINT:
            mask[city.at_target] &= np.arange(self.width) % len(INTERVENTIONS) == 0
        if city.max_mileage < 200:
            # 지급 방향만 제한한다. 같은 지급액에 속하는 트럭 선택은 함께 처리한다.
            mask &= np.array([a.mileage.points <= city.max_mileage for a in self.table])
        mask[:, 0] = True
        return mask.ravel()

    def action_id(self, action: StationAction) -> int:
        """E의 배차 위임과 F의 명시적 0%를 서로 다른 계약으로 검사한다."""
        return self.table.index(action)

    def decode(
        self, city: CityObservation, actions: Sequence[int] | np.ndarray
    ) -> dict[str, StationAction]:
        """전체 벡터를 먼저 검사한다. 비활성의 0과 활성의 명시적 미실시를 구분한다."""
        result, _ = self._decode(city, actions, allow_fallback=False)
        return result

    def decode_masked(
        self, city: CityObservation, actions: Sequence[int] | np.ndarray
    ) -> tuple[dict[str, StationAction], int]:
        """환경 검사 등에서 공간 안의 금지 행동만 0으로 대체하고 그 수를 반환한다."""
        return self._decode(city, actions, allow_fallback=True)

    def _decode(
        self,
        city: CityObservation,
        actions: Sequence[int] | np.ndarray,
        *,
        allow_fallback: bool,
    ) -> tuple[dict[str, StationAction], int]:
        if (
            not isinstance(actions, np.ndarray)
            and isinstance(actions, Sequence)
            and any(isinstance(item, (bool, np.bool_)) for item in actions)
        ):
            raise ValueError("bool은 정수 행동 번호로 사용할 수 없습니다.")
        values = np.asarray(actions)
        n = len(city.active)
        if values.shape != (n,) or values.dtype.kind not in "iu":
            raise ValueError(f"{n}개 지점의 정수 행동 벡터가 필요합니다.")
        if np.any(values < 0) or np.any(values >= self.width):
            raise ValueError("행동 번호가 범위를 벗어났습니다.")
        allowed = self.masks(city).reshape(n, self.width)
        blocked = ~allowed[np.arange(n), values]
        count = int(blocked.sum())
        if count:
            if not allow_fallback:
                raise ValueError("선택할 수 없는 행동이 포함되어 있습니다.")
            values = np.where(blocked, 0, values)
        result = {}
        table = self.table
        for i in np.flatnonzero(city.active):
            result[city.layout.station_ids[i]] = table[int(values[i])]
        return result, count


class BatchedPolicy:
    """시각당 관측 한 개를 만들고 지점별 점수 계산만 나눈 뒤 한 번에 배차에 전달한다."""

    def __init__(
        self,
        scorer: Callable[[np.ndarray], np.ndarray],
        *,
        space: ActionSpace = ActionSpace.JOINT,
        layout: SlotLayout | None = None,
        batch_size: int = 512,
        holidays: Collection[date] = (),
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("묶음 크기는 양의 정수여야 합니다.")
        self.scorer = scorer
        self.space = ActionSpace(space)
        self.layout = layout
        self.batch_size = batch_size
        self.holidays = frozenset(holidays)

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        city = encode_observation(
            observation, layout=self.layout, holidays=self.holidays, inference=True
        )
        features = city.joined()
        n = len(city.active)
        allowed = self.space.masks(city).reshape(n, self.space.width)
        values = np.zeros(n, dtype=np.int64)
        indices = np.flatnonzero(city.active)
        for start in range(0, len(indices), self.batch_size):
            rows = indices[start : start + self.batch_size]
            scores = np.asarray(self.scorer(features[rows]))
            if (
                scores.shape != (len(rows), self.space.width)
                or scores.dtype.kind not in "iuf"
                or not np.isfinite(scores).all()
            ):
                raise ValueError("정책 점수의 크기 또는 숫자를 확인하세요.")
            # 동점이면 가장 작은 유효 행동 번호를 고른다.
            values[rows] = np.where(allowed[rows], scores, -np.inf).argmax(axis=1)
        return self.space.decode(city, values)
