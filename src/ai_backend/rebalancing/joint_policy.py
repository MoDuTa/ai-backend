"""E와 F의 공통 행동 번호, 지점별 마스크와 한 결정 시각의 일괄 추론."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np

from .contracts import (
    Mileage,
    PolicyInput,
    StationAction,
    TruckIntervention,
)
from .contracts.independent import HistoricalMileageView, MileageView, SeparateDecision
from .observations import (
    TRUCK_COLUMNS,
    TRUCK_WIDTH,
    CityObservation,
    SlotLayout,
    encode_observation,
)

MILEAGE = tuple(Mileage)
INTERVENTIONS = (TruckIntervention.NONE, TruckIntervention.HALF, TruckIntervention.FULL)


class ActionSpace(StrEnum):
    MILEAGE = "E"
    JOINT = "F"
    TRUCK = "T"

    @property
    def table(self) -> tuple[StationAction, ...]:
        """복원 시 판본을 대조하는 번호표와 실제 행동 해독 순서를 공유한다."""
        if self is ActionSpace.TRUCK:
            return tuple(StationAction(Mileage.NONE, t) for t in INTERVENTIONS)
        trucks = INTERVENTIONS if self is ActionSpace.JOINT else (None,)
        return tuple(StationAction(m, t) for m in MILEAGE for t in trucks)

    @property
    def width(self) -> int:
        if self is ActionSpace.TRUCK:
            return len(INTERVENTIONS)
        return len(MILEAGE) * (len(INTERVENTIONS) if self is ActionSpace.JOINT else 1)

    def masks(self, city: CityObservation) -> np.ndarray:
        """대여소 순서로 펼친 허용 행동. 비활성·규칙 위임의 0은 자리표시다."""
        mask = np.repeat(city.active[:, None], self.width, axis=1)
        if self is ActionSpace.MILEAGE and not city.allow_rental:
            for i, offer in enumerate(MILEAGE):
                if offer.rental_points:
                    mask[:, i] = False
        if self is ActionSpace.TRUCK:
            if city.truck_delegate is None:
                raise ValueError("T 전용 관측이 필요합니다.")
            mask[city.truck_delegate | city.at_target] = False
            # 1대 차이에서는 50%도 올림하면 100%와 같아 중복 선택을 막는다.
            gap = (
                city.stations[:, TRUCK_COLUMNS.index("inventory")]
                - city.stations[:, TRUCK_COLUMNS.index("target_inventory")]
            )
            duplicate = city.truck_half_duplicate
            mask[np.abs(gap) == 1 if duplicate is None else duplicate, 1] = False
        if self is ActionSpace.JOINT:
            # 근무 외에는 트럭 개입 0%만 허용한다. 지급 다섯 단계는 유지한다.
            restricted = city.at_target if city.truck_operating else city.active
            mask[restricted] &= np.arange(self.width) % len(INTERVENTIONS) == 0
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
            if self is ActionSpace.TRUCK and city.truck_delegate[i]:
                continue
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
            observation,
            layout=self.layout,
            holidays=self.holidays,
            inference=True,
            state_width=TRUCK_WIDTH if self.space is ActionSpace.TRUCK else 56,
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


@dataclass(frozen=True, slots=True)
class IndependentPolicy:
    """같은 마감의 두 입력을 먼저 확정한다. 한쪽 출력은 다른 쪽에 전달하지 않는다.

    기본 배차는 개입률을 생략해 FieldOps에 위임한다. 학습·검증에서는 오류를
    숨기지 않고, 서비스에서만 명시적으로 부분 결과를 허용한다.
    """

    mileage: Callable[[MileageView], Mapping[str, Mileage]]
    truck: Callable[[PolicyInput], Mapping[str, TruckIntervention]] | None = None
    allow_partial: bool = False
    truck_first: bool = False
    historical_mileage: bool = False

    @classmethod
    def from_model(cls, model, truck=None, **kwargs):
        from .observations import HISTORY_WIDTH

        return cls(
            model.offers,
            truck,
            historical_mileage=model.width == HISTORY_WIDTH,
            **kwargs,
        )

    def evaluate(self, state: PolicyInput) -> SeparateDecision:
        view_type = HistoricalMileageView if self.historical_mileage else MileageView
        view = view_type.from_input(state)
        valid = {
            s.station_no
            for s in view.stations
            if s.operating and s.inventory is not None and s.capacity > 0
        }

        def run(fn, arg, kind):
            try:
                values = dict(fn(arg))
                if not values.keys() <= valid or not all(
                    isinstance(value, kind) for value in values.values()
                ):
                    raise ValueError(
                        "독립 정책의 지점 또는 행동 유형이 잘못되었습니다."
                    )
                return values, None
            except Exception as exc:
                if not self.allow_partial:
                    raise
                return {}, type(exc).__name__

        def offers():
            values, error = run(self.mileage, view, Mileage)
            if view.tashu_operating:
                from .engine.operating import rental_allowed

                if not rental_allowed(view.at) and any(
                    v.rental_points for v in values.values()
                ):
                    if not self.allow_partial:
                        raise ValueError("대여 중지 시간에 금지된 지급 행동입니다.")
                    return {}, "ValueError"
            return values, error

        def dispatch():
            if self.truck is None or not state.allow_truck_call:
                return {}, None
            return run(self.truck, state.truck_input(), TruckIntervention)

        if self.truck_first:
            interventions, truck_error = dispatch()
            proposals, offer_error = offers()
        else:
            proposals, offer_error = offers()
            interventions, truck_error = dispatch()
        return SeparateDecision(proposals, interventions, offer_error, truck_error)
