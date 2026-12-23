"""P52 도시 가치망 전용 집계. 행동을 고르기 전의 공개 관측만 사용한다."""

import numpy as np

from .contracts import PolicyInput
from .fieldops.shifts import REGIONAL_SHIFTS

# 시각당 한 표본. 분모도 입력에 남기고 같은 분모를 공유하는 열은 확인 비트 하나를 쓴다.
CITY_COLUMNS = (
    "active_count",
    "operating_count",
    "known_count",
    "inventory_coverage",
    "empty_ratio",
    "range_count",
    "range_coverage",
    "shortage",
    "surplus",
    "forecast_count",
    "empty_rental_demand",
    "alternative_checked",
    "no_alternative",
    "alternative_unknown",
    "bounded_centers",
    "center_shortage_std",
    "reported_centers",
    "active_trucks",
    "delivery_known",
    "pending_delivery",
    "pickup_known",
    "pending_pickup",
    "dispatch_open",
    "dispatch_steps_left",
    "episode_steps_left",
)
CITY_VALID_IF = {
    "inventory_coverage": "operating_count",
    "range_coverage": "operating_count",
    "empty_ratio": "known_count",
    "shortage": "range_count",
    "surplus": "range_count",
    "empty_rental_demand": "forecast_count",
    "no_alternative": "alternative_checked",
    "center_shortage_std": "bounded_centers",
    "active_trucks": "reported_centers",
    "pending_delivery": "delivery_known",
    "pending_pickup": "pickup_known",
}
CITY_MASKS = tuple(dict.fromkeys(CITY_VALID_IF.values()))
CITY_TRANSFORMS = tuple(
    "raw" if name == "dispatch_open" else "z" for name in CITY_COLUMNS
)


def city_statistics(
    obs: PolicyInput,
    *,
    active,
    dispatch_open,
    operating,
    reported_centers,
    known,
    empty,
    bounded,
    shortage,
    surplus,
    predicted,
    rentals,
    center_shortage,
    has_alternative,
    alternatives_known,
) -> np.ndarray:
    """물리적 집계에는 작업·예측 누락으로 정책을 보류한 지점도 항목별로 포함한다."""
    n = len(operating)
    stock_count = known.sum()
    range_count = bounded.sum()
    forecast_count = (known * predicted).sum()
    # 대여 가능 이웃 하나만 확인해도 대체 가능하다. 전부 불가일 때만 대체 불가다.
    checked = empty.astype(bool) & (has_alternative | alternatives_known)
    delivery_known = pickup_known = delivery = pickup = 0
    for station in operating:
        if obs.complete_routes or station.pending_delivery is not None:
            delivery_known += 1
            delivery += station.pending_delivery or 0
        if obs.complete_routes or station.pending_pickup is not None:
            pickup_known += 1
            pickup += station.pending_pickup or 0

    at = obs.snapshot.at
    elapsed = at.hour * 6 + at.minute // 10
    schedule = REGIONAL_SHIFTS[obs.region]
    closing = schedule.afternoon.end * 6 if schedule else 144
    trucks = sum(
        c.active_trucks for c in obs.snapshot.centers if c.center_id in reported_centers
    )
    values = np.array(
        (
            active.sum(),
            n,
            stock_count,
            stock_count / max(1, n),
            empty.sum() / max(1, stock_count),
            range_count,
            range_count / max(1, n),
            shortage.sum(),
            surplus.sum(),
            forecast_count,
            (empty * rentals).sum(),
            checked.sum(),
            (checked & ~has_alternative).sum(),
            empty.sum() - checked.sum(),
            len(center_shortage),
            center_shortage.std() if len(center_shortage) else 0,
            len(reported_centers),
            trucks,
            delivery_known,
            delivery,
            pickup_known,
            pickup,
            dispatch_open,
            max(0, closing - elapsed) if dispatch_open else 0,
            144 - elapsed,
        ),
        dtype=np.float32,
    )
    if not np.isfinite(values).all():
        raise ValueError("도시 가치 입력에 유한하지 않은 값이 있습니다.")
    values.setflags(write=False)
    return values
