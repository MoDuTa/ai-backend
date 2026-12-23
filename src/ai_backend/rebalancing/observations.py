"""서울 공통 정책의 10분 관측. NumPy 변환은 표준 라이브러리 전용 엔진 밖에 둔다."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from math import cos, sin, tau

import numpy as np

from .contracts import NetworkSnapshot, PolicyInput, StationState
from .contracts.state import _identifier

RECENT_COLUMNS = tuple(
    f"recent_{direction}_{minutes}m"
    for minutes in (10, 30, 60)
    for direction in ("rentals", "returns")
)
STATION_COLUMNS = (
    "operating",
    "capacity",
    "inventory_ratio",
    "minimum_ratio",
    "target_ratio",
    "maximum_ratio",
    "rentals_30m_ratio",
    "returns_30m_ratio",
    "rentals_60m_ratio",
    "returns_60m_ratio",
    "inventory_30m_ratio",
    "inventory_60m_ratio",
    *RECENT_COLUMNS,
    "pending_delivery",
    "pending_pickup",
    "in_progress",
    "arrival_protected",
    "eta_minutes",
    "eta_known",
    "neighbor_inventory_ratio",
    "neighbor_inventory_30m_ratio",
    *(f"{name}_valid" for name in RECENT_COLUMNS),
)
RECENT_VALUES = slice(
    STATION_COLUMNS.index(RECENT_COLUMNS[0]),
    STATION_COLUMNS.index(RECENT_COLUMNS[-1]) + 1,
)
RECENT_VALID = slice(len(STATION_COLUMNS) - len(RECENT_COLUMNS), len(STATION_COLUMNS))
CENTER_COLUMNS = (
    "time_sin",
    "time_cos",
    "weekend",
    "holiday",
    "day_remaining",
    "plan_elapsed",
    "active_trucks",
    "normal_load",
    "damaged_load",
    "free_slots",
    "budget_remaining",
    "budget_known",
)


@dataclass(frozen=True, slots=True)
class SlotLayout:
    """공유 가중치의 출력 위치를 고정한다. ID 자체는 학습 열에 넣지 않는다."""

    station_ids: tuple[str, ...]
    center_ids: tuple[str, ...]

    def __post_init__(self):
        for name in ("station_ids", "center_ids"):
            ids = tuple(getattr(self, name))
            for key in ids:
                _identifier(key)
            if len(set(ids)) != len(ids):
                raise ValueError(f"중복 슬롯: {name}")
            object.__setattr__(self, name, ids)

    @classmethod
    def union(cls, snapshots: Iterable[NetworkSnapshot]) -> "SlotLayout":
        stations, centers = set(), set()
        for snapshot in snapshots:
            stations.update(snapshot.by_station)
            centers.update(c.center_id for c in snapshot.centers)
        return cls(tuple(sorted(stations)), tuple(sorted(centers)))


@dataclass(frozen=True, slots=True, eq=False)
class CityObservation:
    at: datetime
    layout: SlotLayout
    stations: np.ndarray
    centers: np.ndarray
    center_index: np.ndarray
    active: np.ndarray
    at_target: np.ndarray
    # 고정 슬롯의 결측과 실제 0대를 구분한다. 비활성 행은 배차에도 전달하지 않는다.
    inactive_reason: tuple[str | None, ...]
    max_mileage: int = 200

    @property
    def mileage_available(self) -> bool:
        return self.max_mileage > 0

    def joined(self) -> np.ndarray:
        """센터가 없는 -1 인덱스로 마지막 센터를 잘못 읽지 않는다."""
        rows = np.zeros(
            (len(self.stations), len(STATION_COLUMNS) + len(CENTER_COLUMNS)),
            dtype=np.float32,
        )
        rows[:, : len(STATION_COLUMNS)] = self.stations
        rows[self.active, len(STATION_COLUMNS) :] = self.centers[
            self.center_index[self.active]
        ]
        return rows


def _neighbor_ratios(station: StationState, obs: PolicyInput) -> tuple[float, float]:
    # 서울 입력 어댑터가 거리·ID 순으로 확정한 이웃이다. 센터나 추론 묶음으로 자르지 않는다.
    now, future = [], []
    for key in station.neighbor_ids:
        other = obs.snapshot.by_station[key]
        if not other.operating or not other.capacity or other.inventory is None:
            continue
        now.append(other.inventory / other.capacity)
        if key in obs.projections:
            future.append(obs.projections[key].after_30m / other.capacity)
        if len(now) == 3:
            break
    assert station.inventory is not None
    return (
        sum(now) / len(now) if now else station.inventory / station.capacity,
        sum(future) / len(future)
        if future
        else obs.projections[station.station_no].after_30m / station.capacity,
    )


def _station_row(station: StationState, obs: PolicyInput) -> tuple:
    key = station.station_no
    k = station.capacity
    bounds = obs.ranges[key]
    forecast = obs.forecasts[key]
    first, second = forecast.first_30m, forecast.next_30m
    projection = obs.projections[key]
    eta = station.next_eta
    recent = station.recent_counts
    assert station.inventory is not None
    return (
        1,
        k,
        station.inventory / k,
        bounds.minimum / k,
        bounds.target / k,
        bounds.maximum / k,
        first.rentals / k,
        first.returns / k,
        (first.rentals + second.rentals) / k,
        (first.returns + second.returns) / k,
        projection.after_30m / k,
        projection.after_60m / k,
        *(0 if value is None else value for value in recent),
        station.pending_delivery or 0,
        station.pending_pickup or 0,
        station.in_progress,
        station.arrival_protected,
        max(0, (eta - obs.snapshot.at).total_seconds() / 60) if eta else 0,
        eta is not None,
        *_neighbor_ratios(station, obs),
        *(value is not None for value in recent),
    )


def center_features(center):
    return (
        center.active_trucks,
        center.bikes_on_trucks,
        center.damaged_on_trucks,
        center.free_slots,
    )


def inactive_reason(
    station: StationState, obs: PolicyInput, ready: set[str]
) -> str | None:
    """학습과 API에 공통으로 적용할 지점별 공동 정책 제외 사유."""
    key = station.station_no
    if not station.operating:
        return "closed"
    if not station.capacity:
        raise ValueError(f"{key}의 관측 수용량은 양수여야 합니다.")
    if station.inventory is None:
        return "missing_inventory"
    if station.center_id not in ready:
        return "missing_center"
    if key not in obs.forecasts or key not in obs.projections:
        return "missing_forecast"
    if key not in obs.ranges:
        return "missing_range"
    if not obs.complete_routes and (
        station.pending_delivery is None or station.pending_pickup is None
    ):
        return "missing_work"
    return None


def encode_observation(
    observation: PolicyInput,
    *,
    layout: SlotLayout | None = None,
    inference: bool = False,
    holidays: Collection[date] = (),
) -> CityObservation:
    """모든 지점은 한 스냅샷을 사용한다. 학습 묶음에서는 날짜 합집합을 layout으로 넘긴다."""
    snapshot = observation.snapshot
    at = snapshot.at
    layout = layout or SlotLayout.union([snapshot])
    index = {key: i for i, key in enumerate(layout.center_ids)}
    # 추론은 학습 슬롯만 순회해 신규 대여소에는 행동을 내지 않는다.
    # 전체 스냅샷은 그대로 두어 이용 실적과 기본 FieldOps 배차에 같은 지점을 포함한다.
    if (not inference and snapshot.by_station.keys() - set(layout.station_ids)) or any(
        c.center_id not in index for c in snapshot.centers
    ):
        raise ValueError(
            "등록되지 않은 신규 지점 또는 센터가 있습니다. 슬롯 합집합을 갱신하세요."
        )

    minutes = at.hour * 60 + at.minute
    angle = tau * minutes / 1440
    time = (
        sin(angle),
        cos(angle),
        at.weekday() >= 5,
        at.date() in holidays,
        1 - minutes / 1440,
        (minutes % 120) / 120,
    )
    centers = np.zeros((len(index), len(CENTER_COLUMNS)), dtype=np.float32)
    budget = observation.budget
    ready = set()
    for center in snapshot.centers:
        trucks = center_features(center)
        if None in trucks:
            continue
        # 모든 센터가 같은 잔여율을 본다. 미제공(0, 0)과 소진(0, 1)을 구분한다.
        centers[index[center.center_id]] = (
            *time,
            *trucks,
            budget.fraction if budget else 0,
            budget is not None,
        )
        ready.add(center.center_id)

    n = len(layout.station_ids)
    stations = np.zeros((n, len(STATION_COLUMNS)), dtype=np.float32)
    center_index = np.full(n, -1, dtype=np.int32)
    active = np.zeros(n, dtype=np.bool_)
    at_target = np.zeros(n, dtype=np.bool_)
    reasons = []
    for i, key in enumerate(layout.station_ids):
        station = snapshot.by_station.get(key)
        if station is None:
            reasons.append("absent")
            continue
        center_index[i] = index.get(station.center_id, -1)
        reason = inactive_reason(station, observation, ready)
        reasons.append(reason)
        if reason is None:
            stations[i] = _station_row(station, observation)
            active[i] = True
            at_target[i] = station.inventory == observation.ranges[key].target
    if not np.isfinite(stations).all() or not np.isfinite(centers).all():
        raise ValueError("관측에 유한하지 않은 값이 있습니다.")
    for array in (stations, centers, center_index, active, at_target):
        array.setflags(write=False)
    return CityObservation(
        at,
        layout,
        stations,
        centers,
        center_index,
        active,
        at_target,
        tuple(reasons),
        max_mileage=budget.max_offer if budget is not None else 200,
    )
