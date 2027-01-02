"""서울 공통 정책의 10분 관측. NumPy 변환은 표준 라이브러리 전용 엔진 밖에 둔다."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cache
from math import cos, sin, tau

import numpy as np

from .contracts import NetworkSnapshot, PolicyInput, StationState
from .contracts.independent import HistoricalMileageView, MileageStation, MileageView
from .contracts.state import _identifier
from .engine.operating import rental_allowed
from .fieldops.shifts import EMERGENCY_PERCENT, REGIONAL_SHIFTS
from .neighborhood import aggregate, valid_range

RECENT_COLUMNS = tuple(
    f"recent_{direction}_{minutes}m"
    for minutes in (10, 30, 60)
    for direction in ("rentals", "returns")
)
# state.md의 연결 검증 순서. 최근 실적은 진단 배열로 보존하고 56열에는 합치지 않는다.
STATION_COLUMNS = (
    "policy_supported",
    "forecast_supported",
    "inventory",
    "capacity",
    "inventory_ratio",
    "is_operating",
    "inventory_known",
    "is_empty",
    "is_emergency_overflow",
    "min_inventory",
    "target_inventory",
    "max_inventory",
    "min_gap",
    "target_gap",
    "max_gap",
    "below_min",
    "within_range",
    "above_max",
    "imbalance_flag",
    "range_valid",
    "predicted_rental_0_30",
    "predicted_return_0_30",
    "predicted_rental_30_60",
    "predicted_return_30_60",
    "predicted_rental_60_120",
    "predicted_return_60_120",
    "expected_inventory_30",
    "expected_inventory_60",
    "expected_inventory_120",
    "future_shortage_risk",
    "future_surplus_risk",
    "forecast_valid_30",
    "forecast_valid_60",
    "forecast_valid_120",
    "forecast_age_120",
    "remaining_validity_120",
    "pending_delivery",
    "pending_pickup",
    "in_progress",
    "arrival_protected",
    "eta_minutes",
    "eta_known",
    "has_pending_task",
)
CENTER_COLUMNS = (
    "active_trucks",
    "normal_load_ratio",
    "damaged_load_ratio",
    "free_capacity_ratio",
    "operations_available",
    "operation_age",
    "load_ratio_valid",
    "hour_sin",
    "hour_cos",
    "weekday",
    "is_weekend",
    "is_holiday",
    "time_to_full_plan",
)
COLUMNS = STATION_COLUMNS + CENTER_COLUMNS
TRUCK_COLUMNS = (*COLUMNS, "rostered_trucks")
TRUCK_WIDTH = len(TRUCK_COLUMNS)
# Q는 log1p 후 표준화, Z는 그대로 표준화, 비트·주기는 원값 유지.
LOG_COLUMNS = (
    "inventory",
    "capacity",
    "min_inventory",
    "target_inventory",
    "max_inventory",
    *STATION_COLUMNS[20:26],
    "active_trucks",
)
RAW_COLUMNS = (
    "policy_supported",
    "forecast_supported",
    "is_operating",
    "inventory_known",
    "is_empty",
    "is_emergency_overflow",
    "below_min",
    "within_range",
    "above_max",
    "imbalance_flag",
    "range_valid",
    "forecast_valid_30",
    "forecast_valid_60",
    "forecast_valid_120",
    "in_progress",
    "arrival_protected",
    "eta_known",
    "has_pending_task",
    "operations_available",
    "load_ratio_valid",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_holiday",
)
# 첫 두 구간과 차량 현황은 활성화 필수 조건이다. 선택 열은 해당 비트로 따로 거른다.
VALID_IF = {
    "predicted_rental_60_120": "forecast_valid_120",
    "predicted_return_60_120": "forecast_valid_120",
    "expected_inventory_120": "forecast_valid_120",
    "forecast_age_120": "forecast_valid_120",
    "remaining_validity_120": "forecast_valid_120",
    "eta_minutes": "eta_known",
    "normal_load_ratio": "load_ratio_valid",
    "damaged_load_ratio": "load_ratio_valid",
    "free_capacity_ratio": "load_ratio_valid",
}
TRANSFORMS = tuple(
    "log1p_z" if c in LOG_COLUMNS else "raw" if c in RAW_COLUMNS else "z"
    for c in COLUMNS
)
VALIDITY = tuple(VALID_IF.get(c, "policy_supported") for c in COLUMNS)


# state.md의 77열. 공통 열은 연결 검증과 같은 원값·변환을 사용한다.
WINDOW_COLUMNS = (
    "rental_10m",
    "return_10m",
    "rental_30m",
    "return_30m",
    "rental_60m",
    "return_60m",
    "recent_net_flow",
    "recent_valid_10m",
    "recent_valid_30m",
    "recent_valid_60m",
)
NEIGHBOR_COLUMNS = (
    "nearby_station_count",
    "nearest_station_distance",
    "nearby_rental_count",
    "nearby_return_count",
    "nearby_inventory_ratio",
    "nearby_shortage",
    "nearby_surplus",
    "nearby_empty_count",
    "nearby_predicted_rental",
    "nearby_predicted_return",
    "reverse_predicted_rental",
    "reverse_predicted_return",
    "nearby_known_count",
    "nearby_range_count",
    "nearby_forecast_count",
    "reverse_forecast_count",
    "nearby_distance_valid",
)
SUPPLY_COLUMNS = ("center_shortage", "center_surplus", "center_coverage")
MAIN_COLUMNS = (
    *STATION_COLUMNS[2:5],
    *STATION_COLUMNS[7:15],
    *STATION_COLUMNS[20:36],
    *WINDOW_COLUMNS,
    *NEIGHBOR_COLUMNS,
    *STATION_COLUMNS[36:],
    *CENTER_COLUMNS[:7],
    *SUPPLY_COLUMNS,
    *CENTER_COLUMNS[7:],
)
MAIN_LOG = (
    *LOG_COLUMNS,
    *WINDOW_COLUMNS[:6],
    "nearby_station_count",
    "nearby_shortage",
    "nearby_surplus",
    *NEIGHBOR_COLUMNS[8:12],
    "reverse_forecast_count",
    *SUPPLY_COLUMNS[:2],
)
MAIN_RAW = (*RAW_COLUMNS, *WINDOW_COLUMNS[-3:], "nearby_distance_valid")
MAIN_VALID_IF = {
    **VALID_IF,
    **{name: WINDOW_COLUMNS[7 + i // 2] for i, name in enumerate(WINDOW_COLUMNS[:6])},
    "recent_net_flow": "recent_valid_30m",
    "nearest_station_distance": "nearby_distance_valid",
    "nearby_inventory_ratio": "nearby_known_count",
    "nearby_shortage": "nearby_range_count",
    "nearby_surplus": "nearby_range_count",
    "nearby_empty_count": "nearby_known_count",
    "nearby_predicted_rental": "nearby_forecast_count",
    "nearby_predicted_return": "nearby_forecast_count",
    "reverse_predicted_rental": "reverse_forecast_count",
    "reverse_predicted_return": "reverse_forecast_count",
}


E0A_COLUMNS = (
    "inventory",
    "capacity",
    "inventory_ratio",
    "is_empty",
    *WINDOW_COLUMNS[:6],
    *WINDOW_COLUMNS[-3:],
    "hour_sin",
    "hour_cos",
    "weekday",
    "is_weekend",
    "is_holiday",
    "nearby_station_count",
    "nearest_station_distance",
    "nearby_inventory_ratio",
    "nearby_empty_count",
    "nearby_rental_30m",
    "nearby_return_30m",
)
E0A_WIDTH = len(E0A_COLUMNS)
HISTORY_COLUMNS = (
    "avg_rental_0_30",
    "avg_return_0_30",
    "avg_rental_30_60",
    "avg_return_30_60",
)
HISTORY_WIDTH = E0A_WIDTH + len(HISTORY_COLUMNS)
MILEAGE_WIDTHS = (E0A_WIDTH, HISTORY_WIDTH)
E0A_VALID_IF = {
    **{c: WINDOW_COLUMNS[7 + i // 2] for i, c in enumerate(WINDOW_COLUMNS[:6])},
    **dict.fromkeys(E0A_COLUMNS[19:24], "nearby_station_count"),
}


@cache
def state_schema(width: int):
    if type(width) is not int:
        raise ValueError("관측 열 수는 정수여야 합니다.")
    if width == HISTORY_WIDTH:
        columns, transforms, valid = state_schema(E0A_WIDTH)
        # log1p된 실적과 결측 표지 -1은 추가 표준화 없이 전달한다.
        return (
            (*columns, *HISTORY_COLUMNS),
            (*transforms, *("raw",) * 4),
            (*valid, *("capacity",) * 4),
        )
    if width == E0A_WIDTH:
        transforms = tuple(
            "log1p_z"
            if name in WINDOW_COLUMNS[:6]
            else "z"
            if name in (*E0A_COLUMNS[:3], "weekday", *E0A_COLUMNS[18:22])
            else "raw"
            for name in E0A_COLUMNS
        )
        return (
            E0A_COLUMNS,
            transforms,
            tuple(E0A_VALID_IF.get(name, "capacity") for name in E0A_COLUMNS),
        )
    if width == len(COLUMNS):
        return COLUMNS, TRANSFORMS, VALIDITY
    if width == TRUCK_WIDTH:
        return TRUCK_COLUMNS, (*TRANSFORMS, "log1p_z"), (*VALIDITY, "policy_supported")
    if width != len(MAIN_COLUMNS):
        raise ValueError("관측은 연결용 56열 또는 본 학습용 77열이어야 합니다.")
    transforms = tuple(
        "log1p_z" if c in MAIN_LOG else "raw" if c in MAIN_RAW else "z"
        for c in MAIN_COLUMNS
    )
    # 활성 행의 거치대 수는 항상 양수다. 첫 열인 재고가 0이어도 유효하다.
    return (
        MAIN_COLUMNS,
        transforms,
        tuple(MAIN_VALID_IF.get(c, "capacity") for c in MAIN_COLUMNS),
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
    truck_operating: bool
    recent_counts: np.ndarray
    recent_valid: np.ndarray
    window_valid: np.ndarray
    # 고정 슬롯의 결측과 실제 0대를 구분한다. 비활성 행은 배차에도 전달하지 않는다.
    inactive_reason: tuple[str | None, ...]

    city_stats: np.ndarray
    training_rows: np.ndarray | None = None
    missing_location: np.ndarray | None = None
    truck_delegate: np.ndarray | None = None
    truck_half_duplicate: np.ndarray | None = None
    allow_rental: bool = True
    tashu_operating: bool = False
    truck_status: tuple[tuple[str, str], ...] = ()

    @property
    def width(self) -> int:
        return (
            len(COLUMNS) if self.training_rows is None else self.training_rows.shape[1]
        )

    def joined(self, *, active_only: bool = False) -> np.ndarray:
        """센터가 없는 -1 인덱스로 마지막 센터를 잘못 읽지 않는다."""
        if self.training_rows is not None:
            return (
                self.training_rows[self.active]
                if active_only
                else self.training_rows.copy()
            )
        center_rows = self.centers[self.center_index[self.active]]
        if active_only:
            return np.concatenate((self.stations[self.active], center_rows), axis=1)
        rows = np.zeros(
            (len(self.stations), len(STATION_COLUMNS) + len(CENTER_COLUMNS)),
            dtype=np.float32,
        )
        rows[:, : len(STATION_COLUMNS)] = self.stations
        rows[self.active, len(STATION_COLUMNS) :] = center_rows
        return rows


def _station_row(
    station: StationState, obs: PolicyInput, emergency_percent: int
) -> tuple:
    key = station.station_no
    k, stock = station.capacity, station.inventory
    assert stock is not None
    bounds = obs.ranges[key]
    plan = obs.range_plans.get(key)
    lower, target, upper = bounds.minimum, bounds.target, bounds.maximum
    forecast = obs.forecasts[key]
    first, second, last = forecast.first_30m, forecast.next_30m, forecast.last_60m
    projection = obs.projections[key]
    # 전망은 현재 회차에 생성된 값만 쓴다. 이전 전체 계획의 잔여 시간과 구분한다.
    future = (projection.after_30m, projection.after_60m)
    valid120 = last is not None and projection.after_120m is not None
    if valid120:
        future += (projection.after_120m,)
    eta = station.next_eta
    delivery, pickup = station.pending_delivery or 0, station.pending_pickup or 0
    return (
        1,
        1,
        stock,
        k,
        stock / k,
        1,
        1,
        stock == 0,
        100 * stock >= emergency_percent * k,
        lower,
        target,
        upper,
        (stock - lower) / k,
        (stock - target) / k,
        (stock - upper) / k,
        stock < lower,
        lower <= stock <= upper,
        stock > upper,
        plan is not None and plan.conflict > 0,
        1,
        first.rentals,
        first.returns,
        second.rentals,
        second.returns,
        last.rentals if valid120 else 0,
        last.returns if valid120 else 0,
        future[0] / k,
        future[1] / k,
        future[2] / k if valid120 else 0,
        max(0, obs.safety_stock - min(future)) / k,
        max(0, max(future) - k) / k,
        1,
        1,
        valid120,
        0,
        int(valid120),
        delivery / k,
        pickup / k,
        station.in_progress,
        station.arrival_protected,
        max(0, (eta - obs.snapshot.at).total_seconds() / 7200) if eta else 0,
        eta is not None,
        delivery + pickup > 0 or station.in_progress or station.arrival_protected,
    )


def center_features(center, snapshot: NetworkSnapshot):
    at = center.operations_at or snapshot.observation_cutoff
    seconds = (snapshot.at - at).total_seconds()
    loads = center.bikes_on_trucks, center.damaged_on_trucks, center.free_slots
    if (
        center.active_trucks is None
        or None in loads
        or at > snapshot.observation_cutoff
        or not 0 <= seconds < 600
    ):
        return None
    total = sum(loads)
    return (
        center.active_trucks,
        *(v / total if total else 0 for v in loads),
        1,
        seconds / 600,
        total > 0,
    )


def inactive_reason(
    station: StationState, obs: PolicyInput, ready: set[str]
) -> str | None:
    """학습과 API에 공통으로 적용할 지점별 공동 정책 제외 사유."""
    key = station.station_no
    if not station.operating:
        return "closed"
    if not station.capacity:
        if obs.tashu_operating:
            return "missing_capacity"
        raise ValueError(f"{key}의 관측 수용량은 양수여야 합니다.")
    if station.inventory is None:
        return "missing_inventory"
    if station.center_id not in ready:
        return "missing_center"
    if key not in obs.forecasts or key not in obs.projections:
        return "missing_forecast"
    if obs.tashu_operating and (
        obs.dispatch_open is None or obs.rostered_trucks is None
    ):
        return "missing_schedule"
    if not valid_range(obs, key) or (
        obs.tashu_operating and obs.ranges[key].maximum > station.capacity
    ):
        return "missing_range"
    if not obs.complete_routes and (
        station.pending_delivery is None or station.pending_pickup is None
    ):
        return "missing_work"
    return None


def truck_status(obs, station, reason, center):
    """대전 01시의 마스크와 검증 기록이 공유하는 첫 판정 사유."""
    if station is None or not station.operating:
        return "excluded", "absent" if station is None else "closed"
    if obs.dispatch_open is False:
        return "delegated", "closed_dispatch"
    if not obs.dispatch_due:
        return "delegated", "between_rounds"
    if (
        obs.rostered_trucks is not None
        and obs.rostered_trucks.get(station.center_id) == 0
    ):
        return "delegated", "zero_roster"
    if reason:
        return "deferred", reason
    if center.active_trucks == 0:
        return "delegated", "zero_working"
    if station.inventory == 0:
        return "delegated", "empty"
    if 100 * station.inventory >= EMERGENCY_PERCENT[obs.region] * station.capacity:
        return "delegated", "emergency_pickup"
    if (
        station.in_progress
        or station.arrival_protected
        or station.pending_delivery
        or station.pending_pickup
        or station.next_eta is not None
    ):
        return "delegated", "protected_work"
    if station.inventory == obs.ranges[station.station_no].target:
        return "forced_zero", "at_target"
    return "choice", "eligible"


def _training_rows(
    nearby, supply, stations, centers, center_index, active, recent, windows
):
    counts = np.where(windows.repeat(2, axis=1), recent, 0)
    net = (counts[:, 3] - counts[:, 2]) / np.maximum(stations[:, 3], 1)
    center_rows = np.column_stack((centers[:, :7], supply, centers[:, 7:]))
    rows = np.zeros((len(active), len(MAIN_COLUMNS)), dtype=np.float32)
    rows[active, :61] = np.column_stack(
        (
            stations[:, 2:5],
            stations[:, 7:15],
            stations[:, 20:36],
            counts,
            net,
            windows,
            nearby,
            stations[:, 36:],
        )
    )[active]
    rows[active, 61:] = center_rows[center_index[active]]
    if not np.isfinite(rows).all():
        raise ValueError("본 학습 관측에 유한하지 않은 값이 있습니다.")
    rows.setflags(write=False)
    return rows


def encode_observation(
    observation: PolicyInput,
    *,
    layout: SlotLayout | None = None,
    inference: bool = False,
    state_width: int = 56,
    holidays: Collection[date] = (),
) -> CityObservation:
    """모든 지점은 한 스냅샷을 사용한다. 학습 묶음에서는 날짜 합집합을 layout으로 넘긴다."""
    state_schema(state_width)
    if state_width in MILEAGE_WIDTHS:
        raise ValueError("E0-A는 마일리지 전용 독립 관측으로 변환하세요.")
    snapshot = observation.snapshot
    at = snapshot.at
    layout = layout or SlotLayout.union([snapshot])
    index = {key: i for i, key in enumerate(layout.center_ids)}
    # 추론은 학습 슬롯만 순회해 신규 대여소에는 행동을 내지 않는다.
    # 전체 스냅샷은 그대로 두어 이용 실적과 기본 FieldOps 배차에 같은 지점을 포함한다.
    allow_new_centers = inference and state_width == TRUCK_WIDTH
    if (not inference and snapshot.by_station.keys() - set(layout.station_ids)) or (
        not allow_new_centers
        and any(c.center_id not in index for c in snapshot.centers)
    ):
        raise ValueError(
            "등록되지 않은 신규 지점 또는 센터가 있습니다. 슬롯 합집합을 갱신하세요."
        )

    minutes = at.hour * 60 + at.minute
    angle = tau * minutes / 1440
    time = (
        sin(angle),
        cos(angle),
        at.weekday() / 6,
        at.weekday() >= 5,
        at.date() in holidays,
        (120 - minutes % 120) / 120,
    )
    centers = np.zeros((len(index), len(CENTER_COLUMNS)), dtype=np.float32)
    ready = set()
    for center in snapshot.centers:
        # T 추론에서만 미등록 센터를 제외한다. 해당 지점은 missing_center로
        # 행동을 생략하고 FieldOps는 원래 스냅샷으로 규칙 목표를 계산한다.
        if center.center_id not in index:
            continue
        trucks = center_features(center, snapshot)
        if trucks is None:
            continue
        centers[index[center.center_id]] = (*trucks, *time)
        ready.add(center.center_id)

    n = len(layout.station_ids)
    stations = np.zeros((n, len(STATION_COLUMNS)), dtype=np.float32)
    center_index = np.full(n, -1, dtype=np.int32)
    active = np.zeros(n, dtype=np.bool_)
    at_target = np.zeros(n, dtype=np.bool_)
    recent = np.zeros((n, len(RECENT_COLUMNS)), dtype=np.float32)
    valid = np.zeros_like(recent, dtype=np.bool_)
    schedule = REGIONAL_SHIFTS[observation.region]
    operating = observation.dispatch_open
    if operating is None:
        operating = schedule is None or schedule.operating(at)
    emergency = EMERGENCY_PERCENT[observation.region]
    reasons = []
    for i, key in enumerate(layout.station_ids):
        station = snapshot.by_station.get(key)
        if station is None:
            reasons.append("absent")
            continue
        for j, value in enumerate(station.recent_counts):
            if value is not None:
                recent[i, j] = value
                valid[i, j] = True
        center_index[i] = index.get(station.center_id, -1)
        reason = inactive_reason(station, observation, ready)
        reasons.append(reason)
        if reason is None:
            stations[i] = _station_row(station, observation, emergency)
            if state_width == TRUCK_WIDTH and (
                observation.region == "seoul" or observation.tashu_operating
            ):
                # currentPlan에는 최초 L−U가 없다. 새 계획을 계산하는 회차에서만 노출한다.
                plan = observation.range_plans.get(key)
                if plan is None or plan.calculated_at != at:
                    stations[i, TRUCK_COLUMNS.index("imbalance_flag")] = 0
            active[i] = True
            at_target[i] = station.inventory == observation.ranges[key].target
    if not np.isfinite(stations).all() or not np.isfinite(centers).all():
        raise ValueError("관측에 유한하지 않은 값이 있습니다.")
    windows = valid.reshape(n, 3, 2).all(axis=2)
    for array in (
        stations,
        centers,
        center_index,
        active,
        at_target,
        recent,
        valid,
        windows,
    ):
        array.setflags(write=False)
    if state_width == TRUCK_WIDTH:
        if snapshot.lead_minutes != 2 or (
            observation.rostered_trucks is None and not observation.tashu_operating
        ):
            raise ValueError("T는 2분 전 관측과 센터별 근무 차량 수가 필요합니다.")
        # 센터별 실제 적재 현황과 이 회차에 편성된 차량 수를 구분한다.
        rows = np.zeros((n, TRUCK_WIDTH), dtype=np.float32)
        rows[:, : len(STATION_COLUMNS)] = stations
        rows[active, len(STATION_COLUMNS) : -1] = centers[center_index[active]]
        roster = np.array(
            [(observation.rostered_trucks or {}).get(k, 0) for k in layout.center_ids]
        )
        rows[active, -1] = roster[center_index[active]]
        # 긴급·기배정·비근무는 기존 배차 규칙에 위임한다. 명시적 0%와 구분한다.
        delegate = (rows[:, -1] == 0) | (not operating or not observation.dispatch_due)
        for name in ("is_empty", "is_emergency_overflow", "has_pending_task"):
            delegate |= rows[:, TRUCK_COLUMNS.index(name)] > 0
        duplicate = None
        statuses = ()
        if observation.tashu_operating:
            by_center = {c.center_id: c for c in snapshot.centers}
            statuses = tuple(
                truck_status(
                    observation,
                    s,
                    reasons[i],
                    by_center.get(s.center_id) if s else None,
                )
                for i, s in enumerate(
                    snapshot.by_station.get(k) for k in layout.station_ids
                )
            )
            delegate = np.array(
                [mode == "delegated" for mode, _ in statuses], dtype=bool
            )
        if observation.region == "seoul" or observation.tashu_operating:
            # 근무 시작 시각에도 마감 당시 0대이면 T 대신 규칙으로 처리한다.
            if not observation.tashu_operating:
                delegate |= rows[:, TRUCK_COLUMNS.index("active_trucks")] == 0
            stock = rows[:, TRUCK_COLUMNS.index("inventory")]
            goal = rows[:, TRUCK_COLUMNS.index("target_inventory")]
            lower = rows[:, TRUCK_COLUMNS.index("min_inventory")]
            upper = rows[:, TRUCK_COLUMNS.index("max_inventory")]
            # 50% 올림 또는 경계 보정이 목표까지 도달하면 100%와 같다.
            duplicate = (
                (np.abs(stock - goal) == 1)
                | ((stock < goal) & (lower == goal))
                | ((stock > goal) & (upper == goal))
            )
            duplicate.setflags(write=False)
        delegate.setflags(write=False)
        rows.setflags(write=False)
        return CityObservation(
            at,
            layout,
            stations,
            centers,
            center_index,
            active,
            at_target,
            operating,
            recent,
            valid,
            windows,
            tuple(reasons),
            np.empty(0, dtype=np.float32),
            training_rows=rows,
            truck_delegate=delegate,
            truck_half_duplicate=duplicate,
            truck_status=statuses,
            tashu_operating=observation.tashu_operating,
        )
    stats, nearby, supply = aggregate(
        observation,
        layout.station_ids,
        layout.center_ids,
        active=active,
        dispatch_open=operating,
        reported_centers=ready,
        include_neighbors=state_width == 77,
    )
    return CityObservation(
        at,
        layout,
        stations,
        centers,
        center_index,
        active,
        at_target,
        operating,
        recent,
        valid,
        windows,
        tuple(reasons),
        stats,
        _training_rows(
            nearby,
            supply,
            stations,
            centers,
            center_index,
            active,
            recent,
            windows,
        )
        if state_width == 77
        else None,
    )


def _neighbors(row: MileageStation, by_id: dict[str, MileageStation]):
    # 300m 경계 안에서 운영·재고가 유효한 지점을 먼저 거른다.
    candidates = []
    for key, distance in row.distances or ():
        point = by_id.get(key)
        if (
            point
            and point.operating
            and point.capacity > 0
            and point.inventory is not None
            and point.distances is not None
            and key != row.station_no
            and 0 <= distance <= 300
        ):
            candidates.append((distance, key))
    closest = sorted(candidates)[:3]
    if not closest:
        return (0, 0, 0, 0, 0, 0)
    count = len(closest)
    peers = [by_id[key] for _, key in closest]
    counts = [p.usage[1] for p in peers]
    if all(u.rentals is not None and u.returns is not None for u in counts):
        transactions = (
            np.log1p(sum(u.rentals for u in counts)),
            np.log1p(sum(u.returns for u in counts)),
        )
    else:
        transactions = -1, -1
    return (
        count,
        closest[0][0],
        sum(p.inventory / p.capacity for p in peers) / count,
        sum(p.inventory == 0 for p in peers),
        *transactions,
    )


def mileage_reason(s, centers):
    if s is None:
        return "absent"
    if not s.operating:
        return "closed"
    if s.inventory is None:
        return "missing_inventory"
    if not s.capacity:
        return "missing_capacity"
    if s.center_id not in centers:
        return "missing_mapping"
    return None


def encode_mileage(
    view: MileageView,
    layout: SlotLayout,
    *,
    holidays: Collection[date] = (),
    inference: bool = False,
) -> CityObservation:
    """E0-A는 정적 소속만 사용한다. 무효 행은 정규화와 PPO에서 제외한다."""
    at = view.at
    if view.cutoff != at - timedelta(minutes=2):
        raise ValueError("E0-A 관측은 정책 적용 2분 전에 마감해야 합니다.")
    by_id = {s.station_no: s for s in view.stations}
    if len(by_id) != len(view.stations):
        raise ValueError("대여소 번호가 중복되었습니다.")
    if not inference and by_id.keys() - set(layout.station_ids):
        raise ValueError("학습 슬롯에 없는 대여소가 있습니다.")
    centers = {key: i for i, key in enumerate(layout.center_ids)}
    n = len(layout.station_ids)
    history = None
    if isinstance(view, HistoricalMileageView):
        if view.region != "seoul":
            raise ValueError("과거 평균 28열은 서울 전용입니다.")
        history = dict(view.averages)
    rows = np.zeros((n, E0A_WIDTH if history is None else HISTORY_WIDTH), np.float32)
    center_index = np.full(n, -1, dtype=np.int64)
    active = np.zeros(n, dtype=bool)
    recent = np.zeros((n, 6), np.float32)
    valid = np.zeros((n, 6), bool)
    reasons = []
    missing_location = np.zeros(n, bool)
    minutes = at.hour * 60 + at.minute
    angle = tau * minutes / 1440
    calendar = (
        sin(angle),
        cos(angle),
        at.weekday(),
        at.weekday() >= 5,
        at.date() in holidays,
    )
    for i, key in enumerate(layout.station_ids):
        s = by_id.get(key)
        reason = mileage_reason(s, centers)
        reasons.append(reason)
        if reason:
            continue
        center_index[i] = centers[s.center_id]
        active[i] = True
        missing_location[i] = s.distances is None
        rows[i, :4] = (
            s.inventory,
            s.capacity,
            s.inventory / s.capacity,
            s.inventory == 0,
        )
        for j, usage in enumerate(s.usage):
            rental, returned = usage.rentals, usage.returns
            pair = slice(j * 2, j * 2 + 2)
            recent[i, pair] = (rental or 0, returned or 0)
            valid[i, pair] = (rental is not None, returned is not None)
            if rental is not None and returned is not None:
                rows[i, 4 + 2 * j : 6 + 2 * j] = (rental, returned)
                rows[i, 10 + j] = 1
        rows[i, 13:18] = calendar
        rows[i, 18:24] = _neighbors(s, by_id)
        if history is not None:
            rows[i, E0A_WIDTH:] = np.log1p(history[key]) if key in history else -1
    if not np.isfinite(rows).all():
        raise ValueError("E0-A 관측에 유한하지 않은 값이 있습니다.")
    windows = valid.reshape(n, 3, 2).all(axis=2)
    empty_centers = np.empty((len(centers), 0), np.float32)
    targets = np.zeros(n, bool)
    stats = np.empty(0, np.float32)
    for array in (
        rows,
        empty_centers,
        center_index,
        active,
        targets,
        recent,
        valid,
        windows,
        stats,
        missing_location,
    ):
        array.setflags(write=False)
    return CityObservation(
        at,
        layout,
        rows,
        empty_centers,
        center_index,
        active,
        targets,
        False,
        recent,
        valid,
        windows,
        tuple(reasons),
        stats,
        rows,
        missing_location,
        allow_rental=not view.tashu_operating or rental_allowed(view.at),
        tashu_operating=view.tashu_operating,
    )
