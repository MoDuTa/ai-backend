"""10분 결정 시각에 모든 정책이 함께 읽는 서울 전역 상태."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType


def _count(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"수량은 0 이상의 정수여야 합니다: {value!r}")


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"식별자가 비었거나 앞뒤에 공백이 있습니다: {value!r}")


@dataclass(frozen=True, slots=True)
class Usage:
    """현재 시각 직전 한 구간의 실적. 관측되지 않은 방향은 None이다."""

    rentals: int | None = None
    returns: int | None = None

    def __post_init__(self) -> None:
        for value in (self.rentals, self.returns):
            if value is not None:
                _count(value)


@dataclass(frozen=True, slots=True)
class StationState:
    station_no: str
    center_id: str | None
    capacity: int
    inventory: int | None
    operating: bool
    recent_10m: Usage = Usage()
    recent_30m: Usage = Usage()
    recent_60m: Usage = Usage()
    pending_delivery: int | None = None
    pending_pickup: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.station_no)
        if self.center_id is not None:
            _identifier(self.center_id)
        if type(self.operating) is not bool:
            raise ValueError("운영 여부는 bool이어야 합니다.")
        _count(self.capacity)
        # 거치대보다 자전거가 많은 지점도 실제 수량을 그대로 보존한다.
        for value in (self.inventory, self.pending_delivery, self.pending_pickup):
            if value is not None:
                _count(value)


@dataclass(frozen=True, slots=True)
class CenterState:
    center_id: str
    active_trucks: int | None = None
    bikes_on_trucks: int | None = None
    damaged_on_trucks: int | None = None
    free_slots: int | None = None
    depot_bikes: int | None = None
    damaged_at_depot: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.center_id)
        for value in (
            self.active_trucks,
            self.bikes_on_trucks,
            self.damaged_on_trucks,
            self.free_slots,
            self.depot_bikes,
            self.damaged_at_depot,
        ):
            if value is not None:
                _count(value)


@dataclass(frozen=True, slots=True)
class NetworkSnapshot:
    """기준판 순서와 관계없이 문자열 대여소 번호로 상태를 조회한다."""

    at: datetime
    stations: tuple[StationState, ...]
    centers: tuple[CenterState, ...] = ()
    by_station: Mapping[str, StationState] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if (
            self.at.utcoffset() != timedelta(hours=9)
            or self.at.minute % 10
            or self.at.second
            or self.at.microsecond
        ):
            raise ValueError("결정 시각은 한국 시간(UTC+09:00) 10분 경계여야 합니다.")

        stations = tuple(self.stations)
        centers = tuple(self.centers)
        index = {s.station_no: s for s in stations}
        center_ids = {c.center_id for c in centers}
        if len(index) != len(stations):
            raise ValueError("대여소 번호가 중복되었습니다.")
        if len(center_ids) != len(centers):
            raise ValueError("센터 ID가 중복되었습니다.")
        for station in stations:
            if station.center_id is not None and station.center_id not in center_ids:
                raise ValueError(f"등록되지 않은 센터입니다: {station.center_id}")

        object.__setattr__(self, "stations", stations)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "by_station", MappingProxyType(index))
