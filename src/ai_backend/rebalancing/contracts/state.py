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

    @classmethod
    def total(cls, values: tuple["Usage", ...]) -> "Usage":
        """각 방향은 모든 값이 있어야 합산한다. 빈 목록도 미확인이다."""
        if not values:
            return cls()
        rentals = returns = 0
        for value in values:
            rentals = (
                None
                if rentals is None or value.rentals is None
                else rentals + value.rentals
            )
            returns = (
                None
                if returns is None or value.returns is None
                else returns + value.returns
            )
        return cls(rentals, returns)


@dataclass(frozen=True, slots=True)
class PendingWork:
    """직전 확정 경로에서 아직 끝나지 않은 정상 자전거 작업."""

    delivery: int = 0
    pickup: int = 0
    in_progress: bool = False
    arrival_protected: bool = False
    next_eta: datetime | None = None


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
    # 과거부터 최신 순서의 10분 실적. 합계만 있는 초기 상태를 임의로 역산하지 않는다.
    usage_history: tuple[Usage, ...] = ()
    neighbor_ids: tuple[str, ...] = ()
    damaged: int = 0  # 정상 재고와 별도로 세는 회수 대기 자전거
    in_progress: bool = False
    arrival_protected: bool = False
    next_eta: datetime | None = None

    @property
    def recent_counts(self) -> tuple[int | None, ...]:
        """10·30·60분 순으로 대여와 반납을 분리한다."""
        return (
            self.recent_10m.rentals,
            self.recent_10m.returns,
            self.recent_30m.rentals,
            self.recent_30m.returns,
            self.recent_60m.rentals,
            self.recent_60m.returns,
        )

    def __post_init__(self) -> None:
        _identifier(self.station_no)
        if (
            type(self.in_progress) is not bool
            or type(self.arrival_protected) is not bool
        ):
            raise ValueError("작업 중·도착 임박 여부는 bool이어야 합니다.")
        if self.next_eta is not None and self.next_eta.utcoffset() != timedelta(
            hours=9
        ):
            raise ValueError("도착 예정 시각은 한국 시간을 사용하세요.")
        if self.center_id is not None:
            _identifier(self.center_id)
        if type(self.operating) is not bool:
            raise ValueError("운영 여부는 bool이어야 합니다.")
        _count(self.capacity)
        _count(self.damaged)
        if self.usage_history:
            history = tuple(self.usage_history)
            if len(history) > 6 or not all(isinstance(v, Usage) for v in history):
                raise ValueError("최근 실적은 최대 6개의 10분 구간이어야 합니다.")
            object.__setattr__(self, "usage_history", history)
            object.__setattr__(self, "recent_10m", history[-1])
            object.__setattr__(
                self,
                "recent_30m",
                Usage.total(history[-3:]) if len(history) >= 3 else Usage(),
            )
            object.__setattr__(
                self,
                "recent_60m",
                Usage.total(history) if len(history) == 6 else Usage(),
            )
        neighbors = tuple(self.neighbor_ids)
        if self.station_no in neighbors or len(set(neighbors)) != len(neighbors):
            raise ValueError("이웃에 자기 자신이나 중복 대여소가 있습니다.")
        object.__setattr__(self, "neighbor_ids", neighbors)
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
    operations_at: datetime | None = (
        None  # 외부 현황 시각. 모의 현황은 관측 마감을 사용한다.
    )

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
    # at은 정책 적용·예측 구간의 시작이다. 마감 이전의 사건만 이 스냅샷에 포함된다.
    lead_minutes: int = 0
    by_station: Mapping[str, StationState] = field(
        init=False, repr=False, compare=False
    )
    neighbor_10m: Mapping[str, Usage] = field(init=False, repr=False, compare=False)

    @property
    def observation_cutoff(self) -> datetime:
        return self.at - timedelta(minutes=self.lead_minutes)

    def __post_init__(self) -> None:
        check_lead(self.lead_minutes)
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
        nearby = {}
        for station in stations:
            if station.center_id is not None and station.center_id not in center_ids:
                raise ValueError(f"등록되지 않은 센터입니다: {station.center_id}")
            if station.neighbor_ids:
                if any(key not in index for key in station.neighbor_ids):
                    raise ValueError(
                        f"미등록 이웃 대여소가 있습니다: {station.station_no}"
                    )
                nearby[station.station_no] = Usage.total(
                    tuple(
                        index[key].recent_10m
                        for key in station.neighbor_ids
                        if index[key].operating
                    )
                )

        object.__setattr__(self, "stations", stations)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "by_station", MappingProxyType(index))
        object.__setattr__(self, "neighbor_10m", MappingProxyType(nearby))


def check_lead(minutes: int) -> None:
    if type(minutes) is not int or minutes not in (0, 2):
        raise ValueError("관측 선행 시간은 0분 또는 2분이어야 합니다.")
