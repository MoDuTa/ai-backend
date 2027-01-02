"""지역 원본을 변환한 뒤 공통 엔진이 받는 하루와 공간 탐색 규칙."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.neighbors import BallTree

from ..contracts import NetworkSnapshot
from ..engine import Opening, ReturnLimit, ReturnOption, SimulationEngine, Trip
from ..engine.citizens import EMPTY_RETRY_RADIUS_M, RADIUS_M, CitizenResponse

EARTH_RADIUS_M = 6_371_000


@dataclass(frozen=True, slots=True)
class CityDay:
    basis_month: str
    initial: NetworkSnapshot
    locations: dict[str, tuple[float, float]]
    trips: tuple[Trip, ...]
    carry_in: tuple[Trip, ...]
    external: frozenset[str]
    issues: dict[str, tuple[str, ...]]
    excluded: dict[str, int]
    affected_trips: int
    missing_history_months: tuple[str, ...]
    districts: dict[str, str] = field(default_factory=dict)
    return_limit: ReturnLimit = ReturnLimit.RACKS
    # 제외 집계에는 이월·외부 운행도 들어가므로 당일 지역 내 매핑 누락을 따로 둔다.
    unmapped_local_trips: int = 0
    recent_quality: dict = field(default_factory=dict)
    opening: Opening | None = None
    region: str = "seoul"
    capacity_evidence: dict[str, str] | None = None

    def engine(
        self,
        *,
        radius_m: float | None = None,
        neighbor_radius_m: float = 300,
        **components,
    ) -> SimulationEngine:
        # 이웃 관측, 무상 재탐색, 마일리지 제안은 서로 독립적이다. 같은 반경이면 계산을 공유한다.
        response = components.pop("response", None) or CitizenResponse(
            region=self.region if components.get("operating_day") else "seoul"
        )
        if components.get("operating_day"):
            response = response.for_operating_day()
            expected = (
                EMPTY_RETRY_RADIUS_M
                if response.retry_profile == "distance_v1"
                else RADIUS_M
            )
            if neighbor_radius_m != RADIUS_M or radius_m not in (None, expected):
                raise ValueError("대전 관측·재탐색 반경이 판본과 다릅니다.")
            radius_m = expected
        if radius_m is None:
            radius_m = EMPTY_RETRY_RADIUS_M if response.retry_profile else RADIUS_M
        options = return_options(self.locations, radius_m)
        nearby = (
            options
            if neighbor_radius_m == radius_m
            else return_options(self.locations, neighbor_radius_m)
        )
        offers = None
        # 500m 후보를 마일리지 제안망과 이웃 관측까지 확장하지 않는다.
        if radius_m < RADIUS_M or (response.retry_profile and radius_m != RADIUS_M):
            offers = (
                nearby
                if neighbor_radius_m == RADIUS_M
                else return_options(self.locations, RADIUS_M)
            )
        stations = tuple(
            replace(
                station,
                neighbor_ids=tuple(
                    o.station_no for o in nearby.get(station.station_no, ())
                ),
            )
            for station in self.initial.stations
        )
        return SimulationEngine(
            replace(self.initial, stations=stations),
            self.trips,
            opening=self.opening,
            carry_in=self.carry_in,
            external_stations=self.external,
            return_limit=self.return_limit,
            return_options=options,
            offer_options=offers,
            missing_locations=self.initial.by_station.keys() - self.locations.keys(),
            response=replace(response, region=self.region),
            capacity_evidence=self.capacity_evidence,
            **components,
        )

    def summary(self) -> dict:
        rows = self.initial.stations
        ready = [s for s in rows if s.operating and s.inventory is not None]
        return {
            "date": self.initial.at.date().isoformat(),
            "basis_month": self.basis_month,
            "return_limit": self.return_limit.value,
            "registered": len(rows),
            "assumed_operating": sum(s.operating for s in rows),
            "initialized": len(ready),
            "with_center": sum(s.center_id is not None for s in ready),
            "trips": len(self.trips),
            "carry_in": len(self.carry_in),
            "excluded": self.excluded,
            "affected_trips": self.affected_trips,
            "missing_history_months": self.missing_history_months,
            "recent_quality": self.recent_quality,
            "issues": {name: len(ids) for name, ids in self.issues.items()},
        }


def return_options(
    locations: Mapping[str, tuple[float, float]], radius_m: float
) -> dict[str, tuple[ReturnOption, ...]]:
    """센터와 무관하게 거리와 ID 순으로 정렬한다. 재고와 빈자리는 사건 시점에 검사한다."""
    if not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError("재탐색 반경은 0 이상의 유한한 값이어야 합니다.")
    if not locations or not radius_m:
        return {}
    keys = sorted(locations)
    coords = np.radians([locations[key] for key in keys])
    indices, distances = BallTree(coords, metric="haversine").query_radius(
        coords, r=radius_m / EARTH_RADIUS_M, return_distance=True
    )
    result = {}
    for i, key in enumerate(keys):
        nearby = sorted(
            (distance * EARTH_RADIUS_M, keys[j])
            for j, distance in zip(indices[i], distances[i], strict=True)
            if i != j
        )
        # 100m당 1.25분. 같은 좌표의 다른 지점도 동시 사건 순서를 역행하지 않는다.
        result[key] = tuple(
            ReturnOption.from_meters(number, meters) for meters, number in nearby
        )
    return result
