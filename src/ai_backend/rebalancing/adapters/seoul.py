"""서울 기준판과 과거 운행을 공통 엔진의 하루 입력으로 변환한다."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.neighbors import BallTree

from ai_backend.features.registry import STATION_CAPACITY, STATION_SNAPSHOTS
from ai_backend.rebalancing.contracts import (
    CenterState,
    NetworkSnapshot,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import ReturnOption, SimulationEngine, Trip
from ai_backend.rebalancing.engine.citizens import RADIUS_M
from ai_backend.simulation.seoul import DAY, EPOCH, INVENTORY, daily_trips

KST = timezone(timedelta(hours=9))
EARTH_RADIUS_M = 6_371_000


@dataclass(frozen=True, slots=True)
class SeoulDay:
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

    def engine(
        self, *, radius_m: float = 300, neighbor_radius_m: float = 300, **components
    ) -> SimulationEngine:
        # 이웃 관측, 무상 재탐색, 마일리지 제안은 서로 독립적이다. 같은 반경이면 계산을 공유한다.
        options = return_options(self.locations, radius_m)
        nearby = (
            options
            if neighbor_radius_m == radius_m
            else return_options(self.locations, neighbor_radius_m)
        )
        offers = None  # 재탐색 후보가 300m를 포함하면 엔진에서 거리를 제한한다.
        if radius_m < RADIUS_M:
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
            carry_in=self.carry_in,
            external_stations=self.external,
            return_options=options,
            offer_options=offers,
            **components,
        )

    def summary(self) -> dict:
        rows = self.initial.stations
        ready = [s for s in rows if s.operating and s.inventory is not None]
        return {
            "date": self.initial.at.date().isoformat(),
            "basis_month": self.basis_month,
            "registered": len(rows),
            "assumed_operating": sum(s.operating for s in rows),
            "initialized": len(ready),
            "with_center": sum(s.center_id is not None for s in ready),
            "trips": len(self.trips),
            "carry_in": len(self.carry_in),
            "excluded": self.excluded,
            "affected_trips": self.affected_trips,
            "missing_history_months": self.missing_history_months,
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


def _station_key(value: str) -> str:
    # 서울 원본의 001과 1은 동일하다. 공통 엔진 안에서는 변환하지 않는다.
    key = str(value).strip()
    if not key.isascii() or not key.isdecimal() or int(key) <= 0:
        raise ValueError(f"서울 대여소 번호 오류: {value!r}")
    return str(int(key))


def _unique(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    keys = frame.station_no.map(_station_key)
    duplicates = keys[keys.duplicated()].unique()
    if len(duplicates):
        raise ValueError(
            f"{label} 대여소 번호 중복 {len(duplicates)}곳: {duplicates[:5]}"
        )
    return frame.set_index(keys)


def _basis(drive: Path, day: date) -> tuple[str, pd.DataFrame]:
    stations = pd.read_csv(drive / STATION_SNAPSHOTS, dtype=str)
    capacities = pd.read_csv(drive / STATION_CAPACITY, dtype=str)
    # 학습셋과 동일하게 월별 마지막 공개일 다음 날부터 유효하다.
    published = stations.groupby("snapshot_month").portal_modified_date.max()
    unpublished = set(
        stations.loc[stations.portal_modified_date.isna(), "snapshot_month"]
    )
    eligible = [
        month
        for month, value in published.items()
        if month not in unpublished
        and pd.notna(value)
        and date.fromisoformat(value) < day
        and date.fromisoformat(f"{month}-01") <= day
    ]
    if not eligible:
        raise ValueError(f"{day}에 사용 가능한 서울 기준판이 없습니다.")
    month = max(eligible)
    points = _unique(stations[stations.snapshot_month == month], "기준판")
    capacity = _unique(capacities[capacities.snapshot_month == month], "거치대")
    matching = capacity.portal_modified_date == points.portal_modified_date.reindex(
        capacity.index
    )
    points["capacity"] = pd.to_numeric(
        capacity.loc[matching, "rack_count"], errors="coerce"
    )
    for col in ("latitude", "longitude"):
        points[col] = pd.to_numeric(points[col], errors="coerce")
    return month, points


def _midnight(drive: Path, start: datetime) -> dict[str, int]:
    path = drive / INVENTORY / f"{start:%Y-%m}.parquet"
    if not path.is_file():
        raise ValueError(f"자정 재고 파일이 없습니다: {path.name}")
    frame = pq.read_table(
        path,
        columns=["station_no", "stock_count"],
        filters=[("observed_at_kst", "=", start)],
    ).to_pandas()
    return _valid_stocks(frame, "자정 재고")


def _valid_stocks(frame: pd.DataFrame, label: str) -> dict[str, int]:
    stocks = _unique(frame, label).stock_count
    return {
        key: int(value)
        for key, value in stocks.items()
        if pd.notna(value) and value >= 0 and value % 1 == 0
    }


def load_hourly_inventory(drive: Path, day: date) -> dict[datetime, dict[str, int]]:
    """독립 평가용 정각 실측. 마지막 정답인 다음 날 00시까지 읽는다."""
    start = datetime.combine(day, time())
    end = start + timedelta(days=1)
    hourly = {}
    for month in sorted({start.strftime("%Y-%m"), end.strftime("%Y-%m")}):
        path = drive / INVENTORY / f"{month}.parquet"
        if not path.is_file():
            continue
        frame = pq.read_table(
            path,
            columns=["observed_at_kst", "station_no", "stock_count"],
            filters=[("observed_at_kst", ">=", start), ("observed_at_kst", "<=", end)],
        ).to_pandas()
        for at, rows in frame.groupby("observed_at_kst"):
            if at.strftime("%Y-%m") == month and at == at.floor("h"):
                hourly[at.to_pydatetime().replace(tzinfo=KST)] = _valid_stocks(
                    rows, str(at)
                )
    return hourly


def _recent(drive: Path, start: datetime) -> dict[str, dict[int, Usage]]:
    previous = start - timedelta(hours=1)
    path = drive / "processed/bike/seoul/rental_10min" / f"{previous:%Y-%m}.parquet"
    buckets = defaultdict(dict)
    if path.is_file():
        frame = pq.read_table(
            path,
            columns=["station_no", "bucket_start_kst", "rental_count", "return_count"],
            filters=[
                ("bucket_start_kst", ">=", previous),
                ("bucket_start_kst", "<", start),
            ],
        ).to_pandas()
        for number, at, rentals, returns in frame.itertuples(index=False, name=None):
            slots = buckets[_station_key(number)]
            seconds = (start - at).total_seconds()
            if seconds % 600 or seconds in slots:
                raise ValueError(f"직전 실적의 10분 경계 또는 중복 오류: {number} {at}")
            slots[seconds] = Usage(
                int(rentals) if pd.notna(rentals) else None,
                int(returns) if pd.notna(returns) else None,
            )
    return buckets


def _rides(
    drive: Path, cache: Path, initial: NetworkSnapshot, external: frozenset[str]
):
    day = initial.at.date()
    seconds = (day - EPOCH).days * DAY
    months = {}
    frame = daily_trips(drive, day, cache, months=months)
    missing_months = tuple(
        sorted(month for month, path in months.items() if path is None)
    )
    local = initial.by_station
    known = set(local) | external
    trips, carry = [], []
    excluded = Counter()
    affected = 0
    for key, start, end, origin, destination in frame.itertuples(
        index=False, name=None
    ):
        a, b = str(origin), str(destination)
        if end < start or origin <= 0 or destination <= 0:
            excluded["invalid_trip"] += 1
        elif a not in known or b not in known:
            excluded["unregistered"] += 1
        elif a in external and b in external:
            excluded["outside"] += 1
        elif start < seconds and b in external:
            excluded["already_outgoing"] += 1
        else:
            trip = Trip(
                str(key),
                initial.at + timedelta(seconds=start - seconds),
                initial.at + timedelta(seconds=end - seconds),
                a,
                b,
            )
            if start < seconds and a in local:
                carry.append(trip)
            else:
                trips.append(trip)
            if any(
                number in local
                and (not local[number].operating or local[number].inventory is None)
                for number in (a, b)
            ):
                affected += 1
    return tuple(trips), tuple(carry), dict(excluded), affected, missing_months


def load_seoul_day(
    drive: Path,
    day: date,
    cache: Path,
    *,
    centers: Iterable[CenterState] = (),
    assignments: Mapping[str, str] | None = None,
    closed_stations: Iterable[str] = (),
    external_stations: Iterable[str] = (),
) -> SeoulDay:
    """기준판을 왼쪽에 두고 조회한다. 자료가 없는 지점을 외부로 추정하지 않는다."""
    month, points = _basis(drive, day)
    start = datetime.combine(day, time())
    stocks = _midnight(drive, start)
    recent = _recent(drive, start)
    external = frozenset(map(_station_key, external_stations))
    closed = set(map(_station_key, closed_stations))
    assigned = {_station_key(k): v for k, v in (assignments or {}).items()}
    if len(assigned) != len(assignments or {}):
        raise ValueError("대여소별 담당 센터가 중복되었습니다.")
    if external.intersection(points.index) or (closed | assigned.keys()).difference(
        points.index
    ):
        raise ValueError("외부·운영·센터 지정과 서울 기준판이 일치하지 않습니다.")

    stations, locations = [], {}
    issues = defaultdict(list)
    for number, row in points.iterrows():
        valid = pd.notna(row.capacity) and row.capacity > 0 and row.capacity % 1 == 0
        capacity = int(row.capacity) if valid else 0
        inventory = stocks.get(number)
        if not valid:
            issues["invalid_capacity"].append(number)
        if inventory is None:
            issues["missing_inventory"].append(number)
        elif valid and inventory > capacity:
            issues["over_capacity"].append(number)
        if number not in assigned:
            issues["missing_center"].append(number)
        if 0 < row.latitude <= 90 and 0 < row.longitude <= 180:
            locations[number] = (float(row.latitude), float(row.longitude))
        else:
            issues["missing_coordinates"].append(number)
        slots = recent.get(number, {})
        if len(slots) < 6 or any(
            v.rentals is None or v.returns is None for v in slots.values()
        ):
            issues["incomplete_history"].append(number)
        stations.append(
            StationState(
                number,
                assigned.get(number),
                capacity,
                inventory,
                bool(valid and number not in closed),
                usage_history=tuple(
                    slots[sec] if sec in slots else Usage()
                    for sec in range(3600, 0, -600)
                ),
            )
        )
    initial = NetworkSnapshot(
        start.replace(tzinfo=KST), tuple(stations), tuple(centers)
    )
    trips, carry, excluded, affected, missing_months = _rides(
        drive, cache, initial, external
    )
    return SeoulDay(
        month,
        initial,
        locations,
        trips,
        carry,
        external,
        {k: tuple(v) for k, v in issues.items()},
        excluded,
        affected,
        missing_months,
        points["district"].dropna().to_dict() if "district" in points else {},
    )
