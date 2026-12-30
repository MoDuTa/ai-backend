"""서울 기준판과 과거 운행을 공통 엔진의 하루 입력으로 변환한다."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ai_backend.features.registry import (
    RENTAL_COUNTS,
    STATION_CAPACITY,
    STATION_SNAPSHOTS,
)
from ai_backend.rebalancing.contracts import (
    CenterState,
    NetworkSnapshot,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import ReturnLimit, Trip
from ai_backend.simulation.seoul import DAY, EPOCH, INVENTORY, daily_trips
from ai_backend.storage.inputs import input_path

from .base import CityDay as SeoulDay
from .base import return_options as return_options  # noqa: PLC0414 - 기존 서울 API 호환
from .recent import RecentHour

KST = timezone(timedelta(hours=9))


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
    stations = pd.read_csv(input_path(drive, STATION_SNAPSHOTS), dtype=str)
    capacities = pd.read_csv(input_path(drive, STATION_CAPACITY), dtype=str)
    return select_basis(stations, capacities, day)


def publication_days(stations: pd.DataFrame) -> dict[str, date]:
    # 학습셋과 동일하게 월별 마지막 공개일 다음 날부터 유효하다.
    published = stations.groupby("snapshot_month").portal_modified_date.max()
    unpublished = set(
        stations.loc[stations.portal_modified_date.isna(), "snapshot_month"]
    )
    return {
        month: max(
            date.fromisoformat(value) + timedelta(days=1),
            date.fromisoformat(f"{month}-01"),
        )
        for month, value in published.items()
        if month not in unpublished and pd.notna(value)
    }


def select_basis(
    stations: pd.DataFrame, capacities: pd.DataFrame, day: date
) -> tuple[str, pd.DataFrame]:
    eligible = [
        month
        for month, available in publication_days(stations).items()
        if available <= day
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
    path = input_path(drive, INVENTORY) / f"{start:%Y-%m}.parquet"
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
        path = input_path(drive, INVENTORY) / f"{month}.parquet"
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
    return _recent_hour(drive, start).slots


def _recent_hour(drive: Path, start: datetime) -> RecentHour:
    previous = start - timedelta(hours=1)
    root = input_path(drive, RENTAL_COUNTS)
    hour = RecentHour(start)
    # 자정 정각에는 전월만, 00:10~00:50에는 양쪽 월의 실적을 읽는다.
    last = start - timedelta(microseconds=1)
    for month in sorted({previous.strftime("%Y-%m"), last.strftime("%Y-%m")}):
        path = root / f"{month}.parquet"
        if not path.is_file():
            hour.missing_months.append(month)
            continue
        columns = ["station_no", "bucket_start_kst", "rental_count", "return_count"]
        if "usage_status" in pq.read_schema(path).names:
            columns.append("usage_status")
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[
                ("bucket_start_kst", ">=", previous),
                ("bucket_start_kst", "<", start),
            ],
        ).to_pandas()
        hour.add(frame, _station_key)
    return hour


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
    unmapped = 0
    for key, start, end, origin, destination in frame.itertuples(
        index=False, name=None
    ):
        a, b = str(origin), str(destination)
        if end < start or origin <= 0 or destination <= 0:
            excluded["invalid_trip"] += 1
        elif a not in known or b not in known:
            excluded["unregistered"] += 1
            if (
                seconds <= start < seconds + DAY
                and a not in external
                and b not in external
            ):
                unmapped += 1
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
    return (
        tuple(trips),
        tuple(carry),
        dict(excluded),
        affected,
        missing_months,
        unmapped,
    )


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
    recent = _recent_hour(drive, start)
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
        history = recent.history(number)
        if any(v.rentals is None or v.returns is None for v in history):
            issues["incomplete_history"].append(number)
        stations.append(
            StationState(
                number,
                assigned.get(number),
                capacity,
                inventory,
                bool(valid and number not in closed),
                usage_history=history,
            )
        )
    initial = NetworkSnapshot(
        start.replace(tzinfo=KST), tuple(stations), tuple(centers)
    )
    trips, carry, excluded, affected, missing_months, unmapped = _rides(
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
        # 서울의 자정 실측에도 거치대 수 초과 재고가 있다. 물리적 반납 상한은 미확인이다.
        return_limit=ReturnLimit.UNLIMITED,
        unmapped_local_trips=unmapped,
        recent_quality=recent.summary(points.index),
    )
