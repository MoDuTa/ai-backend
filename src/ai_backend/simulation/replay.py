"""지역별 운행·대여소 입력을 같은 지도 재생 형식으로 변환한다."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import pandas as pd

from ai_backend.features.regions import DAEJEON, SEOUL, regional_output
from ai_backend.preprocessing.station_transit_map import Snapshot

from . import DAY, EPOCH, daejeon, seoul
from .return_policy import PolicyTrace
from .road_routes import replay_roads


class DailyTrips(Protocol):
    """시작·종료는 KST 기준 초, 출발·도착 ID는 대여소 표의 인덱스와 같은 형식이다."""

    def __call__(
        self,
        drive: Path,
        day: date,
        cache: Path,
        /,
        *,
        months: dict[str, Path | None] | None = None,
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class ReplaySource:
    """Drive 루트에서 같은 지역의 기준판과 운행을 읽는다."""

    region: str
    first_day: date
    stations: Callable[[Path, date], tuple[Snapshot, pd.DataFrame]]
    daily_trips: DailyTrips
    # 기존 정각 재고 기반 기간 비교를 지원하는 입력만 명시한다.
    observations: Callable[[Path, date], pd.DataFrame] | None = None


_SOURCES = {
    DAEJEON: ReplaySource(
        DAEJEON, date(2026, 5, 4), daejeon.stations, daejeon.daily_trips
    ),
    SEOUL: ReplaySource(
        SEOUL, date(2022, 1, 1), seoul.stations, seoul.daily_trips, seoul.observations
    ),
}


def source_for(region: str) -> ReplaySource | None:
    source = _SOURCES.get(region)
    if source and source.region != region:
        raise ValueError("선택 지역과 등록된 운행 자료의 지역이 다릅니다.")
    return source


@dataclass
class ReplayInputs:
    region: str
    drive: Path
    first: date
    last: date
    snapshot: Snapshot
    points: pd.DataFrame
    # Retain the exact versioned local Parquet paths, including absent neighbors.
    months: dict[str, Path | None] = field(default_factory=dict)


def replay(
    drive: Path,
    day: date,
    cache: Path,
    trace: PolicyTrace | None = None,
    snapshot_day: date | None = None,
    *,
    region: str,
) -> dict:
    source = source_for(region)
    if source is None:
        raise ValueError(f"운행 재생을 지원하지 않는 지역입니다. {region}")
    road_cache = cache
    cache = regional_output(cache, region)
    if trace is None:
        if region == DAEJEON and snapshot_day is not None:
            snapshot, points = daejeon.stations(drive, day, snapshot_day=snapshot_day)
        else:
            snapshot, points = source.stations(drive, snapshot_day or day)
        trips = source.daily_trips(drive, day, cache)
    else:
        inputs = trace.inputs
        if inputs.region != region or inputs.drive != drive.resolve():
            raise ValueError(
                "정책 비교에 사용한 지역과 Drive에서만 재생할 수 있습니다."
            )
        if not inputs.first <= day <= inputs.last:
            raise ValueError("정책 재생은 비교 기간 안의 날짜를 선택하세요.")
        snapshot, points = inputs.snapshot, inputs.points
        trips = source.daily_trips(drive, day, cache, months=inputs.months)
    start = (day - EPOCH).days * DAY
    indices = {key: i for i, key in enumerate(points.index)}
    if trace is not None:
        flags = trips.id.map(trace.events_for)
        trips = trips.loc[flags != 0].copy()
        # A successful departure or an external arrival can have no other known
        # endpoint. Show a station event even when no route can be drawn.
        valid_route = (
            trips.origin.isin(indices)
            & trips.destination.isin(indices)
            & (trips.end >= trips.start)
        )
        depart_only = ~valid_route & flags.loc[trips.index].eq(PolicyTrace.DEPARTURE)
        return_only = ~valid_route & flags.loc[trips.index].eq(PolicyTrace.RETURN)
        trips.loc[depart_only, "end"] = trips.loc[depart_only, "start"]
        trips.loc[depart_only, "destination"] = trips.loc[depart_only, "origin"]
        trips.loc[return_only, "start"] = trips.loc[return_only, "end"]
        trips.loc[return_only, "origin"] = trips.loc[return_only, "destination"]
    linked = (
        snapshot.linked_trips(trips)
        if isinstance(snapshot, daejeon.TashuSnapshot)
        else trips.origin.isin(indices) & trips.destination.isin(indices)
    )
    mapped = trips[linked & (trips.end >= trips.start)].copy()
    mapped["origin"] = mapped.origin.map(indices)
    mapped["destination"] = mapped.destination.map(indices)
    mapped[["start", "end"]] -= start
    mapped = mapped.sort_values("start")
    display = mapped[["start", "end", "origin", "destination"]].to_numpy().tolist()
    offers = []
    if trace is not None:
        for leg, trip_id, events in zip(display, mapped.id, flags.loc[mapped.index]):
            if trip_id in trace.diversions and events == PolicyTrace.RETURN:
                leg.append(
                    "transit"
                )  # External arrival followed by an accepted detour.
            elif trip_id in trace.diversions:
                leg.append("through")  # No return at the originally intended station.
            elif events == PolicyTrace.RETURN:
                leg.append("return_only")
            elif events == PolicyTrace.DEPARTURE:
                leg.append("departure_only")
        for move in trace.diversions.values():
            if move.offered_at < start + DAY and move.arrived_at >= start:
                display.append(
                    [
                        move.offered_at - start,
                        move.arrived_at - start,
                        indices[move.planned_station],
                        indices[move.target],
                        "detour",
                    ]
                )
        display.sort(key=lambda leg: leg[0])
        for accepted, decisions in ((True, trace.diversions), (False, trace.declined)):
            for trip_id, move in decisions.items():
                if start <= move.offered_at < start + DAY:
                    seconds = move.offered_at - start
                    offers.append(
                        {
                            "trip": str(trip_id),
                            "time": f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}",
                            "planned": f"{points.at[move.planned_station, 'station_name']} ({move.planned_station})",
                            "target": f"{points.at[move.target, 'station_name']} ({move.target})",
                            "extra": move.arrived_at - move.offered_at,
                            "decision": "수락" if accepted else "거절",
                        }
                    )
        offers.sort(key=lambda row: row["time"])
    station_rows = [
        [
            key if isinstance(key, str) else int(key),
            str(row.station_name),
            row.latitude,
            row.longitude,
        ]
        for key, row in points.iterrows()
    ]
    roads = (
        replay_roads(road_cache, day, snapshot.basis_date, station_rows, display)
        if region == SEOUL and trace is None
        else {}
    )
    return {
        "region": region,
        "warning": trips.attrs.get("warning", ""),
        "snapshot_month": snapshot.basis_date.strftime("%Y-%m"),
        "snapshot_published_on": snapshot.published_on.isoformat()
        if snapshot.published_on
        else "미확인",
        "stations": station_rows,
        "trips": display,
        "mapped_trips": len(mapped),
        "offers": offers,
        "excluded": len(trips) - len(mapped),
        **roads,
    }
