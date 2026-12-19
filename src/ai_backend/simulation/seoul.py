"""Read Seoul trip endpoints and hourly inventory in local Seoul time."""

import hashlib
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features.registry import STATION_SNAPSHOTS
from ai_backend.preprocessing.rental_10min import csv_streams, read_chunks, source_month
from ai_backend.preprocessing.station_transit_map import Snapshot, bike_snapshots
from ai_backend.simulation.return_policy import PolicyTrace
from ai_backend.storage.inputs import input_path

HISTORY = Path("raw/bike/seoul/rental_history")
INVENTORY = Path("processed/bike/seoul/inventory")
DAY = 86400
EPOCH = date(1970, 1, 1)
COLUMNS = ("id", "start", "end", "origin", "destination")


@dataclass
class ReplayInputs:
    first: date
    last: date
    snapshot: Snapshot
    points: pd.DataFrame
    # Retain the exact versioned local Parquet paths, including absent neighbors.
    months: dict[str, Path | None] = field(default_factory=dict)


def stations(drive: Path, day: date) -> tuple[Snapshot, pd.DataFrame]:
    snapshots = bike_snapshots(input_path(drive, STATION_SNAPSHOTS), day)
    if not snapshots:
        raise ValueError(f"{day} 이전에 공개된 대여소 기준판이 없습니다.")
    snapshot = max(snapshots, key=lambda s: s.basis_date)
    frame = snapshot.points.copy()
    frame["station_no"] = frame.station_no.astype(int)
    return snapshot, frame.set_index("station_no")


def trip_month(drive: Path, month: str, cache: Path) -> Path | None:
    """Cache only the selected month. A failed download never publishes a partial file."""
    directory = input_path(drive, HISTORY) / month[:4]
    paths = sorted(
        p
        for p in directory.glob("*")
        if p.suffix.lower() == ".zip"
        or (p.suffix.lower() == ".csv" and source_month(p.name, {month}))
    )
    if not paths:
        return None
    signature = [
        (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths
    ]
    key = hashlib.sha256(repr(signature).encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"trips-v2-{month}-{key}.parquet"
    if output.is_file():
        return output
    schema = pa.schema(
        [(column, pa.int64()) for column in COLUMNS] + [("bike_no", pa.string())]
    )
    found = False
    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "trips.parquet"
        with pq.ParquetWriter(staged, schema) as writer:
            for _, stream in csv_streams(paths, months={month}, require_months=False):
                found = True
                for chunk in read_chunks(stream, 100_000, include_bike_no=True):
                    data = {}
                    for col, event in (("start", "rental"), ("end", "return")):
                        times = pd.to_datetime(
                            chunk[f"{event}_time"].str.strip(),
                            format="ISO8601",
                            errors="coerce",
                        )
                        data[col] = (
                            times.astype("datetime64[s]")
                            .astype("int64")
                            .where(times.notna(), -1)
                        )
                    for col, event in (("origin", "rental"), ("destination", "return")):
                        ids = chunk[f"{event}_station_no"].str.strip()
                        data[col] = (
                            pd.to_numeric(
                                ids.where(ids.str.fullmatch(r"[0-9]{1,9}")),
                                errors="coerce",
                            )
                            .fillna(-1)
                            .astype("int64")
                        )
                    data["id"] = (
                        int(month.replace("-", "")) << 32
                    ) + chunk.index.to_numpy()
                    rows = pd.DataFrame(data)
                    rows["bike_no"] = (
                        chunk.bike_no.str.strip().fillna("")
                        if "bike_no" in chunk
                        else ""
                    )
                    rows.loc[rows.end < rows.start, "end"] = -1
                    writer.write_table(
                        pa.Table.from_pandas(
                            rows.loc[rows.start >= 0],
                            schema=schema,
                            preserve_index=False,
                        )
                    )
        if not found:
            return None
        if signature != [
            (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths
        ]:
            raise ValueError(
                "읽는 동안 원본 대여 이력이 변경됐습니다. 다시 실행해 주세요."
            )
        os.replace(staged, output)
    return output


def _extra_returns(rentals: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Keep unmatched copies in the return-month CSV, preserving multiplicity in each source."""
    if rentals.empty or returns.empty:
        return returns
    fields = ["start", "end", "origin", "destination", "bike_no"]
    available = defaultdict(Counter)
    for *endpoints, bike in rentals[fields].itertuples(index=False, name=None):
        available[tuple(endpoints)][bike] += 1

    unmatched = []
    for idx, *endpoints, bike in returns[fields].itertuples(name=None):
        group = available.get(tuple(endpoints))
        if group and group[bike]:
            group[bike] -= 1
        else:
            unmatched.append((idx, group, bike))

    # Match incomplete bike identifiers only after all exact IDs have had priority.
    keep = []
    for idx, group, bike in unmatched:
        if group:
            match = (
                "" if bike else next((key for key, count in group.items() if count), "")
            )
            if group[match]:
                group[match] -= 1
                continue
        keep.append(idx)
    return returns.loc[keep]


def daily_trips(
    drive: Path, day: date, cache: Path, *, months: dict[str, Path | None] | None = None
) -> pd.DataFrame:
    if months is None:
        months = {}

    def source_for(month: str) -> Path | None:
        if month not in months:
            months[month] = trip_month(drive, month, cache)
        path = months[month]
        if path is not None and not path.is_file():
            raise ValueError(
                f"{month} 비교에 사용한 운행 캐시가 없습니다. 정책 비교를 다시 실행하세요."
            )
        return path

    month = day.strftime("%Y-%m")
    current = source_for(month)
    if current is None:
        raise ValueError(f"{month} 서울 대여 이력 원본이 없습니다.")
    first = day.replace(day=1)
    following = (first + timedelta(days=32)).replace(day=1)
    previous = (first - timedelta(days=1)).strftime("%Y-%m")
    prior = source_for(previous)
    start = (day - EPOCH).days * DAY
    day_filters = [
        [("start", ">=", start), ("start", "<", start + DAY)],
        [("start", "<", start), ("end", ">=", start)],
    ]
    month_start = (first - EPOCH).days * DAY
    next_start = (following - EPOCH).days * DAY
    source = pq.read_table(current, filters=day_filters).to_pandas()
    current_rentals = source[source.start >= month_start]
    carry_in = source[source.start < month_start]
    frames = [current_rentals]
    if prior is not None:
        # Every earlier rental still active today comes from the previous source when available.
        prev_rentals = pq.read_table(
            prior, filters=[("start", "<", month_start), ("end", ">=", start)]
        ).to_pandas()
        frames.append(prev_rentals)
        carry_in = _extra_returns(prev_rentals, carry_in)
    frames.append(carry_in)

    # A trip present only in the return file must also be visible on its departure day.
    # Restrict the Parquet scan to trips that cross this boundary and started by day's end.
    later = source_for(following.strftime("%Y-%m"))
    if later is not None:
        carry_out = pq.read_table(
            later,
            filters=[
                ("start", ">=", month_start),
                ("start", "<", start + DAY),
                ("end", ">=", next_start),
            ],
        ).to_pandas()
        frames.append(
            _extra_returns(
                current_rentals[current_rentals.end >= next_start], carry_out
            )
        )
    trips = pd.concat(frames, ignore_index=True).loc[:, list(COLUMNS)]
    if not (trips.start >= start).any():
        raise ValueError(
            f"{day}에 시작한 대여 기록이 없어 당일 수요를 확인할 수 없습니다."
        )
    return trips


def observations(drive: Path, day: date) -> pd.DataFrame:
    path = input_path(drive, INVENTORY) / f"{day:%Y-%m}.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["observed_at_kst", "station_no", "stock_count"])
    start = datetime.combine(day, time())
    frame = pq.read_table(
        path,
        columns=["observed_at_kst", "station_no", "stock_count"],
        filters=[
            ("observed_at_kst", ">=", start),
            ("observed_at_kst", "<", start + timedelta(days=1)),
        ],
    ).to_pandas()
    frame["station_no"] = pd.to_numeric(frame.station_no, errors="coerce")
    return frame.dropna().loc[lambda f: f.stock_count >= 0]


def replay(
    drive: Path,
    day: date,
    cache: Path,
    trace: PolicyTrace | None = None,
    snapshot_day: date | None = None,
) -> dict:
    if trace is None:
        snapshot, points = stations(drive, snapshot_day or day)
        trips = daily_trips(drive, day, cache)
    else:
        inputs = trace.inputs
        if not inputs.first <= day <= inputs.last:
            raise ValueError("정책 재생은 비교 기간 안의 날짜를 선택하세요.")
        snapshot, points = inputs.snapshot, inputs.points
        trips = daily_trips(drive, day, cache, months=inputs.months)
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
    mapped = trips[
        trips.origin.isin(indices)
        & trips.destination.isin(indices)
        & (trips.end >= trips.start)
    ].copy()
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
    return {
        "snapshot_month": snapshot.basis_date.strftime("%Y-%m"),
        "snapshot_published_on": snapshot.published_on.isoformat(),
        "stations": [
            [int(key), str(row.station_name), row.latitude, row.longitude]
            for key, row in points.iterrows()
        ],
        "trips": display,
        "mapped_trips": len(mapped),
        "offers": offers,
        "excluded": len(trips) - len(mapped),
    }
