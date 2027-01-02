"""타슈 건별 운행을 대여소별 10분 실적과 대조하고 자정 경계의 이동 수량을 검증한다."""

import argparse
import json
import os
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

from ai_backend.core.paths import DAEJEON
from ai_backend.core.settings import SIMULATION_CACHE
from ai_backend.features.regions import regional_output
from ai_backend.simulation import DAY, EPOCH, daejeon

from ..contracts import NetworkSnapshot, StationState
from ..engine import ReturnLimit, Trip
from ..engine.operating import rental_allowed
from ..regions import TASHU_RACKS, TASHU_STOCK
from .base import CityDay
from .recent import RecentHour

KST = timezone(timedelta(hours=9))


def _rides(frame, linked, day):
    """두 지점이 전월 기준판에 연결된 운행만 내부 요청으로 사용한다."""
    start = (day - EPOCH).days * DAY
    midnight = datetime.combine(day, time(), KST)
    trips, carry = [], []
    for key, depart, arrive, origin, dest in frame.loc[linked].itertuples(
        index=False, name=None
    ):
        trip = Trip(
            str(key),
            midnight + timedelta(seconds=depart - start),
            midnight + timedelta(seconds=arrive - start),
            origin,
            dest,
        )
        (carry if depart < start else trips).append(trip)
    return tuple(trips), tuple(carry), int((~linked).sum())


def _previous_hour(drive: Path, day: date, publication: dict) -> RecentHour:
    """자정 이전 6칸만 사용한다. 기록이 없는 칸은 관측 0건으로 채우지 않는다."""
    end = pd.Timestamp(day)
    hour = RecentHour(end)
    previous = day - timedelta(days=1)
    month = previous.strftime("%Y-%m")
    if month not in publication["outputs"]:
        hour.missing_months.append(month)
        return hour
    # 게시가 확인된 파일의 누락·체크섬 오류는 단순한 실적 공백으로 숨기지 않는다.
    table = daejeon.monthly_counts(drive, previous, publication=publication)
    start = end - pd.Timedelta(hours=1)
    rows = table.loc[table.bucket_start_kst.between(start, end, inclusive="left")]
    hour.add(rows, str)
    return hour


def load_experiment_day(drive: Path, day: date, cache: Path) -> CityDay:
    """타슈 정책 실험 전용 초기 상태. 전날 출발한 자전거는 별도 이동 수량으로 센다."""
    snapshot, points = daejeon.stations(drive, day)
    with daejeon.rental_publication(drive) as publication:
        recent = _previous_hour(drive, day, publication)
        initial = NetworkSnapshot(
            datetime.combine(day, time(), KST),
            tuple(
                StationState(
                    key,
                    None,
                    TASHU_RACKS,
                    TASHU_STOCK,
                    True,
                    usage_history=recent.history(key),
                )
                for key in sorted(points.index)
            ),
        )
        data = _build_day(
            drive,
            day,
            cache,
            initial,
            ReturnLimit.RACKS,
            snapshot,
            points,
            publication=publication,
        )
        return replace(data, recent_quality=recent.summary(points.index))


def operating_capacities(day, points, model_ids, capacities):
    """운영일 시작 월에 고정한 전월 기준판으로 K와 실행 근거를 만든다."""
    import json
    from hashlib import sha256

    from ..engine.operating import operating_basis
    from ..regions import TASHU_DEPOT, _capacity_table

    def digest(obj):
        return sha256(
            json.dumps(obj, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    month = day.strftime("%Y-%m")
    table = _capacity_table(capacities)
    if (
        set(model_ids) != set(points.index)
        or len(set(model_ids.values())) != len(model_ids)
        or any(not isinstance(k, str) or not k.strip() for k in model_ids.values())
    ):
        raise ValueError("대전 전월 기준판 내부 ID가 누락 또는 중복됐습니다.")
    if isinstance(next(iter(table.values())), dict):
        rows = table.get(month)
        if not rows or set(rows) != set(model_ids.values()):
            raise ValueError(
                f"{month} 대전 전체 지점의 내부 ID별 선정된 K가 필요합니다."
            )
        selected = {key: rows[value] for key, value in model_ids.items()}
        plan = digest(["monthly-id-v1", table])
    else:
        if set(table) != set(points.index):
            raise ValueError("대전 전체 지점의 선정된 K가 필요합니다.")
        selected = table
        # 외부 번호가 같아도 내부 ID가 바뀌면 같은 고정 표로 간주하지 않는다.
        plan = digest(["fixed-v1", table, model_ids])
    locations = sorted(
        (key, model_ids[key], float(row.latitude), float(row.longitude))
        for key, row in points.iterrows()
    )
    return selected, {
        "month": month,
        "plan": plan,
        "snapshot": digest([month, locations]),
        "stations": operating_basis(
            StationState(key, TASHU_DEPOT, size, 0, True)
            for key, size in selected.items()
        ),
    }


def load_operating_day(drive, day, cache, *, capacities, dj=5, opening=None):
    """고정한 전월 기준판으로 D 01시~D+1 01시를 읽는다. K는 외부 선정값만 받는다."""
    if type(dj) is not int or dj not in (3, 5, 7):
        raise ValueError("DJ-A/B/C 재고가 필요합니다.")
    snapshot, points = daejeon.stations(drive, day)
    capacities, evidence = operating_capacities(
        day, points, snapshot.model_ids, capacities
    )
    start = (day - EPOCH).days * DAY + 3600
    stop = start + DAY
    months = {}
    frames = []
    with daejeon.rental_publication(drive) as publication:
        for offset in (0, 1):
            date_key = day + timedelta(days=offset)
            frame = daejeon.daily_trips(
                drive, date_key, cache, months=months, publication=publication
            )
            if frame.attrs.get("warning"):
                raise ValueError(frame.attrs["warning"])
            if offset:
                frame = frame.loc[
                    frame.start.between(stop - 3600, stop, inclusive="left")
                ]
            else:
                frame = frame.loc[(frame.start >= start) | (frame.end >= start)]
            frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if frame.id.duplicated().any():
        raise ValueError("대전 운영일 운행 ID 중복")
    linked = snapshot.linked_trips(frame)
    trips, carry, unmapped = _rides(frame, linked, day)
    # _rides의 자정 기준 분리를 운영일 격자에 맞춘다. 01시 정각 반납은 이월한다.
    first = datetime.combine(day, time(1), KST)
    carry = (*carry, *(t for t in trips if t.start < first))
    requested = tuple(t for t in trips if t.start >= first)
    eligible = tuple(t for t in requested if rental_allowed(t.start))
    if not eligible:
        raise ValueError("운영일의 대여 가능 요청이 없습니다.")
    return CityDay(
        region=DAEJEON,
        basis_month=snapshot.basis_date.strftime("%Y-%m"),
        initial=NetworkSnapshot(
            first,
            tuple(
                StationState(key, None, capacities[key], dj, True)
                for key in sorted(points.index)
            ),
        ),
        locations={
            key: (row.latitude, row.longitude) for key, row in points.iterrows()
        },
        trips=eligible,
        carry_in=tuple(t for t in carry if rental_allowed(t.start)),
        external=frozenset(),
        issues={},
        excluded={"unmapped": unmapped, "closed": len(requested) - len(eligible)},
        unmapped_local_trips=int((~linked & frame.start.ge(start)).sum()),
        affected_trips=0,
        missing_history_months=(),
        districts=points.district.dropna().to_dict(),
        return_limit=ReturnLimit.UNLIMITED,
        opening=opening,
        capacity_evidence=evidence,
    )


def load_daejeon_day(
    drive: Path,
    day: date,
    cache: Path,
    *,
    initial: NetworkSnapshot,
    return_limit: ReturnLimit,
) -> CityDay:
    """검증자가 별도로 제공한 초기 상태만 허용한다. 실측이 없는 지점에 기본값을 채우지 않는다."""
    if initial.at.utcoffset() != timedelta(hours=9) or initial.at != datetime.combine(
        day, time(), KST
    ):
        raise ValueError("타슈 초기 상태는 재생일 자정이어야 합니다.")
    snapshot, points = daejeon.stations(drive, day)
    return _build_day(drive, day, cache, initial, return_limit, snapshot, points)


def _build_day(
    drive, day, cache, initial, return_limit, snapshot, points, *, publication=None
):
    if set(initial.by_station) != set(points.index):
        raise ValueError("타슈 초기 상태와 전월 기준판의 대여소가 다릅니다.")
    if any(s.capacity <= 0 or s.inventory is None for s in initial.stations):
        raise ValueError("타슈 초기 재고와 거치대 수를 명시해야 합니다.")
    frame = daejeon.daily_trips(drive, day, cache, publication=publication)
    if frame.attrs.get("warning"):
        raise ValueError(frame.attrs["warning"])
    linked = snapshot.linked_trips(frame)
    trips, carry, excluded = _rides(frame, linked, day)
    start = (day - EPOCH).days * DAY
    if not trips:
        raise ValueError("기준판과 연결되는 당일 타슈 운행이 없습니다.")
    return CityDay(
        region=DAEJEON,
        basis_month=snapshot.basis_date.strftime("%Y-%m"),
        initial=initial,
        locations={
            key: (row.latitude, row.longitude) for key, row in points.iterrows()
        },
        trips=trips,
        carry_in=carry,
        external=frozenset(),
        issues={},
        excluded={"unmapped": excluded},
        unmapped_local_trips=int(
            (
                ~linked & frame["start"].between(start, start + DAY, inclusive="left")
            ).sum()
        ),
        affected_trips=sum(
            not initial.by_station[t.origin].operating
            or not initial.by_station[t.destination].operating
            for batch in (trips, carry)
            for t in batch
        ),
        missing_history_months=(),
        districts=points.district.dropna().to_dict(),
        return_limit=return_limit,
    )


def _check_counts(drive, day, frame, publication):
    """지도에 연결하지 못한 운행도 원본 대조에는 포함한다."""
    table = daejeon.monthly_counts(drive, day, publication=publication)
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    keys = ["station_no", "bucket_start_kst"]
    expected = table.loc[
        table.bucket_start_kst.between(start, end, inclusive="left")
    ].set_index(keys)
    if expected.empty or not expected.index.is_unique:
        raise ValueError("타슈 10분 실적이 없거나 키가 중복되었습니다.")
    counts = {}
    for column, station, stamp in (
        ("rental_count", "origin", "start"),
        ("return_count", "destination", "end"),
    ):
        times = pd.to_datetime(frame[stamp], unit="s")
        events = pd.DataFrame(
            {"station_no": frame[station], "bucket_start_kst": times.dt.floor("10min")}
        )
        counts[column] = (
            events.loc[times.between(start, end, inclusive="left")].groupby(keys).size()
        )
    actual = pd.DataFrame(counts).fillna(0).astype("int64")
    if (
        len(expected) != len(actual)
        or not actual.eq(expected[list(counts)].reindex(actual.index))
        .fillna(False)
        .all()
        .all()
    ):
        raise ValueError("타슈 운행과 대여소별 10분 대여·반납 실적이 다릅니다.")
    return len(actual)


def audit_day(drive: Path, day: date, cache: Path = SIMULATION_CACHE) -> dict:
    snapshot, points = daejeon.stations(drive, day)
    with daejeon.rental_publication(drive) as publication:
        events = daejeon.daily_events(
            drive, day, regional_output(cache, DAEJEON), publication=publication
        )
        checked = _check_counts(drive, day, events, publication)
    frame = daejeon.complete_trips(events)
    linked = snapshot.linked_trips(frame)
    trips, carry, excluded = _rides(frame, linked, day)
    stop = datetime.combine(day + timedelta(days=1), time(), KST)
    returns = sum(t.end < stop for group in (carry, trips) for t in group)
    # 다음 자정에 정확히 반납하는 건도 다음 날 첫 사건이다.
    outgoing = int(frame.loc[linked, "end"].ge((day - EPOCH).days * DAY + DAY).sum())
    if len(carry) + len(trips) != returns + outgoing:
        raise ValueError("타슈 운행의 자정 경계 수량이 일치하지 않습니다.")
    return {
        "region": DAEJEON,
        "date": day.isoformat(),
        "basis_month": snapshot.basis_date.strftime("%Y-%m"),
        "stations": len(points),
        "checked_station_buckets": checked,
        "excluded_unmapped": excluded,
        "carry_in": len(carry),
        "rentals": len(trips),
        "returns": returns,
        "carry_out": outgoing,
        "observed_midnight_inventory": None,
        "observed_rack_count": None,
        "warning": frame.attrs.get("warning"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    if not args.drive_root:
        parser.error("--drive-root 또는 MODUTA_DRIVE_ROOT가 필요합니다.")
    print(
        json.dumps(audit_day(args.drive_root, args.date), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
