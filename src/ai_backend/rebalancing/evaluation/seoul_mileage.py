"""서울 학습일의 운행시간과 가상 이용자 배정에 관한 집계 전용 진단."""

import argparse
import csv
from collections import Counter
from datetime import date
from pathlib import Path

from ..date_split import load_registered_split
from ..engine.seoul_mileage import SeoulMileage
from ..regions import SEOUL, get_region


def summarize_riders(trips, seed, pool_size, *, frequent=False):
    profile = SeoulMileage(pool_size, frequent)
    # [대여, 반납) 구간을 사용한다. 중첩된 한 건은 앞선 운행 수와 무관하게 한 번 센다.
    latest = {}
    counts = Counter()
    durations = Counter()
    overlap = same = 0
    for trip in sorted(trips, key=lambda t: (t.start, t.trip_id)):
        rider = profile.rider(seed, trip.trip_id)
        counts[rider] += 1
        same += trip.origin == trip.destination
        seconds = (trip.end - trip.start).total_seconds()
        group = (
            "under_5"
            if seconds < 300
            else "through_60"
            if seconds <= 3600
            else "through_120"
            if seconds <= 7200
            else "over_120"
        )
        durations[group] += 1
        if seconds and rider in latest and trip.start < latest[rider]:
            overlap += 1
        latest[rider] = max(latest.get(rider, trip.end), trip.end)
    return {
        "seed": seed,
        "pool_size": pool_size,
        "frequent": frequent,
        "trips": sum(counts.values()),
        "unique_riders": len(counts),
        "repeat_riders": sum(n > 1 for n in counts.values()),
        "overlapping_trips": overlap,
        "same_station": same,
        **{
            key: durations[key]
            for key in ("under_5", "through_60", "through_120", "over_120")
        },
    }


def rider_rows(data, seed):
    if data.region != SEOUL:
        raise ValueError("서울 자료만 진단할 수 있습니다.")
    start = data.initial.at
    local = data.initial.by_station
    trips = [
        t for t in data.trips if t.start.date() == start.date() and t.origin in local
    ]
    yield {
        "day": start.date().isoformat(),
        **summarize_riders(trips, seed, 100_000, frequent=True),
    }
    for size in (50_000, 100_000, 250_000, 500_000):
        yield {"day": start.date().isoformat(), **summarize_riders(trips, seed, size)}


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("--days", type=date.fromisoformat, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    days = sorted(set(args.days))
    load_registered_split(SEOUL).require_training_days(days)
    area = get_region(SEOUL)
    inputs = area.inputs()
    rows = []
    for day in days:
        data = inputs.load_day(args.drive, day, area.directory("cache"))
        rows.extend(rider_rows(data, args.seed))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "riders.csv", rows)


if __name__ == "__main__":
    main()
