"""서울 원본 운행 캐시에서 학습일 출발 건의 종료 시한을 검산한다."""

from datetime import date, timedelta


def check_inputs(day, data):
    """검증일에 끝나는 운행도 원 요청일에 귀속하고 전날 진행 건과 구분한다."""
    start = data.initial.at
    end = start + timedelta(days=1)
    if start.date() != day or start != start.replace(
        hour=0, minute=0, second=0, microsecond=0
    ):
        raise ValueError("서울 초기 재고의 기준일이 다릅니다.")
    ids = set()
    for trips, carry in ((data.trips, False), (data.carry_in, True)):
        for trip in trips:
            if trip.trip_id in ids:
                raise ValueError("서울 원본·이월 운행 ID 중복")
            ids.add(trip.trip_id)
            if carry:
                if not trip.start < start <= trip.end:
                    raise ValueError("서울 이월 운행 경계 오류")
            elif trip.origin in data.external and trip.start < start <= trip.end:
                continue
            elif not start <= (trip.requested_at or trip.start) <= trip.start < end:
                raise ValueError("서울 원 요청이 해당 날짜를 벗어납니다.")


def audit(roots, source):
    import numpy as np
    import pyarrow.parquet as pq

    from ..date_split import DateRole, load_registered_split

    days = load_registered_split("seoul").dates(DateRole.TRAIN)
    # 캐시의 정수 초는 KST 벽시각을 1970-01-01 기준으로 변환한 값이다.
    wanted = {(d - date(1970, 1, 1)).days for d in days}
    seen = set()
    counts = {}
    cross = 0
    remaining = {m: 0 for m in (60, 120, 180)}
    for month in sorted({d.strftime("%Y-%m") for d in days}):
        name = f"trips-v2-{month}-{source}.parquet"
        path = next((root / name for root in roots if (root / name).is_file()), None)
        if not path:
            raise FileNotFoundError(name)
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["start", "end", "origin", "destination"]
        ):
            start, end, a, b = (c.to_numpy() for c in batch.columns)
            day = start // 86400
            mask = np.isin(day, list(wanted)) & (end >= start) & (a > 0) & (b > 0)
            seen.update(np.unique(day[mask]).tolist())
            durations, n = np.unique((end - start)[mask], return_counts=True)
            for seconds, num in zip(durations.tolist(), n.tolist(), strict=True):
                counts[seconds] = counts.get(seconds, 0) + num
            after = (end - (day + 1) * 86400)[mask]
            cross += int((after >= 0).sum())
            for m in remaining:
                remaining[m] += int((after >= 60 * m).sum())
    if seen != wanted:
        raise ValueError("서울 학습일 운행 공백")
    times = sorted(counts)
    accum = np.cumsum([counts[t] for t in times])
    total = int(accum[-1])
    return {
        "source": source,
        "days": len(seen),
        "trips": total,
        "seconds": {
            q: times[np.searchsorted(accum, total * q / 100)] for q in (50, 90, 95, 99)
        },
        "over_minutes": {
            m: sum(n for s, n in counts.items() if s > 60 * m) for m in remaining
        },
        "midnight": cross,
        "remaining": remaining,
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    print(audit(args.roots, args.source))
