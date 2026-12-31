"""서울 사후 검증 전용. 정각 재고와 그 뒤 한 시간의 시민 거래만 대조한다."""

from collections import Counter, defaultdict
from datetime import datetime, time, timedelta

import pyarrow.parquet as pq

from ai_backend.features.registry import RENTAL_COUNTS
from ai_backend.storage.inputs import input_path

from ..adapters.seoul import _station_key, load_hourly_inventory
from ..engine.events import EventKind, Outcome


def magnitude(n):
    for limit, label in ((0, "0"), (2, "1-2"), (5, "3-5"), (9, "6-9"), (15, "10-15")):
        if abs(n) <= limit:
            return label
    return "16+"


class Hourly:
    """키는 (서울 대여소, 시작 시각). 시민 순반납만 기록하고 차량 작업은 제외한다."""

    def __init__(self):
        self.stock = {}
        self.net = Counter()
        self.missing = set()
        self.bad_hours = set()

    def residual(self, key, h):
        start = self.stock.get((key, h))
        end = self.stock.get((key, h + 1))
        if (
            start is None
            or end is None
            or h in self.bad_hours
            or (key, h) in self.missing
        ):
            return None
        return end - start - self.net[key, h]

    def sample(self, key, h):
        # 전후 1시간을 모두 확인해 자료가 없는 이웃을 잔차 0으로 보지 않는다.
        prev, r, nxt = (self.residual(key, i) for i in (h - 1, h, h + 1))
        if None in (prev, r, nxt):
            return None
        delta = self.stock[key, h + 1] - self.stock[key, h]
        large = (
            10 <= abs(r) <= 15
            and max(abs(prev), abs(nxt)) <= 2
            and (delta >= 10 if r > 0 else delta <= -10)
        )
        return (
            "delivery" if r > 0 else "pickup" if r < 0 else "flat",
            magnitude(r),
            large,
        )

    def snapshot(self, snapshot):
        at = snapshot.at
        if at.minute == 0:
            for s in snapshot.stations:
                if s.operating and s.inventory is not None:
                    self.stock[s.station_no, at.hour] = s.inventory

    def observe(self, step):
        if step.snapshot.at.hour or step.snapshot.at.minute:
            self.snapshot(step.snapshot)
        for e in step.events:
            if e.outcome == Outcome.APPLIED and e.kind in (
                EventKind.RENTAL,
                EventKind.RETURN,
            ):
                self.net[e.station_no, e.at.hour] += e.after - e.before


def historical(drive, day):
    result = Hourly()
    for at, stocks in load_hourly_inventory(drive, day).items():
        if at.date() == day:
            result.stock.update({(k, at.hour): v for k, v in stocks.items()})
    start = datetime.combine(day, time())
    path = input_path(drive, RENTAL_COUNTS) / f"{day:%Y-%m}.parquet"
    columns = ["station_no", "bucket_start_kst", "rental_count", "return_count"]
    if "usage_status" in pq.read_schema(path).names:
        columns.append("usage_status")
    frame = pq.read_table(
        path,
        columns=columns,
        filters=[
            ("bucket_start_kst", ">=", start),
            ("bucket_start_kst", "<", start + timedelta(days=1)),
        ],
    ).to_pandas()
    frame["station_no"] = frame.station_no.map(_station_key)
    if (
        frame.duplicated(["station_no", "bucket_start_kst"]).any()
        or not frame.bucket_start_kst.eq(frame.bucket_start_kst.dt.floor("10min")).all()
    ):
        raise ValueError("서울 실적의 중복 또는 10분 경계 오류")
    # 원본은 무거래 행이 생략된다. 명시적 결측과 도시 전체 누락은 제외한다.
    complete = frame[columns[2:4]].notna().all(axis=1)
    if "usage_status" in frame:
        complete &= frame.usage_status.eq("observed").fillna(False)
    for row in frame[~complete].itertuples():
        result.missing.add((row.station_no, row.bucket_start_kst.hour))
    observed = frame[complete]
    values = observed[columns[2:4]]
    if not ((values >= 0) & (values % 1 == 0)).all().all():
        raise ValueError("서울 시간대별 실적은 음수가 아닌 정수여야 합니다.")
    totals = observed.groupby("bucket_start_kst")[columns[2:4]].sum()
    valid = {at for at, r, b in totals.itertuples() if r > 0 and b > 0}
    result.bad_hours = {
        i // 6 for i in range(144) if start + timedelta(minutes=10 * i) not in valid
    }
    for row in observed.itertuples():
        result.net[row.station_no, row.bucket_start_kst.hour] += int(
            row.return_count
        ) - int(row.rental_count)
    return result


def compare(actual, simulated, zones):
    """두 자료가 모두 유효한 대여소·시간만 같은 분모에 올린다."""
    hist = Counter()
    common = Counter()
    stations = set()
    repeats = defaultdict(Counter)
    for key, center in sorted(zones.items()):
        for h in range(1, 22):
            pair = actual.sample(key, h), simulated.sample(key, h)
            if None in pair:
                continue
            common[center, h] += 1
            stations.add(key)
            for source, item in zip(("observed", "simulated"), pair, strict=True):
                direction, band, large = item
                hist[center, h, source, direction, band, large] += 1
                if large:
                    repeats[source][key] += 1
    if not common:
        raise ValueError("서울 정각 재고와 모의 결과의 공통 표본이 없습니다.")
    summary = {"station_hours": common.total(), "stations": len(stations)}
    for source in ("observed", "simulated"):
        counts = repeats[source]
        summary[source + "_large_stations"] = len(counts)
        summary[source + "_repeat_stations"] = sum(n >= 2 for n in counts.values())
        for direction in ("delivery", "pickup"):
            summary[source + "_" + direction] = sum(
                n
                for (_, _, s, d, _, large), n in hist.items()
                if large and s == source and d == direction
            )
    rows = [
        {
            "center": c,
            "hour": h,
            "source": src,
            "direction": d,
            "band": band,
            "large": large,
            "count": n,
            "station_hours": common[c, h],
            "per_1000": 1000 * n / common[c, h],
        }
        for (c, h, src, d, band, large), n in sorted(hist.items())
    ]
    return summary, rows
