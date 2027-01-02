"""두 도시의 자정 이전 6칸을 시간순으로 조립한다. 사후 추정 자료는 조회하지 않는다."""

from collections import Counter, defaultdict

import pandas as pd

from ..contracts import Usage

OFFSETS = (3600, 3000, 2400, 1800, 1200, 600)


def _count(value):
    if pd.isna(value):
        return None
    if int(value) != value or value < 0:
        raise ValueError("직전 실적은 음수가 아닌 정수여야 합니다.")
    return int(value)


class RecentHour:
    def __init__(self, end):
        self.end = end
        self.slots = defaultdict(dict)
        self.missing_months = []
        self.estimated = set()

    def add(self, frame, key):
        for row in frame.itertuples(index=False):
            number = key(row.station_no)
            at = row.bucket_start_kst
            seconds = (self.end - at).total_seconds()
            slots = self.slots[number]
            if seconds not in OFFSETS or seconds in slots or at != at.floor("10min"):
                raise ValueError(f"직전 실적의 10분 경계 또는 중복 오류: {number} {at}")
            # 기본 원본에는 상태 열이 없다. 상태가 명시된 경우 추정치를 실측으로 승격하지 않는다.
            v4 = hasattr(row, "status_v4")
            status = row.status_v4 if v4 else getattr(row, "usage_status", "observed")
            if v4 and getattr(row, "usage_status", status) != status:
                raise ValueError("최근 거래와 V4 상태가 다릅니다.")
            if status == "estimated_zero":
                self.estimated.add((number, seconds))
                slots[seconds] = Usage()
            elif status == "observed":
                slots[seconds] = Usage(
                    _count(row.rental_count_v4 if v4 else row.rental_count),
                    _count(row.return_count_v4 if v4 else row.return_count),
                )
            elif status == "unknown":
                slots[seconds] = Usage()
            else:
                raise ValueError(f"실시간 실적에 사용할 수 없는 상태: {status}")

    def history(self, number):
        slots = self.slots.get(number, {})
        return tuple(slots[sec] if sec in slots else Usage() for sec in OFFSETS)

    def summary(self, numbers):
        counts = Counter()
        for number in numbers:
            slots = self.slots.get(number, {})
            for sec in OFFSETS:
                usage = slots.get(sec)
                if usage is None:
                    counts["absent"] += 1
                elif (number, sec) in self.estimated:
                    counts["estimated_zero"] += 1
                elif usage.rentals is None or usage.returns is None:
                    counts["incomplete"] += 1
                elif usage.rentals == usage.returns == 0:
                    counts["observed_zero"] += 1
                else:
                    counts["observed"] += 1
        return {"missing_months": self.missing_months, "slots": dict(counts)}
