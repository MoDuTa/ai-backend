"""Compute the comparison readouts from the same events as the replay maps."""

from itertools import accumulate
from math import ceil

from ..engine import EventKind, Outcome

SEOUL_COST_PER_KM = 379
LAST_MINUTE = 1440


class ReplayMetrics:
    def __init__(self, stations):
        self.active = {s["id"] for s in stations if s.get("operating")}
        # 요청, 실패, 고갈, 재고 확인, 승인 포인트, 주행거리(m)
        self.deltas = [[0] * 6 for _ in range(LAST_MINUTE + 1)]
        initial = [s["inventory"] for s in stations if s["id"] in self.active]
        self.deltas[0][2] = initial.count(0)
        self.deltas[0][3] = sum(n is not None for n in initial)
        self.distance_recorded = True

    def step(self, row):
        for event in row["events"]:
            delta = self.deltas[ceil(event["at"] / 60)]
            outcome = event["outcome"]
            if (
                event["kind"] == EventKind.RENTAL.name
                and not event.get("retry")
                and outcome != Outcome.UNKNOWN_INVENTORY
            ):
                delta[0] += 1
                delta[1] += outcome != Outcome.APPLIED
            if outcome == Outcome.APPLIED and event["station"] in self.active:
                before, after = event["before"], event["after"]
                delta[2] += int(after == 0) - int(before == 0)
                delta[3] += int(after is not None) - int(before is not None)
        for payment in row["payments"]:
            self.deltas[ceil(payment["at"] / 60)][4] += payment["approved"]
        distance = row.get("distance_m")
        if distance is None:
            self.distance_recorded = False
        elif type(distance) is not int or distance < 0:
            raise ValueError("구간 주행거리 기록을 확인할 수 없습니다.")
        else:
            self.deltas[ceil(row["until"] / 60)][5] += distance

    def frames(self, report):
        columns = [
            list(accumulate(values)) for values in zip(*self.deltas, strict=True)
        ]
        first = report["first_rental"]
        if (columns[0][-1], columns[1][-1]) != (first["attempts"], first["failures"]):
            raise ValueError("일별 대여 실패 합계와 재생 사건이 다릅니다.")
        episode_m = round(report["reward"]["seoul"]["distance_km"] * 1000)
        settlement = report.get("settlement") or {}
        midnight_m = episode_m - round(
            settlement.get("reward", {}).get("distance_km", 0) * 1000
        )
        if self.distance_recorded:
            if columns[5][-1] != midnight_m:
                raise ValueError("일별 주행거리 합계와 구간별 재생 기록이 다릅니다.")
        elif midnight_m:
            # Legacy records include total distance but no timestamped distance increments.
            columns[5] = [None] * LAST_MINUTE + [midnight_m]
            columns[5][0] = 0
        else:
            columns[5] = [0] * (LAST_MINUTE + 1)
        return list(zip(*columns, strict=True))
