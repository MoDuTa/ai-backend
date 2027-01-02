"""같은 날·시드에서 원 운행과 방향을 고정한다. 개인별 배열은 하루 비교 후 버린다."""

from datetime import timedelta
from itertools import chain

import numpy as np

from ..engine import EventKind, Outcome
from ..engine.citizens import SECONDS_PER_METER
from .day import ratio

RENT, RETURN = EventKind.RENTAL, EventKind.RETURN
DIRECTIONS = {"rental": RENT, "return": RETURN}
UNSEEN, PENDING, UNKNOWN, SUCCESS, FAILED = range(5)
PAIRS = ("BA", "CB", "DC", "ED", "FD", "GD", "FE", "GE", "FG")


DISTRICTS = ("동구", "중구", "서구", "유성구", "대덕구", "unknown")


class RequestIndex:
    """이월은 반납만, 외부 경계는 도시 내 방향만 원본 분모에 포함한다."""

    def __init__(self, data, *, carried_rental_retries=()):
        start = data.initial.at
        self.end = start + timedelta(days=1)
        stations = data.initial.by_station
        unique = {}
        for trip in chain(data.trips, data.carry_in):
            if unique.setdefault(trip.trip_id, trip) != trip:
                raise ValueError("원 운행 ID의 내용이 다릅니다.")
        self.index = {key: i for i, key in enumerate(unique)}
        self.centers = sorted({s.center_id or "unknown" for s in stations.values()})
        codes = {name: i for i, name in enumerate(self.centers)}
        self.group = {
            k: np.full(len(unique), -1, dtype=np.int32) for k in (RENT, RETURN)
        }
        for i, trip in enumerate(unique.values()):
            for kind, at, station in (
                (RENT, trip.start, trip.origin),
                (RETURN, trip.end, trip.destination),
            ):
                if start <= at < self.end and station in stations:
                    self.group[kind][i] = codes[
                        stations[station].center_id or "unknown"
                    ]
        self.original = None
        # 재시도 도착 시각은 오늘이지만 최초 대여는 전날 집계됐다.
        # 오늘의 대여 분모에서만 빼고, 실제 도착 사건과 이후 반납은 유지한다.
        self.carried_rental_retries = set()
        for key in carried_rental_retries:
            i = self.index[key]
            if self.group[RENT][i] >= 0:
                self.carried_rental_retries.add(i)
                self.group[RENT][i] = -1

    def locate(self, trips, originals, districts):
        """권역은 원 출발지·예정 반납지로만 붙인다. 시각과 장소는 유도 결과에서 가져오지 않는다."""
        codes = {d: i for i, d in enumerate(DISTRICTS)}
        self.original = {
            kind: np.zeros((len(self.index), 3), dtype=np.int64)
            for kind in DIRECTIONS.values()
        }
        for trip in trips:
            source = originals.get(trip.trip_id, trip)
            for kind, station, at in (
                (RENT, source.origin, source.start),
                (RETURN, source.destination, source.end),
            ):
                district = str(districts.get(station, "unknown")).split()[-1:] or [
                    "unknown"
                ]
                self.original[kind][self.index[trip.trip_id]] = (
                    codes.get(district[-1], codes["unknown"]),
                    at.hour,
                    int(at.timestamp() * 1000000),
                )


def _count(mask):
    return int(np.count_nonzero(mask))


class RequestSample:
    """최초 시도와 재탐색을 별도 열에 쓴다. 정책이 바꾼 도착지와 순서는 키에 쓰지 않는다."""

    def __init__(self, source: RequestIndex):
        self.source = source
        size = len(source.index)
        self.first = {k: np.zeros(size, dtype=np.uint8) for k in (RENT, RETURN)}
        self.retry = {k: np.zeros(size, dtype=np.uint8) for k in (RENT, RETURN)}
        self.seconds = np.zeros(size)
        self.meters = np.zeros(size)
        self.paid = np.zeros(size, dtype=np.int64)
        self.active = self.slots = 0
        self.opening_walks = np.empty(0)

    def collect_opening(self, opening, pending):
        """전날 수락한 이동의 오늘 몫만 반영한다. 완료된 반납은 새 요청으로 세지 않는다."""
        for move in pending:
            self._record_move(move, opening.at)
        # 이미 반납한 뒤 남은 보행은 운행 ID 없이 인계된다.
        self.opening_walks = np.array(
            [
                (min(end, self.source.end) - opening.at).total_seconds()
                for _, end, _ in opening.walks
            ]
        )

    def _record_move(self, move, start):
        i = self.source.index[move.trip_id]
        arrival = move.at + move.alternative.delay
        seconds = max(
            0, (min(arrival, self.source.end) - max(start, move.at)).total_seconds()
        )
        self.seconds[i] += seconds
        self.meters[i] += (
            move.alternative.meters * seconds / move.alternative.delay.total_seconds()
        )
        if arrival >= self.source.end:
            (self.retry if move.retry else self.first)[move.kind][i] = PENDING

    def collect(self, step):
        index, end = self.source.index, self.source.end
        self.active += len(step.plan.decision.actions)
        self.slots += len(step.snapshot.stations)
        for move in step.choices:
            if not move.accepted:
                continue
            self._record_move(move, move.at)
        for event in step.events:
            if event.kind is EventKind.TRUCK:
                continue
            i = index[event.event_id]
            dest = (self.retry if event.retry else self.first)[event.kind]
            carried_retry = (
                event.retry
                and event.kind is RENT
                and i in self.source.carried_rental_retries
            )
            if dest[i] or (self.source.group[event.kind][i] < 0 and not carried_retry):
                raise ValueError("중복 시도 또는 원본 요청 범위 밖의 사건입니다.")
            dest[i] = (
                UNKNOWN
                if event.outcome is Outcome.UNKNOWN_INVENTORY
                else SUCCESS
                if event.outcome is Outcome.APPLIED
                else FAILED
            )
            if event.post_walk_m:
                elapsed = min(
                    event.post_walk_m * SECONDS_PER_METER,
                    (end - event.at).total_seconds(),
                )
                self.seconds[i] += elapsed
                self.meters[i] += elapsed / SECONDS_PER_METER
        for payment in step.payments:
            self.paid[index[payment.trip_id]] += payment.approved

    def _resolved(self, kind):
        first, retry = self.first[kind], self.retry[kind]
        return (first >= SUCCESS) & ((retry == UNSEEN) | (retry >= SUCCESS))

    def _successful(self, kind):
        return (self.first[kind] == SUCCESS) | (self.retry[kind] == SUCCESS)

    def summary(self, report, *, original_masks=None):
        rows = {}
        for name, kind in DIRECTIONS.items():
            first = self.first[kind]
            # 이월 중인 이동은 자정 대기 건수와 보행 시간에는 남아도
            # 연속 비교의 방향별 원요청 분모에는 한 번만 들어간다.
            originals = (
                self.source.group[kind] >= 0
                if original_masks is None
                else original_masks[kind]
            )
            n = _count(originals)
            known = _count(first >= SUCCESS)
            failed = _count(first == FAILED)
            stats = report["first_" + name]
            if (known, failed, _count(first == UNKNOWN)) != (
                stats["attempts"],
                stats["failures"],
                stats["unknown_attempts"],
            ):
                raise ValueError("원본 요청과 당일 첫 시도 합계가 다릅니다.")
            rows[name] = {
                "original": n,
                "known": known,
                "failures": failed,
                "unknown": _count(first == UNKNOWN),
                "pending": _count(first == PENDING),
                "not_attempted": _count(originals & (first == UNSEEN)),
                "coverage": ratio(known, n),
                "failure_rate": ratio(failed, known),
            }
        resolved = self._resolved(RENT)
        abandoned = _count(resolved & ~self._successful(RENT))
        if abandoned != report["reward"]["seoul"]["abandonments"]:
            raise ValueError("원본 요청과 최종 대여 포기 합계가 다릅니다.")
        moved = self.seconds[self.seconds > 0]
        if self.opening_walks.size:
            moved = np.concatenate((moved, self.opening_walks))
        carried = float(self.opening_walks.sum())
        seconds = float(self.seconds.sum()) + carried
        meters = float(self.meters.sum()) + carried / SECONDS_PER_METER
        requests = _count(
            (self.source.group[RENT] >= 0) | (self.source.group[RETURN] >= 0)
        )
        return {
            **rows,
            "resolved_rentals": _count(resolved),
            "abandoned": abandoned,
            "abandonment_rate": ratio(abandoned, _count(resolved)),
            "active_slots": self.active,
            "slots": self.slots,
            "application_rate": ratio(self.active, self.slots),
            "requests": requests,
            "moved": int(moved.size),
            "extra_seconds": seconds,
            "extra_meters": meters,
            "seconds_per_request": ratio(seconds, requests),
            "meters_per_request": ratio(meters, requests),
            "mover_seconds_p95": float(np.percentile(moved, 95))
            if moved.size
            else None,
        }


def matched(candidate: RequestSample, baseline: RequestSample):
    """두 정책만 교차한다. 원 대여·반납 지점 관할로 묶어 이동 후에도 같은 센터에서 대조한다."""
    source = candidate.source
    if source is not baseline.source:
        raise ValueError("같은 날짜·시드의 원본 요청 인덱스가 필요합니다.")
    counts = {}
    centers = {}
    for name, kind in DIRECTIONS.items():
        a, b = candidate.first[kind], baseline.first[kind]
        both = (a >= SUCCESS) & (b >= SUCCESS)
        counts[name] = _count(both)
        counts[name + "_original"] = _count(source.group[kind] >= 0)
        counts[name + "_candidate_only"] = _count(a >= SUCCESS) - counts[name]
        counts[name + "_baseline_only"] = _count(b >= SUCCESS) - counts[name]
        group = source.group[kind][both]

        def grouped(mask):
            return np.bincount(mask, minlength=len(source.centers))

        totals = grouped(group)
        for side, values in (("candidate", a), ("baseline", b)):
            failed = values[both] == FAILED
            counts[name + "_" + side] = _count(failed)
            by_center = grouped(group[failed])
            for i, center in enumerate(source.centers):
                row = centers.setdefault(center, {})
                row[name] = int(totals[i])
                row[name + "_" + side] = int(by_center[i])

    # 대여 실패 후 재탐색 중이거나 재시도 재고를 모르면 포기를 확정하지 않는다.
    rentals = candidate._resolved(RENT) & baseline._resolved(RENT)
    counts["resolved_rentals"] = _count(rentals)
    completed = rentals & (source.group[RETURN] >= 0)
    for side, sample in (("candidate", candidate), ("baseline", baseline)):
        borrowed = sample._successful(RENT)
        counts[side + "_abandoned"] = _count(rentals & ~borrowed)
        # 미반납·보류는 성공도 확정된 포기도 아니다.
        completed &= ~borrowed | (sample._resolved(RETURN) & sample._successful(RETURN))
    counts["resolved_trips"] = _count(completed)
    for side, sample in (("candidate", candidate), ("baseline", baseline)):
        counts[side + "_completed"] = _count(completed & sample._successful(RENT))
        counts[side + "_points"] = int(sample.paid[completed].sum())
    return {"counts": counts, "centers": centers}
