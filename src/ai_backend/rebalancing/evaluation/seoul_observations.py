"""서울 학습일의 정책 입력 진단. 원시 지점 행을 보관하지 않고 열별로 누적한다."""

from collections import Counter

import numpy as np

from ..contracts.independent import HistoricalMileageView, MileageView
from ..joint_policy import ActionSpace
from ..observations import (
    E0A_WIDTH,
    HISTORY_WIDTH,
    TRUCK_WIDTH,
    SlotLayout,
    encode_mileage,
    encode_observation,
    state_schema,
)


class Moments:
    """회차별 평균 및 편차제곱합을 합쳐 장기간 누적 시 상수 열의 오차를 줄인다."""

    def __init__(self, width):
        self.columns, _, validity = state_schema(width)
        self.indices = [self.columns.index(c) for c in validity]
        self.samples = 0
        self.n = np.zeros(width, dtype=np.int64)
        self.mean = np.zeros(width)
        self.m2 = np.zeros(width)
        self.lo = np.full(width, np.inf)
        self.hi = np.full(width, -np.inf)

    def update(self, rows):
        if not len(rows):
            return
        self.samples += len(rows)
        valid = rows[:, self.indices] > 0
        # 이웃은 있으나 최근 이용량이 없을 때는 -1이 들어 있다.
        if len(self.columns) in (E0A_WIDTH, HISTORY_WIDTH):
            valid[:, 22:] &= rows[:, 22:] >= 0
        count = valid.sum(axis=0)
        avg = np.where(valid, rows, 0).sum(axis=0, dtype=float) / np.maximum(count, 1)
        delta = avg - self.mean
        weight = count / np.maximum(self.n + count, 1)
        self.m2 += (
            np.square(np.where(valid, rows - avg, 0)).sum(axis=0)
            + delta**2 * self.n * weight
        )
        self.mean += delta * weight
        self.n += count
        self.lo = np.minimum(self.lo, np.where(valid, rows, np.inf).min(axis=0))
        self.hi = np.maximum(self.hi, np.where(valid, rows, -np.inf).max(axis=0))

    def rows(self):
        for i, name in enumerate(self.columns):
            n = int(self.n[i])
            yield {
                "column": name,
                "samples": self.samples,
                "valid": n,
                "missing_rate": 1 - n / self.samples if self.samples else None,
                "mean": float(self.mean[i]) if n else None,
                "variance": float(self.m2[i] / n) if n else None,
                "minimum": float(self.lo[i]) if n else None,
                "maximum": float(self.hi[i]) if n else None,
                "constant": bool(self.lo[i] == self.hi[i]) if n > 1 else None,
            }


class SeoulObservations:
    def __init__(self, holidays):
        self.holidays = frozenset(holidays)
        self.groups = {
            (policy, scope): Moments(width)
            for policy, width in (
                ("E0-A", E0A_WIDTH),
                ("E0-A-28", HISTORY_WIDTH),
                ("T", TRUCK_WIDTH),
            )
            for scope in ("active", "choice")
        }
        self.slots = Counter()
        self.neighborhood = Neighborhood()

    def collect(self, state):
        if state.region != "seoul":
            raise ValueError("서울 정책 관측만 진단합니다.")
        layout = SlotLayout.union([state.snapshot])
        view = MileageView.from_input(state)
        mileage = encode_mileage(view, layout, holidays=self.holidays)
        history = encode_mileage(
            HistoricalMileageView.from_input(state), layout, holidays=self.holidays
        )
        self.neighborhood.collect(state.snapshot)
        truck = encode_observation(
            state, layout=layout, state_width=TRUCK_WIDTH, holidays=self.holidays
        )
        for label, space, city in (
            ("E0-A", ActionSpace.MILEAGE, mileage),
            ("E0-A-28", ActionSpace.MILEAGE, history),
            ("T", ActionSpace.TRUCK, truck),
        ):
            self.slots[label] += len(city.active)
            choices = space.masks(city).reshape(-1, space.width).sum(axis=1) > 1
            values = city.joined()
            self.groups[label, "active"].update(values[city.active])
            self.groups[label, "choice"].update(values[city.active & choices])

    def rows(self):
        for (policy, scope), stats in self.groups.items():
            for row in stats.rows():
                yield dict(policy=policy, scope=scope, slots=self.slots[policy], **row)


class Neighborhood:
    """시민 후보와 독립적인 반경 진단. 슬롯별로 재고가 확인되는 지점만 센다."""

    radii = (200, 300, 500)

    def __init__(self):
        self.options = None
        self.missing = 0
        self.hist = {r: Counter() for r in self.radii}

    def collect(self, snapshot):
        if self.options is None:
            return
        active = {
            s.station_no
            for s in snapshot.stations
            if s.operating and s.inventory is not None and s.capacity > 0
        }
        for key in active:
            if key not in self.options:
                self.missing += 1
                continue
            counts = [0, 0, 0]
            for other in self.options[key]:
                if (
                    other.station_no in active
                    and other.station_no != key
                    and other.meters <= 500
                ):
                    counts[0] += other.meters <= 200
                    counts[1] += other.meters <= 300
                    counts[2] += 1
            for r, n in zip(self.radii, counts, strict=True):
                self.hist[r][n] += 1

    def rows(self):
        for radius, hist in self.hist.items():
            n = hist.total()
            for limit in (3, 5):
                yield {
                    "radius_m": radius,
                    "limit": limit,
                    "known_location_slots": n,
                    "missing_location_slots": self.missing,
                    "no_peer_slots": hist[0],
                    "no_peer_rate": hist[0] / n if n else None,
                    "truncated_slots": sum(v for k, v in hist.items() if k > limit),
                    "mean_selected": sum(min(k, limit) * v for k, v in hist.items()) / n
                    if n
                    else None,
                }
