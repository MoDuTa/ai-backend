"""서울 검증 구간 전용. 하루 경계 직전의 물리 상태와 관측 시계를 따로 복원한다."""

from copy import deepcopy
from dataclasses import replace

from .seoul_boundary import movement


def _align(rows, previous):
    # 다음 기준판의 위치·권역·운영 여부만 반영한다. 기존 지점의 실측 재고는 읽지 않는다.
    for row in rows:
        old = previous.by_station.get(row.station_no)
        if old is None:
            yield row
        else:
            yield replace(
                old,
                capacity=row.capacity,
                operating=row.operating,
                center_id=row.center_id,
                neighbor_ids=row.neighbor_ids,
            )


def _edge_amount(left, right):
    return sum(
        (row.inventory or 0) + row.damaged
        for key, row in left.items()
        if key not in right
    )


class SeoulContinuation:
    """한 정책의 마감 직후에만 만들고 새 엔진에는 이전 엔진 참조를 남기지 않는다."""

    def __init__(self, engine):
        if (
            engine._region != "seoul"
            or not engine._seoul_working_loads
            or engine.failed
            or engine.settlement is not None
            or engine._midnight_ledger is None
            or engine._queue.pending_trucks()
            or engine._window.snapshot.at != engine.snapshot.at
        ):
            raise ValueError("서울 미정산 자정 상태만 이월할 수 있습니다.")
        # 원본 하루 전체, 사건 큐와 진단 로그가 다음 날까지 남지 않게 한다.
        self.snapshot = engine.snapshot
        self.balance = engine.balance
        self.held = dict(engine.held)
        self.cutoff = engine._window.snapshot
        self.tail = engine._window.tail.copy()
        self.cutoff_budget = engine.policy_budget
        self.budget = engine.budget
        fleet = engine._vehicles
        self.trucks, self.groups = deepcopy((fleet.trucks, fleet.groups))
        self.depots = fleet.depots
        self.settings = fleet.settings
        self.cadence = fleet.cadence
        self.partial = fleet._partial_service.copy()
        self.motion = fleet._in_motion.copy()
        self.last_at = fleet._last_at
        self.carry = (
            engine.mileage_state,
            engine.walk_opening,
            tuple(engine.in_transit.values()),
        )
        self.audit = None

    def prepare(self, data, fleet):
        if (
            data.region != "seoul"
            or self.snapshot.at != data.initial.at
            or fleet.trucks.keys() != self.trucks.keys()
            or fleet.depots != self.depots
            or fleet.settings != self.settings
            or fleet.cadence != self.cadence
        ):
            raise ValueError("서울 이월 날짜 또는 차량 기준판 불일치")
        if any(t.trip_id in self.held for t in data.trips):
            raise ValueError("보류 중인 서울 운행 ID 재사용")
        for key, t in self.trucks.items():
            if t.center_id != fleet.trucks[key].center_id or any(
                v.station_no not in data.locations
                or v.station_no not in data.initial.by_station
                or data.initial.by_station[v.station_no].center_id != t.center_id
                for v in t.route
            ):
                raise ValueError("미완료 차량 방문의 소속 변경")
        # 차량과 그룹의 동일 객체 참조는 유지하고 거리·작업량 카운터는 매일 새로 시작한다.
        fleet.trucks, fleet.groups = deepcopy((self.trucks, self.groups))
        fleet._partial_service = self.partial.copy()
        fleet._in_motion = self.motion.copy()
        fleet._last_at = self.last_at
        initial = replace(
            data.initial,
            stations=tuple(_align(data.initial.stations, self.snapshot)),
            centers=self.snapshot.centers,
        )
        return replace(data, initial=initial, opening=None)

    def restore(self, engine):
        before, after = self.snapshot.by_station, engine.snapshot.by_station
        window = engine._window
        window.snapshot = replace(
            window.snapshot,
            stations=tuple(_align(window.snapshot.stations, self.cutoff)),
            centers=self.cutoff.centers,
        )
        window.tail = {k: self.tail.get(k, v) for k, v in window.tail.items()}
        engine._cutoff_budget = self.cutoff_budget
        # 반납 보류는 재시도 예약이나 새 재고로 변환하지 않는다.
        engine._fleet.held.update(self.held)
        engine._fleet.initial += len(self.held)
        engine._balance = engine._fleet.measure(engine.snapshot)
        self.audit = movement(
            self.balance,
            engine.balance,
            rollover=True,
            registered=_edge_amount(after, before),
            retired=_edge_amount(before, after),
        )
        self.audit.update(
            added_stations=len(after.keys() - before.keys()),
            removed_stations=len(before.keys() - after.keys()),
            cutoff=engine.observation_cutoff.isoformat(),
        )
        if self.budget != engine.budget:
            raise ValueError("서울 월 원장 잔액 이월 불일치")
