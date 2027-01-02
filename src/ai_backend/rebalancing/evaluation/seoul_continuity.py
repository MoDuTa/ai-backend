"""서울 자정과 대전 01시의 물리 상태·관측 시계·진행 작업을 따로 복원한다."""

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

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


class _Continuation:
    """한 정책의 마감 직후에만 만들고 새 엔진에는 이전 엔진 참조를 남기지 않는다."""

    def __init__(self, engine):
        if (
            engine.failed
            or engine.settlement is not None
            or engine._queue.pending_trucks()
            or not engine._window
            or engine._window.snapshot.at != engine.snapshot.at
            or engine._region != self.region
        ):
            raise ValueError("이월 지역·마감 관측·미완료 사건을 확인하세요.")
        # 원본 하루 전체, 사건 큐와 진단 로그가 다음 날까지 남지 않게 한다.
        self.snapshot = engine.snapshot
        self.balance = engine.balance
        self.held = dict(engine.held)
        self.cutoff = engine._window.snapshot
        self.tail = engine._window.tail.copy()
        self.cutoff_budget = engine.policy_budget
        self.budget = engine.budget
        self.carry = (
            engine.mileage_state,
            engine.walk_opening,
            tuple(engine.in_transit.values()),
        )
        self.audit = None
        fleet = engine._vehicles
        self.has_fleet = fleet is not None
        if not self.has_fleet:
            return
        self.trucks, self.groups = deepcopy((fleet.trucks, fleet.groups))
        self.depots = fleet.depots
        self.settings = fleet.settings
        self.cadence = fleet.cadence
        self.roster = getattr(fleet.fleet_plan, "tashu_roster", None)
        self.partial = fleet._partial_service.copy()
        self.motion = fleet._in_motion.copy()
        self.last_at = fleet._last_at

    def _vehicles(self, data, fleet):
        if self.has_fleet != (fleet is not None):
            raise ValueError("이월 차량 구성 불일치")
        if fleet is None:
            return
        if (
            fleet.trucks.keys() != self.trucks.keys()
            or fleet.depots != self.depots
            or fleet.settings != self.settings
            or fleet.cadence != self.cadence
            or getattr(fleet.fleet_plan, "tashu_roster", None) != self.roster
        ):
            raise ValueError("이월 차량 기준판 불일치")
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

    def prepare(self, data, fleet):
        if self.snapshot.at != data.initial.at or data.region != self.region:
            raise ValueError("이월 지역 또는 날짜 불일치")
        if any(t.trip_id in self.held for t in data.trips):
            raise ValueError("보류 중인 운행 ID 재사용")
        self._vehicles(data, fleet)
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
        self._audit(engine, before, after)

    def _audit(self, engine, before, after):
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


class SeoulContinuation(_Continuation):
    region = "seoul"

    def __init__(self, engine):
        if (
            engine.settlement is not None
            or not engine._seoul_working_loads
            or engine._midnight_ledger is None
        ):
            raise ValueError("서울 미정산 자정 상태만 이월할 수 있습니다.")
        super().__init__(engine)


class TashuContinuation(_Continuation):
    """자정 준비 6회 또는 같은 블록의 미정산 144회 뒤에만 인계한다."""

    region = "daejeon"

    def __init__(self, engine):
        self.source = engine.operating_day
        if (
            not self.source
            or engine._end_ledger is None
            or engine.snapshot.at != engine.operating_end
            or (self.source.terminal and not self.source.preparing)
        ):
            raise ValueError("대전 중간일 또는 준비 종료 01시만 이월할 수 있습니다.")
        super().__init__(engine)
        self.daily = engine.daily_budget
        self.predictor = type(engine._predictor)
        self.locations = dict(engine._vehicles.locations) if self.has_fleet else None
        self.response = engine._fleet.response.settings()
        self.seed = engine._fleet.response.seed
        self.late = tuple(engine._window._late)
        planner = engine._planner
        self.plans = (
            planner._period_end,
            planner._ranges.copy(),
            planner._plans.copy(),
            planner._status.copy(),
            planner.conflicts.copy(),
        )
        self.conditions = {
            s.station_no: (s.center_id, s.capacity, s.operating)
            for s in self.snapshot.stations
        }

    def prepare(self, data, fleet):
        if self.conditions != {
            s.station_no: (s.center_id, s.capacity, s.operating)
            for s in data.initial.stations
        }:
            raise ValueError("대전 이월 지점·센터·K 기준판 불일치")
        if any(t.trip_id in self.carry[0].finished for t in data.trips):
            raise ValueError("처리 완료 운행 ID 재사용")
        aligned = super().prepare(data, fleet)
        initial, self.adjustment = self.source.adjust(
            aligned.initial, first=self.source.preparing
        )
        return replace(aligned, initial=initial, carry_in=self.carry[2])

    def _audit(self, engine, before, after):
        current = engine.operating_day
        if (
            not current
            or current.preparing
            or replace(
                current,
                terminal=self.source.terminal,
                preparing=self.source.preparing,
                policy=self.source.policy if self.source.preparing else current.policy,
            )
            != self.source
            or (self.has_fleet and self.locations != engine._vehicles.locations)
            or type(engine._predictor) is not self.predictor
            or self.seed != engine._fleet.response.seed
            or self.response != engine._fleet.response.settings()
            or engine.mileage_state != self.carry[0]
            or engine.budget != self.budget
            or engine.daily_budget != self.daily
            or engine.walk_opening != self.carry[1]
            or tuple(engine.in_transit.values()) != self.carry[2]
        ):
            raise ValueError("대전 블록·정책·원장·진행 상태 이월 불일치")
        self.audit = movement(
            self.balance,
            engine.balance,
            rollover=True,
            registered=self.adjustment["added"],
            retired=self.adjustment["removed"],
        )
        self.audit.update(
            self.adjustment,
            cutoff=engine.observation_cutoff.isoformat(),
            source="preparation" if self.source.preparing else "U4",
        )
        engine.boundary_audit = self.audit
        engine._window._late = list(self.late)
        planner = engine._planner
        end, ranges, plans, status, conflicts = self.plans
        if end != engine.snapshot.at + timedelta(hours=1):
            raise ValueError("대전 자정 계획 만료 시각 불일치")
        planner._period_end = end
        planner._ranges = ranges.copy()
        planner._plans = plans.copy()
        planner._status = status.copy()
        planner.conflicts = conflicts.copy()
        if self.source.preparing:
            engine._ledger.assumptions["history"] = self.carry[0].tashu_history
