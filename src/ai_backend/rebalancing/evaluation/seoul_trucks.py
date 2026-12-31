"""서울 차량 진단. 계획량과 시민 거래를 제외하고 완료된 현장 작업만 센다."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import groupby

from ..regions import SEOUL


class SeoulTruckAudit:
    """하루 실행의 on_step으로 연결한다. 무작업 차량도 별도 행으로 보존한다."""

    def __init__(self, fleet):
        if fleet.fleet_plan is None or fleet.fleet_plan.region != SEOUL:
            raise ValueError("서울 차량 기준판이 필요합니다.")
        self.fleet = fleet
        self.timeline = []
        self.centers = []
        self.by_truck = defaultdict(list)
        self.concurrent = defaultdict(set)
        self.cursor = 0

    def __call__(self, step):
        for event in self.fleet.events[self.cursor :]:
            if event.kind != "applied" or event.operation not in ("pickup", "delivery"):
                continue
            self.by_truck[event.truck_id].append(event)
            self.concurrent[event.at, event.station_no, event.operation].add(
                event.truck_id
            )
        self.cursor = len(self.fleet.events)
        centers = step.snapshot.centers
        balance = step.balance
        normal = sum(t.normal for t in self.fleet.trucks.values())
        damaged = sum(t.damaged for t in self.fleet.trucks.values())
        if normal + damaged != balance.trucks or any(
            sum(t.normal for t in self.fleet.groups[c.center_id]) != c.bikes_on_trucks
            for c in centers
        ):
            raise ValueError("차량별 적재와 센터 재고가 다릅니다.")
        for c in centers:
            group = self.fleet.groups[c.center_id]
            if (
                sum(t.damaged for t in group) != c.damaged_on_trucks
                or sum(t.space for t in group) != c.free_slots
            ):
                raise ValueError(
                    "센터 고장 수량·잔여 적재 공간이 차량 합계와 다릅니다."
                )
            self.centers.append(
                {
                    "at": step.snapshot.at.isoformat(),
                    "center": c.center_id,
                    "normal": c.bikes_on_trucks,
                    "damaged": c.damaged_on_trucks,
                    "depot_normal": c.depot_bikes,
                    "depot_damaged": c.damaged_at_depot,
                }
            )
        self.timeline.append(
            dict(
                at=step.snapshot.at.isoformat(),
                **asdict(balance),
                usable=sum(
                    s.inventory or 0
                    for s in step.snapshot.stations
                    if s.operating and s.capacity > 0
                ),
                normal=normal,
                damaged=damaged,
                depot_normal=sum(c.depot_bikes or 0 for c in centers),
                depot_damaged=sum(c.damaged_at_depot or 0 for c in centers),
            )
        )

    def rows(self):
        for key, t in self.fleet.trucks.items():
            events = self.by_truck[key]
            counts = Counter(e.operation for e in events)
            # 분할 방문 ID가 달라도 같은 지점에서 이어진 정상 작업은 한 묶음이다.
            stops = [
                len(list(group))
                for _, group in groupby(events, key=lambda e: e.station_no)
            ]
            yield {
                "center": t.center_id,
                "truck_id": key,
                "first": events[0].operation if events else None,
                "stations": len({e.station_no for e in events}),
                "stops": len(stops),
                "five": sum(n == 5 for n in stops),
                "pickup": counts["pickup"],
                "delivery": counts["delivery"],
                "normal": t.normal,
                "damaged": t.damaged,
            }

    def summary(self):
        rows = list(self.rows())
        active = [r for r in rows if r["first"]]
        return {
            "active": len(active),
            "first_delivery": sum(r["first"] == "delivery" for r in active),
            "mean_stations": sum(r["stations"] for r in active) / len(active)
            if active
            else None,
            "max_simultaneous": max(map(len, self.concurrent.values()), default=0),
            "net_pickup": sum(r["pickup"] - r["delivery"] for r in rows),
            "closing_normal": sum(r["normal"] for r in rows),
            "closing_depot": self.timeline[-1]["depot_normal"],
        }


class SeoulInterventionAudit:
    """결정 당시의 목표·배차 시점의 작업량과 QR 실적을 분리한다."""

    def __init__(self):
        self.actions = {level: Counter() for level in (0, 50, 100)}
        self.duplicates = 0
        self.comparable = 0

    def observe(self, result):
        obs = result.plan.decision.observation
        for check in result.dispatch_checks:
            if check.selected_action is None:
                continue
            counts = self.actions[check.selected_action]
            counts["decisions"] += 1
            key = check.station_no
            station = obs.snapshot.by_station[key]
            stock = station.inventory
            if stock is not None and key in obs.ranges:
                band = obs.ranges[key]
                if stock != band.target:
                    self.comparable += 1
                    half = (abs(stock - band.target) + 1) // 2
                    target = (
                        max(stock + half, band.minimum)
                        if stock < band.target
                        else min(stock - half, band.maximum)
                    )
                    self.duplicates += int(target == band.target)
                    counts["duplicate_half_selected"] += int(
                        target == band.target and check.selected_action == 50
                    )
                if check.goal is not None and check.goal.target is not None:
                    counts["proposed_units"] += abs(stock - check.goal.target)
            for field in (
                "requested_quantity",
                "assigned_quantity",
                "retained_quantity",
                "unassigned_quantity",
                "cancelled_quantity",
            ):
                counts[field] += getattr(check, field)

    def summary(self, fleet, dispatch):
        # 기배정분은 다음 회차로 이월되므로 해당 시점의 행동에 완료량을 귀속하지 않는다.
        return {
            "by_percent": {
                str(level): dict(counts) for level, counts in self.actions.items()
            },
            "comparable": self.comparable,
            "duplicate_half_targets": self.duplicates,
            "eligible_truck_slots": fleet.metrics["eligible_truck_slots"],
            "eligible_free_slots": fleet.metrics["eligible_free_slots"],
            "completed_pickup": dispatch["picked_up"],
            "completed_delivery": dispatch["delivered"],
        }
