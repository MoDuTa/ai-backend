"""서울 독립일 실험 전용. 예비 정상 재고는 배차 전에 한 번만 설정한다."""

from dataclasses import asdict, dataclass, replace
from datetime import timedelta

from ..regions import SEOUL
from .routing_settings import SeoulRouting
from .supply import seoul_supply
from .vehicles import VehicleFleet


@dataclass(frozen=True)
class SeoulDepot:
    preload: int = 0
    return_normal: bool = False
    reserve_per_slot: int = 10
    setup_seconds: int = 0
    split: int = 5

    def routing(self, base):
        return SeoulRouting(
            **{**asdict(base), "split": self.split, "setup_seconds": self.setup_seconds}
        )

    def __post_init__(self):
        if (
            type(self.setup_seconds) is not int
            or self.setup_seconds not in (0, 180, 300)
            or type(self.split) is not int
            or self.split not in (5, 10, 15)
        ):
            raise ValueError("방문 준비시간 또는 작업 분할량을 확인하세요.")
        if (
            type(self.preload) is not int
            or self.preload not in (0, 5, 10)
            or type(self.return_normal) is not bool
            or type(self.reserve_per_slot) is not int
            or not 0 <= self.reserve_per_slot <= 10
        ):
            raise ValueError(
                "서울 초기 적재는 0·5·10대, 예비 재고는 기준 편성당 0~10대입니다."
            )

    def prepare(self, data, plan):
        if (
            data.region != SEOUL
            or plan is None
            or plan.region != SEOUL
            or data.initial.at.hour
            or data.initial.at.second
            or data.initial.at.microsecond
            or data.initial.at.minute
        ):
            raise ValueError("서울 자정 기준 차량 실험에서만 센터 재고를 적용합니다.")
        # 감축 차량의 몫도 센터에 남긴다. 관측 대여소 재고와 고장 재고는 바꾸지 않는다.
        base = seoul_supply(plan.day, plan.supply_percent)
        centers = []
        for c in data.initial.centers:
            if c.depot_bikes or c.bikes_on_trucks:
                raise ValueError("기존 정상 재고를 덮어쓸 수 없습니다.")
            slots = base[c.center_id]
            centers.append(
                replace(
                    c,
                    depot_bikes=(slots.morning + slots.afternoon)
                    * self.reserve_per_slot,
                )
            )
        return replace(data, initial=replace(data.initial, centers=tuple(centers)))


class SeoulFleet(VehicleFleet):
    """출근 후 상차가 끝난 다음 배차 회차부터 투입한다. 종료 시 실제 복귀한 차량만 하차한다."""

    def __init__(self, *args, depot, **kwargs):
        super().__init__(*args, **kwargs)
        self.depot = depot
        self._loading = {}
        self._returned = set()
        self._unloading = {}

    def input_signature(self):
        return {**super().input_signature(), "seoul_depot": asdict(self.depot)}

    def _staff(self, at):
        first = [t for t in self.trucks.values() if t.duty_end is None]
        super()._staff(at)
        limit = min(self.depot.preload, self.depot.reserve_per_slot)
        if limit:
            for t in first:
                if t.duty_end is not None:
                    self._loading[t.truck_id] = (at, limit)
            for key in self._loading:
                self._held[key] = ()

    def start(self, queue, at, stop):
        self._begin = at
        super().start(queue, at, stop)

    def _process(self, interval, t, jobs, direction):
        # 2분 선행 마감으로 구간이 나뉘어도 완료된 자전거만 한 번 옮긴다.
        started, count = jobs[t.truck_id]
        unit = self.settings.service_seconds
        end = started + timedelta(seconds=count * unit)
        elapsed = int(
            (min(end, self._stop) - max(started, self._begin)).total_seconds()
        )
        if elapsed <= 0:
            return
        # 기본 finish가 현장 시간 집계를 끝낸 뒤이므로 구간 보상과 누계에 각각 한 번 더한다.
        self.step_handling_seconds[t.center_id] += elapsed
        self.metrics["depot_seconds"] += elapsed
        self.metrics["handling_seconds"] += elapsed
        if direction < 0:
            self.metrics["overtime_seconds"] += elapsed
        done = int((min(end, self._stop) - started).total_seconds()) // unit
        if done:
            delta = direction * done
            interval.transfer_normal(t.center_id, delta)
            t.normal += delta
            self.metrics["preloaded" if direction > 0 else "returned_normal"] += done
            if count == done:
                del jobs[t.truck_id]
            else:
                jobs[t.truck_id] = (
                    started + timedelta(seconds=done * unit),
                    count - done,
                )

    def finish(self, interval):
        arrivals = {t.truck_id: at for at, t in self._unloads}
        super().finish(interval)
        for key in tuple(self._loading):
            self._process(interval, self.trucks[key], self._loading, 1)
        if self.depot.return_normal:
            for key, t in self.trucks.items():
                if (
                    key not in self._returned
                    and t.duty_end
                    and t.duty_end <= self._stop
                    and not t.route
                    and not t.returning
                    and t.position == self.depots[t.center_id]
                ):
                    self._returned.add(key)
                    if t.normal:
                        self._unloading[key] = (
                            max(t.duty_end, arrivals.get(key, self._begin)),
                            t.normal,
                        )
            for key in tuple(self._unloading):
                self._process(interval, self.trucks[key], self._unloading, -1)
