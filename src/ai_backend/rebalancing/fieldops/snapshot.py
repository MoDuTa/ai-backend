"""승계·분할을 마친 한 센터의 입력을 고정한다. 학습 중에는 직렬화하지 않는다."""

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from .goals import Need
from .planning import StationWork, Visit
from .routing import (
    RoutingFailure,
    Truck,
    candidates,
    feasible_prefix,
    solve,
    within_shift,
)
from .routing_settings import Point, RoutingSettings, SeoulRouting


@dataclass(frozen=True)
class DispatchInput:
    center: str
    at: datetime
    full: bool
    depot: Point
    trucks: list[Truck]
    previous: dict[str, tuple[Visit, ...]]
    pending: list[Visit]
    locations: dict[str, Point]
    needs: dict[str, Need]
    held: tuple[Visit, ...]
    settings: RoutingSettings
    generated_count: int | None = (
        None  # pending 앞부분만 신규 작업, 나머지는 재배정할 기존 방문
    )

    @property
    def urgent(self) -> set[str]:
        return {key for key, need in self.needs.items() if need.source == "emergency"}

    def dumps(self) -> str:
        keys = {v.station_no for v in self.pending}
        keys.update(v.station_no for route in self.previous.values() for v in route)
        local = replace(
            self, locations={k: self.locations[k] for k in keys if k in self.locations}
        )
        body = asdict(local)
        for truck in body["trucks"]:
            if truck["work_until"] is None:
                truck.pop("work_until")
        return json.dumps(
            {**body, "schema": 2},
            default=datetime.isoformat,
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def loads(cls, raw: str):
        obj = json.loads(raw)
        if obj.pop("schema", None) != 2:
            raise ValueError(
                "배차 입력 판본을 확인하세요. 지점별 요청이 없는 구판은 다시 생성하세요."
            )

        def visits(rows):
            return tuple(Visit(**v) for v in rows)

        def truck(row):
            row["route"] = visits(row["route"])
            row["position"] = tuple(row["position"])
            if row.get("work_until"):
                row["work_until"] = datetime.fromisoformat(row["work_until"])
            if row["duty_end"]:
                row["duty_end"] = datetime.fromisoformat(row["duty_end"])
            row["skipped_until"] = {
                k: datetime.fromisoformat(v) for k, v in row["skipped_until"].items()
            }
            return Truck(**row)

        config = obj["settings"]
        cls_settings = SeoulRouting if "setup_seconds" in config else RoutingSettings
        return cls(
            obj["center"],
            datetime.fromisoformat(obj["at"]),
            obj["full"],
            tuple(obj["depot"]),
            [truck(row) for row in obj["trucks"]],
            {k: visits(v) for k, v in obj["previous"].items()},
            list(visits(obj["pending"])),
            {k: tuple(v) for k, v in obj["locations"].items()},
            {k: Need(**v) for k, v in obj["needs"].items()},
            visits(obj["held"]),
            cls_settings(**config),
            obj.get("generated_count"),
        )

    def strategy(self, settings):
        operation = settings.with_operation(self.settings)
        if isinstance(self.settings, SeoulRouting):
            return SeoulRouting(
                **{**asdict(operation), "setup_seconds": self.settings.setup_seconds}
            )
        return operation

    def with_strategy(self, settings: RoutingSettings):
        cfg = self.strategy(settings)
        if cfg.split_mode == self.settings.split_mode:
            return replace(self, settings=cfg)
        count = self.generated_count
        if type(count) is not int or not 0 <= count <= len(self.pending):
            raise ValueError(
                "분할 방식 비교에는 신규 작업을 구분한 배차 표본이 필요합니다."
            )
        # 차량 여력과 분할 후 노드로부터 신규 수량만 복원한다. 기존 방문 ID와 잔량은 보존한다.
        totals = {}
        for v in self.pending[:count]:
            qty = totals.setdefault(v.station_no, [0, 0, 0])
            qty[0] += v.delivery
            qty[1] += v.pickup
            qty[2] += v.damaged
        items = tuple(
            StationWork(key, self.needs.get(key, Need("damaged")), (), (), *qty)
            for key, qty in totals.items()
        )
        fresh = candidates(self.center, items, self.at, self.trucks, cfg)
        return replace(
            self,
            settings=cfg,
            pending=fresh + self.pending[count:],
            generated_count=len(fresh),
        )

    def plan(self, settings: RoutingSettings, solver=solve, *, stats=None):
        if self.settings.split_mode != settings.split_mode:
            case = self.with_strategy(settings)
            return case.plan(case.settings, solver, stats=stats)
        if not self.trucks:
            return {}, "no_vehicle" if self.pending else "idle"
        valid = [v for v in self.pending if v.station_no in self.locations]
        status = "missing_coordinates" if len(valid) < len(self.pending) else "ok"
        try:
            routes = solver(
                self.trucks,
                valid,
                self.previous,
                self.locations,
                self.depot,
                self.urgent,
                self.at,
                self.full,
                settings,
                **({"stats": stats} if stats is not None else {}),
            )
        except (RuntimeError, TimeoutError) as exc:
            status = (
                "timeout"
                if isinstance(exc, TimeoutError)
                else str(exc)
                if isinstance(exc, RoutingFailure)
                else "solver_error"
            )
            routes = {
                t.truck_id: feasible_prefix(t, self.previous[t.truck_id])
                for t in self.trucks
            }
        for truck in self.trucks:
            key = truck.truck_id
            routes[key] = within_shift(
                truck, routes[key], self.at, self.locations, self.depot, settings
            )
        if not self.full:
            for truck in self.trucks:
                if truck.work_until is None:
                    continue
                key = truck.truck_id
                old = within_shift(
                    truck,
                    feasible_prefix(truck, self.previous[key]),
                    self.at,
                    self.locations,
                    self.depot,
                    settings,
                )
                # 새 선두가 뒤쪽 확정 방문의 적재·복귀 여력을 소진하면 이전 노선을 쓴다.
                if not set(old).issubset(routes[key]):
                    routes[key] = old
                    status = "kept_previous"
        return routes, status


def compare_snapshot(raw: str, strategies: dict[str, RoutingSettings]):
    case = DispatchInput.loads(raw)
    return {key: case.plan(case.strategy(cfg)) for key, cfg in strategies.items()}
