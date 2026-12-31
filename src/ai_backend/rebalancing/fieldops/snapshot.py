"""승계·분할을 마친 한 센터의 입력을 고정한다. 학습 중에는 직렬화하지 않는다."""

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from .goals import Need
from .planning import Visit
from .routing import RoutingFailure, Truck, feasible_prefix, solve, within_shift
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

    @property
    def urgent(self) -> set[str]:
        return {key for key, need in self.needs.items() if need.source == "emergency"}

    def dumps(self) -> str:
        keys = {v.station_no for v in self.pending}
        keys.update(v.station_no for route in self.previous.values() for v in route)
        local = replace(
            self, locations={k: self.locations[k] for k in keys if k in self.locations}
        )
        return json.dumps(
            {**asdict(local), "schema": 2},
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
        )

    def strategy(self, settings):
        operation = settings.with_operation(self.settings)
        if isinstance(self.settings, SeoulRouting):
            return SeoulRouting(
                **{**asdict(operation), "setup_seconds": self.settings.setup_seconds}
            )
        return operation

    def plan(self, settings: RoutingSettings, solver=solve, *, stats=None):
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
        return routes, status


def compare_snapshot(raw: str, strategies: dict[str, RoutingSettings]):
    case = DispatchInput.loads(raw)
    return {key: case.plan(case.strategy(cfg)) for key, cfg in strategies.items()}
