"""Prediction v1.0 요청. 지자체 안에서 문자열 ID를 기준으로 자료를 결합한다."""

import re
from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel

from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    NetworkSnapshot,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine.core import planning_period


class WireModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, extra="forbid", strict=True, allow_inf_nan=False
    )


Identifier = Annotated[str, Field(min_length=1, pattern=r"^\S(?:.*\S)?$")]
STORED_ID_MAX_LENGTH = 40
StoredId = Annotated[Identifier, Field(max_length=STORED_ID_MAX_LENGTH)]
Count = Annotated[int, Field(ge=0)]
Counts = Annotated[list[Count | None], Field(min_length=3, max_length=3)]


def _kst(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6}0*)?\+09:00", value
    ):
        raise ValueError(
            "시각은 한국 시간(+09:00)을 명시한 ISO 8601 문자열이어야 합니다."
        )
    return datetime.fromisoformat(value)


Kst = Annotated[
    datetime,
    BeforeValidator(_kst),
    WithJsonSchema({"type": "string", "format": "date-time", "pattern": r"\+09:00$"}),
]


def next_boundary(at: datetime) -> datetime:
    return planning_period(at) + timedelta(hours=2)


class Round(WireModel):
    request_id: Identifier
    tenant_id: Identifier
    policy_seq: Count
    base_time: Kst = Field(
        json_schema_extra={"pattern": r"T[0-9]{2}:[0-5]0:00(\.0+)?\+09:00$"}
    )

    @field_validator("base_time")
    @classmethod
    def check_slot(cls, at):
        if at.minute % 10 or at.second or at.microsecond:
            raise ValueError("기준 시각은 10분 경계여야 합니다.")
        try:
            next_boundary(at)
        except OverflowError as exc:
            raise ValueError("계획 만료 시각을 계산할 수 없습니다.") from exc
        return at


class StationInput(WireModel):
    station_id: Identifier
    center_id: Identifier
    operating: bool
    snapshot_at: Kst
    capacity: Annotated[int, Field(gt=0)]
    normal_inventory: Count
    rentals: Counts
    returns: Counts

    @field_validator("rentals", "returns")
    @classmethod
    def cumulative(cls, values):
        observed = [n for n in values if n is not None]
        if observed != sorted(observed):
            raise ValueError("확인된 누적 건수는 10·30·60분 순서로 줄어들 수 없습니다.")
        return values


class PendingWork(WireModel):
    station_id: Identifier
    pending_delivery_qty: Count
    pending_pickup_qty: Count
    in_progress: bool
    arrival_protected: bool
    next_eta: Kst | None


class Band(WireModel):
    station_id: Identifier
    min_inventory: Count
    target_inventory: Count
    max_inventory: Count

    @model_validator(mode="after")
    def ordered(self) -> Self:
        InventoryRange(self.min_inventory, self.target_inventory, self.max_inventory)
        return self


class CurrentPlan(WireModel):
    plan_id: StoredId
    valid_from: Kst
    valid_until: Kst
    stations: list[Band] = Field(min_length=1)


class Center(WireModel):
    center_id: Identifier

    def current_at(self, at: datetime) -> bool:
        """직전 10분 경계 또는 그 이전의 현황은 공동 정책에 사용하지 않는다."""
        return self.operations_available and timedelta(
            0
        ) <= at - self.snapshot_at < timedelta(minutes=10)

    @field_validator("operations_available", mode="before", check_fields=False)
    @classmethod
    def strict_flag(cls, flag):
        if type(flag) is not bool:
            raise ValueError("운행 현황 수신 여부는 불리언이어야 합니다.")
        return flag


class FullAvailable(Center):
    operations_available: Literal[True]
    snapshot_at: Kst
    plan_version: Count
    active_truck_count: Count
    normal_load: Count
    damaged_load: Count
    free_capacity: Count
    stations: list[PendingWork]


class FullMissing(Center):
    operations_available: Literal[False]


class TargetsAvailable(FullAvailable):
    current_plan: CurrentPlan


class TargetsMissing(FullMissing):
    current_plan: CurrentPlan


class RequestBase(Round):
    stations: list[StationInput]

    @model_validator(mode="after")
    def check_city(self) -> Self:
        centers = unique(self.centers, "center_id")
        stations = unique(self.stations, "station_id")
        owners = {s.station_id: s.center_id for s in self.stations}
        for s in self.stations:
            if s.center_id not in centers or s.snapshot_at > self.base_time:
                raise ValueError("등록되지 않은 센터 또는 미래의 재고 관측입니다.")
        for c in self.centers:
            rows = []
            if c.operations_available:
                if c.snapshot_at > self.base_time:
                    raise ValueError("센터 관측 시각은 기준 시각 이하여야 합니다.")
                rows.extend(unique(c.stations, "station_id").values())
            if self.plan_type == "TRUCK_TARGETS":
                p = c.current_plan
                if not (
                    p.valid_from <= self.base_time < p.valid_until
                ) or p.valid_until != next_boundary(p.valid_from):
                    raise ValueError(
                        "현재 회차에 유효한 센터별 재고 기준이 필요합니다."
                    )
                rows.extend(unique(p.stations, "station_id").values())
            # 재고 미수신 지점도 이전 기준이나 미완료 작업에는 남을 수 있다.
            for row in rows:
                if owners.setdefault(row.station_id, c.center_id) != c.center_id:
                    raise ValueError("대여소와 담당 센터가 일치하지 않습니다.")
                s = stations.get(row.station_id)
                if isinstance(row, Band) and s and row.max_inventory > s.capacity:
                    raise ValueError("최대 재고가 수용량을 초과합니다.")
        return self

    def snapshot(self) -> NetworkSnapshot:
        """모델 입력만 일정한 ID 순서로 정렬한다. 확인되지 않은 작업량은 None으로 둔다."""
        pending = {}
        centers = []
        for c in sorted(self.centers, key=lambda item: item.center_id):
            if c.current_at(self.base_time):
                pending.update({row.station_id: row for row in c.stations})
                centers.append(
                    CenterState(
                        c.center_id,
                        c.active_truck_count,
                        c.normal_load,
                        c.damaged_load,
                        c.free_capacity,
                        operations_at=c.snapshot_at,
                    )
                )
            else:
                centers.append(CenterState(c.center_id))
        stations = []
        for s in sorted(self.stations, key=lambda item: item.station_id):
            work = pending.get(s.station_id)
            stations.append(
                StationState(
                    s.station_id,
                    s.center_id,
                    s.capacity,
                    s.normal_inventory,
                    s.operating,
                    *(Usage(r, b) for r, b in zip(s.rentals, s.returns, strict=True)),
                    pending_delivery=work.pending_delivery_qty if work else None,
                    pending_pickup=work.pending_pickup_qty if work else None,
                    in_progress=work.in_progress if work else False,
                    arrival_protected=work.arrival_protected if work else False,
                    next_eta=work.next_eta if work else None,
                )
            )
        return NetworkSnapshot(self.base_time, tuple(stations), tuple(centers))


def unique(rows, key):
    mapping = {getattr(item, key): item for item in rows}
    if len(mapping) != len(rows):
        raise ValueError(f"{to_camel(key)} 중복입니다.")
    return mapping


class FullRequest(RequestBase):
    plan_type: Literal["FULL_PLAN"]
    centers: list[FullAvailable | FullMissing] = Field(min_length=1)


class TargetsRequest(RequestBase):
    plan_type: Literal["TRUCK_TARGETS"]
    centers: list[TargetsAvailable | TargetsMissing] = Field(min_length=1)

    def current_ranges(self, snapshot: NetworkSnapshot) -> dict[str, InventoryRange]:
        """유효 기간과 소속을 확인한 기준 중 이번에 재고를 받은 지점만 복원한다."""
        return {
            band.station_id: InventoryRange(
                band.min_inventory, band.target_inventory, band.max_inventory
            )
            for center in self.centers
            for band in center.current_plan.stations
            if band.station_id in snapshot.by_station
        }


PredictRequest = Annotated[
    FullRequest | TargetsRequest, Field(discriminator="plan_type")
]
